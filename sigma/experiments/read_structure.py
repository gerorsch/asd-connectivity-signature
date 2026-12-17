"""Leitura da ESTRUTURA aprendida pela V2 (gated+poda) — a estrutura é característica de ASD?

Treina o BrainGNNDyn modo `gated` (gate a_ij por aresta + L1 → poda) com early stopping, extrai o gate
de cada aresta por sujeito (conv1, grafo candidato top-k), agrega:
- importância geral / ASD / TD / (ASD−TD) por aresta;
- matriz rede×rede (Yeo-7: Default=DMN, Control=CEN, VentralAttn=Saliência, Limbic≈social, Visual…);
- importância por DISTÂNCIA (longo vs curto alcance — eixo "conectoma contraído").

Compara com a literatura (DMN, social/limbic, triple-network, visual; longo-hipo/curto-hiper). Salva
outputs/structure_<tag>.json + figura. NÃO é claim de performance — é interpretabilidade.
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.eval.loso import stratified_val_indices
from sigma.experiments.dynamic_data import build_dynamic, make_dynamic_dataset
from sigma.experiments.roiseries import load_roiseries
from sigma.models.braingnn import topk_loss, consist_loss
from sigma.models.braingnn_dyn import BrainGNNDyn

ensure_reuse_on_path()
from tools.atlas_coords import build_yeo_for_atlas, load_dist  # noqa: E402

YEO7 = {0: "Subcort/Cereb", 1: "Visual", 2: "Somatomotor", 3: "DorsalAttn",
        4: "VentralAttn(Sal)", 5: "Limbic", 6: "Control(CEN)", 7: "Default(DMN)"}
RATIO, LAMB_TPK, LAMB_GLC = 0.5, 0.1, 0.1


def _zscore(mean, idx):
    R = mean.shape[1]
    tr = mean[idx].reshape(-1, R); mu, sd = tr.mean(0), tr.std(0) + 1e-8
    return ((mean - mu) / sd).astype(np.float32)


def _auc(model, loader, device):
    model.eval(); ps, ys = [], []
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            ps.extend(torch.exp(model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)[0])[:, 1].cpu().numpy())
            ys.extend(b.y.cpu().numpy())
    return roc_auc_score(ys, ps) if len(set(ys)) > 1 else 0.5


def _train_all(mean, var, persist, y, R, device, k, l1, epochs=80, lr=1e-2, patience=12, seed=42,
               fixed=False):
    """Treina V2 (gated) em todos os sujeitos. fixed=True → treina `epochs` fixas (sem early stop) p/ os
    gates organizarem; reporta val + train AUC ao longo do treino (diagnóstico de sub-treino)."""
    config.setup_determinism(seed)
    idx = np.arange(len(y))
    tr_rel, va_rel = stratified_val_indices(y, 0.1, seed)
    node = _zscore(mean, idx)
    mk = lambda ii, sh, dl=False: DataLoader(
        make_dynamic_dataset(mean[ii], var[ii], persist[ii], y[ii], k=k, node_feat=node[ii]),
        batch_size=16, shuffle=sh, drop_last=dl)
    tr_l, va_l = mk(tr_rel, True, True), mk(va_rel, False)
    torch.manual_seed(seed)
    model = BrainGNNDyn(indim=R, R=R, ratio=RATIO, edge_mode="gated").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-3)
    best, best_state, bad, best_train = -1.0, None, 0, 0.0
    for ep in range(epochs):
        model.train()
        for b in tr_l:
            b = b.to(device); opt.zero_grad()
            out, _, _, s1, s2 = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
            s1 = s1.view(b.num_graphs, -1); s2 = s2.view(b.num_graphs, -1)
            loss = F.nll_loss(out, b.y) + LAMB_TPK * (topk_loss(s1, RATIO) + topk_loss(s2, RATIO))
            loss = loss + LAMB_GLC * sum(consist_loss(s1[b.y == c]) for c in range(2)) + l1 * model.gate_l1
            loss.backward(); opt.step()
        va = _auc(model, va_l, device)
        best_train = max(best_train, _auc(model, tr_l, device))
        if va > best:
            best, bad = va, 0
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
        if not fixed and bad >= patience:
            break
    if fixed:                                            # estrutura: usa o modelo FINAL (gates organizados)
        print(f"[train] V2 gated FIXA {epochs}ep · val={va:.3f} best_val={best:.3f} train(max)={best_train:.3f}",
              flush=True)
    else:
        if best_state:
            model.load_state_dict(best_state)
        print(f"[train] V2 gated early-stop · best_val={best:.3f} train(max)={best_train:.3f}", flush=True)
    return model, node


def _gate_stats(model, mean, var, persist, y, node, R, device, k, n=120):
    """Distribuição dos gates da conv1 sobre uma amostra de sujeitos: poda ou difuso?"""
    model.eval(); gs = []
    for i in range(0, min(n * 7, len(y)), 7):
        ds = make_dynamic_dataset(mean[i:i+1], var[i:i+1], persist[i:i+1], y[i:i+1], k=k, node_feat=node[i:i+1])
        b = next(iter(DataLoader(ds, batch_size=1))).to(device)
        with torch.no_grad():
            model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
        gs.append(model.conv1._last_w.squeeze(-1).cpu().numpy())
    g = np.concatenate(gs)
    return dict(mean=float(g.mean()), std=float(g.std()), frac_lt0_1=float((g < 0.1).mean()),
                frac_gt0_9=float((g > 0.9).mean()), frac_mid=float(((g >= 0.1) & (g <= 0.9)).mean()))


@torch.no_grad()
def _edge_importance(model, mean, var, persist, y, node, R, device, k):
    """Para cada sujeito (batch=1), lê o gate da conv1 por aresta → matriz (R,R) de importância acumulada."""
    model.eval()
    imp = {"all": np.zeros((R, R)), 1: np.zeros((R, R)), 0: np.zeros((R, R))}
    cnt = {"all": 0, 1: 0, 0: 0}
    for i in range(len(y)):
        ds = make_dynamic_dataset(mean[i:i + 1], var[i:i + 1], persist[i:i + 1], y[i:i + 1], k=k,
                                  node_feat=node[i:i + 1])
        b = next(iter(DataLoader(ds, batch_size=1))).to(device)
        model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
        ei = model.conv1._last_ei.cpu().numpy()              # (2,E) c/ self-loops
        w = model.conv1._last_w.squeeze(-1).cpu().numpy()    # (E,)
        M = np.zeros((R, R))
        for (s, d), wv in zip(ei.T, w):
            if s != d:
                M[s, d] = wv
        M = (M + M.T) / 2                                    # não-direcionado
        imp["all"] += M; cnt["all"] += 1
        g = int(y[i]); imp[g] += M; cnt[g] += 1
    for kk in imp:
        imp[kk] /= max(cnt[kk], 1)
    return imp


def _network_matrix(edge_imp, yeo, nnet=7):
    """Importância média por par de redes Yeo (inclui 0=subcort). Retorna (8x8) e contagens."""
    R = edge_imp.shape[0]
    S = np.zeros((nnet + 1, nnet + 1)); C = np.zeros((nnet + 1, nnet + 1))
    iu = np.triu_indices(R, k=1)
    for i, j in zip(*iu):
        a, b = yeo[i], yeo[j]
        S[a, b] += edge_imp[i, j]; C[a, b] += 1
        if a != b:
            S[b, a] += edge_imp[i, j]; C[b, a] += 1
    return np.divide(S, C, out=np.zeros_like(S), where=C > 0)


def run(atlas="cc200", strategy="filt_global", k=50, l1=0.001, W=20, frac=0.25, device=None,
        epochs=80, fixed=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub = {"cc200": ("rois_cc200", "_rois_cc200.1D")}[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub[0]),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          sub[1], fd_thresh=config.FD_THRESH)
    y = data["y"]
    mean, var, persist = build_dynamic(data["ts"], tag=f"{atlas}_{strategy}", W=W, frac=frac)
    R = mean.shape[1]
    yeo = build_yeo_for_atlas(atlas, n_networks=7).astype(int)
    dist = load_dist(atlas)
    print(f"[setup] R={R} · Yeo-7 mapeadas={int((yeo>0).sum())}/{R} · l1={l1} epochs={epochs} fixed={fixed}",
          flush=True)

    model, node = _train_all(mean, var, persist, y, R, device, k, l1, epochs=epochs, fixed=fixed)
    gst = _gate_stats(model, mean, var, persist, y, node, R, device, k)
    print(f"[gates] média={gst['mean']:.3f} std={gst['std']:.3f} | <0.1={gst['frac_lt0_1']:.1%} "
          f">0.9={gst['frac_gt0_9']:.1%} meio={gst['frac_mid']:.1%}  "
          f"→ {'PODOU (bimodal)' if gst['frac_mid'] < 0.5 else 'DIFUSO (não podou)'}", flush=True)
    imp = _edge_importance(model, mean, var, persist, y, node, R, device, k)

    # matriz rede×rede (geral) e diferença ASD−TD
    netmat = _network_matrix(imp["all"], yeo)
    netdiff = _network_matrix(imp[1] - imp[0], yeo)
    iu = np.triu_indices(R, k=1)
    diff = imp[1] - imp[0]

    # longo vs curto alcance (terços de distância)
    d = dist[iu]; w_all = imp["all"][iu]; w_diff = diff[iu]
    q = np.quantile(d, [1/3, 2/3]); band = np.digitize(d, q)
    rng = {b: (float(w_all[band == b].mean()), float(w_diff[band == b].mean())) for b in range(3)}

    # top arestas por |ASD−TD|
    order = np.argsort(-np.abs(w_diff))[:25]
    top_edges = [{"roi_i": int(iu[0][o]), "roi_j": int(iu[1][o]),
                  "net_i": YEO7[yeo[iu[0][o]]], "net_j": YEO7[yeo[iu[1][o]]],
                  "dist_mm": round(float(d[o]), 1), "asd_minus_td": round(float(w_diff[o]), 4),
                  "asd": round(float(imp[1][iu[0][o], iu[1][o]]), 4),
                  "td": round(float(imp[0][iu[0][o], iu[1][o]]), 4)} for o in order]

    # top pares de rede por |ASD−TD|
    names = [YEO7[i] for i in range(8)]
    pair_diff = []
    for a in range(8):
        for bb in range(a, 8):
            pair_diff.append((names[a], names[bb], round(float(netdiff[a, bb]), 4)))
    pair_diff.sort(key=lambda t: -abs(t[2]))

    out = dict(atlas=atlas, k=k, l1=l1, epochs=epochs, fixed=fixed, gate_stats=gst, yeo_names=YEO7,
               network_importance=netmat.round(4).tolist(),
               network_asd_minus_td=netdiff.round(4).tolist(),
               range_importance={"short": rng[0], "mid": rng[1], "long": rng[2],
                                 "_format": "(importância_média, asd_menos_td)"},
               top_network_pairs_asd_vs_td=pair_diff[:15],
               top_edges_asd_vs_td=top_edges)
    sfx = f"_l1{l1}" + ("_fixed" if fixed else "")
    path = config.OUTPUTS / f"structure_{atlas}_{strategy}{sfx}.json"
    path.write_text(json.dumps(out, indent=2))

    print("\n=== ESTRUTURA APRENDIDA (V2 gated+poda) ===", flush=True)
    print("Importância por ALCANCE (curto/médio/longo) — (média, ASD−TD):")
    for nm, b in [("curto", 0), ("médio", 1), ("longo", 2)]:
        print(f"  {nm:<6} média={rng[b][0]:.4f}  ASD−TD={rng[b][1]:+.4f}", flush=True)
    print("\nTop pares de REDE por |ASD−TD|:")
    for a, b, v in pair_diff[:10]:
        print(f"  {a:<16}× {b:<16} ASD−TD={v:+.4f}", flush=True)
    print(f"\n[saved] {path}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--l1", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--fixed", action="store_true", help="treino fixo (sem early stop) p/ cristalizar gates")
    run(**vars(ap.parse_args()))
