"""Track B — LOSO do BrainGNNDyn (grafo dinâmico por sujeito), com PORTÃO de underfit.

Modo --gate: roda poucos folds e reporta TRAIN AUC (a métrica que matou o temporal antigo). Se a versão
dinâmica não fitar o treino (>0.7), paramos antes do LOSO completo. Modo normal: LOSO multi-seed.

  python -m sigma.experiments.run_braingnn_dyn --gate          # portão barato
  python -m sigma.experiments.run_braingnn_dyn                 # LOSO completo
  python -m sigma.experiments.run_braingnn_dyn --learn-edges   # Modelo 2 (arestas aprendidas)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.eval.loso import loso_splits, stratified_val_indices, assert_no_site_leakage
from sigma.experiments.dynamic_data import build_dynamic, make_dynamic_dataset
from sigma.experiments.roiseries import load_roiseries
from sigma.models.braingnn import topk_loss, consist_loss
from sigma.models.braingnn_dyn import BrainGNNDyn

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}
RATIO, LAMB_TPK, LAMB_GLC = 0.5, 0.1, 0.1


def _zscore_nodes(mean, train_idx):
    R = mean.shape[1]
    tr = mean[train_idx].reshape(-1, R)
    mu, sd = tr.mean(0), tr.std(0) + 1e-8
    return ((mean - mu) / sd).astype(np.float32)


@torch.no_grad()
def _auc(model, loader, device):
    model.eval()
    ps, ys = [], []
    for b in loader:
        b = b.to(device)
        out = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)[0]
        ps.extend(torch.exp(out)[:, 1].cpu().numpy().tolist())
        ys.extend(b.y.cpu().numpy().tolist())
    ps, ys = np.array(ps), np.array(ys)
    return (roc_auc_score(ys, ps) if len(set(ys.tolist())) > 1 else 0.5), ps, ys


def _train_fold(mean, var, persist, y, tr_idx, va_idx, te_idx, R, seed, device, epochs, lr,
                patience, k, learn_edges, track_train=False, reg=None, edge_mode=None, l1=0.0):
    reg = reg or {}
    node = _zscore_nodes(mean, np.concatenate([tr_idx, va_idx]))
    mk = lambda idx, sh, dl=False: DataLoader(
        make_dynamic_dataset(mean[idx], var[idx], persist[idx], y[idx], k=k, node_feat=node[idx]),
        batch_size=16, shuffle=sh, drop_last=dl)
    tr_l, va_l, te_l = mk(tr_idx, True, True), mk(va_idx, False), mk(te_idx, False)

    torch.manual_seed(seed)
    model = BrainGNNDyn(indim=R, R=R, ratio=RATIO, learn_edges=learn_edges, edge_mode=edge_mode,
                        dim1=reg.get("dim", 32), dim2=reg.get("dim", 32),
                        dropout=reg.get("dropout", 0.5), edge_dropout=reg.get("edge_dropout", 0.0),
                        input_dropout=reg.get("input_dropout", 0.0)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=reg.get("weight_decay", 5e-3))
    best_val, best_state, bad, best_train = -1.0, None, 0, 0.0
    for _ in range(epochs):
        model.train()
        for b in tr_l:
            b = b.to(device)
            opt.zero_grad()
            out, _, _, s1, s2 = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
            s1 = s1.view(b.num_graphs, -1); s2 = s2.view(b.num_graphs, -1)
            loss = F.nll_loss(out, b.y) + LAMB_TPK * (topk_loss(s1, RATIO) + topk_loss(s2, RATIO))
            loss = loss + LAMB_GLC * sum(consist_loss(s1[b.y == c]) for c in range(2))
            if l1 > 0:                                          # poda (modo gated): L1 nos gates
                loss = loss + l1 * model.gate_l1
            loss.backward(); opt.step()
        va = _auc(model, va_l, device)[0]
        if track_train:
            best_train = max(best_train, _auc(model, tr_l, device)[0])
        if va > best_val:
            best_val, bad = va, 0
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    te_auc, tp, ty = _auc(model, te_l, device)
    return te_auc, tp, ty, best_val, best_train


def _load(atlas, strategy, W, frac):
    sub, suffix = _ROIS[atlas]
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    print(f"[load] {len(data['y'])} sujeitos · {len(set(data['sites']))} sites", flush=True)
    mean, var, persist = build_dynamic(data["ts"], tag=f"{atlas}_{strategy}", W=W, frac=frac)
    print(f"[dyn] mean/var/persist {mean.shape} (W={W}, frac={frac}) pronto", flush=True)
    return data, mean, var, persist


def gate(atlas="cc200", strategy="filt_global", epochs=60, lr=1e-2, k=20, W=20, frac=0.25,
         learn_edges=False, n_folds=3, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data, mean, var, persist = _load(atlas, strategy, W, frac)
    y, sites = data["y"], data["sites"]
    R = mean.shape[1]
    config.setup_determinism(42)
    splits = loso_splits(sorted(set(sites)))[:n_folds]
    print(f"\n=== PORTÃO DE UNDERFIT (train AUC) — {n_folds} folds, {epochs} ep ===", flush=True)
    trains, tests = [], []
    for test_site, train_sites in splits:
        train_pool = np.where(np.isin(sites, list(train_sites)))[0]
        te_idx = np.where(sites == test_site)[0]
        tr_rel, va_rel = stratified_val_indices(y[train_pool], 0.1, 42)
        tr_idx, va_idx = train_pool[tr_rel], train_pool[va_rel]
        te_auc, _, _, bv, bt = _train_fold(mean, var, persist, y, tr_idx, va_idx, te_idx, R, 42,
                                           device, epochs, lr, 999, k, learn_edges, track_train=True)
        trains.append(bt); tests.append(te_auc)
        print(f"  site={test_site:<12} TRAIN AUC={bt:.3f}  val={bv:.3f}  test={te_auc:.3f}", flush=True)
    mt = float(np.mean(trains))
    print(f"\nTRAIN AUC médio = {mt:.3f}  →  {'FITA ✓ (segue p/ LOSO)' if mt > 0.7 else 'UNDERFIT ✗ (revisar)'}",
          flush=True)
    return mt


REG_DEFAULT = {"dim": 32, "dropout": 0.5, "weight_decay": 5e-3, "edge_dropout": 0.0, "input_dropout": 0.0}

# configs do sweep de regularização (selecionadas por VAL AUC, leakage-safe)
REG_GRID = {
    "baseline":   {},                                                            # atual
    "dropedge":   {"edge_dropout": 0.3},                                         # DropEdge moderado
    "dropedge+":  {"edge_dropout": 0.5, "weight_decay": 1e-2},                   # DropEdge forte + wd
    "narrow":     {"dim": 16, "edge_dropout": 0.3, "weight_decay": 1e-2},        # menos capacidade
    "heavy":      {"edge_dropout": 0.5, "input_dropout": 0.2, "dropout": 0.6, "weight_decay": 2e-2},
    "deep_reg":   {"dim": 48, "edge_dropout": 0.5, "weight_decay": 2e-2, "dropout": 0.6},  # mais largo + reg forte
}


def reg_sweep(atlas="cc200", strategy="filt_global", epochs=80, lr=1e-2, k=20, W=20, frac=0.25,
              learn_edges=False, n_folds=6, device=None):
    """Sweep de regularização: para cada config, treina n_folds (seed 42) e reporta VAL AUC médio +
    gap train-val. Seleciona a config que melhor generaliza (maior val) sem colapsar."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data, mean, var, persist = _load(atlas, strategy, W, frac)
    y, sites = data["y"], data["sites"]
    R = mean.shape[1]
    splits = loso_splits(sorted(set(sites)))[:n_folds]
    print(f"\n=== SWEEP DE REGULARIZAÇÃO ({n_folds} folds, seed 42, sel. por VAL AUC) ===", flush=True)
    results = {}
    for name, reg in REG_GRID.items():
        cfg = {**REG_DEFAULT, **reg}
        config.setup_determinism(42)
        vals, trains, tests = [], [], []
        for test_site, train_sites in splits:
            train_pool = np.where(np.isin(sites, list(train_sites)))[0]
            te_idx = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[train_pool], 0.1, 42)
            tr_idx, va_idx = train_pool[tr_rel], train_pool[va_rel]
            te_auc, _, _, bv, bt = _train_fold(mean, var, persist, y, tr_idx, va_idx, te_idx, R, 42,
                                               device, epochs, lr, 12, k, learn_edges,
                                               track_train=True, reg=cfg)
            vals.append(bv); trains.append(bt); tests.append(te_auc)
        mv, mt, mte = float(np.mean(vals)), float(np.mean(trains)), float(np.mean(tests))
        results[name] = dict(val=mv, train=mt, test=mte, gap=mt - mv, cfg=reg)
        print(f"  {name:<10} val={mv:.3f}  test={mte:.3f}  train={mt:.3f}  gap(tr-val)={mt-mv:.3f}  {reg}",
              flush=True)
    best = max(results, key=lambda n: results[n]["val"])
    print(f"\nMELHOR por VAL AUC: '{best}'  val={results[best]['val']:.3f}  cfg={results[best]['cfg']}",
          flush=True)
    (config.OUTPUTS / f"dyn_regsweep_{atlas}_{strategy}.json").write_text(json.dumps(results, indent=2))
    return best, results[best]["cfg"]


def run(atlas="cc200", strategy="filt_global", epochs=100, lr=1e-2, patience=12, k=20, W=20,
        frac=0.25, learn_edges=False, seeds=None, device=None, reg=None, edge_mode=None, l1=0.0):
    seeds = seeds or config.SEEDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    reg = {**REG_DEFAULT, **(reg or {})}
    data, mean, var, persist = _load(atlas, strategy, W, frac)
    y, sites = data["y"], data["sites"]
    R = mean.shape[1]
    splits = loso_splits(sorted(set(sites)))
    mode_tag = edge_mode or ("feat_mlp" if learn_edges else "feat_linear")
    tag = f"{atlas}_{strategy}_{mode_tag}" + (f"_l1{l1}" if l1 > 0 else "")
    per_seed = []
    for seed in seeds:
        config.setup_determinism(seed)
        fold_auc, all_p, all_y = [], [], []
        for test_site, train_sites in splits:
            assert_no_site_leakage(train_sites, test_site)
            train_pool = np.where(np.isin(sites, list(train_sites)))[0]
            te_idx = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[train_pool], 0.1, seed)
            tr_idx, va_idx = train_pool[tr_rel], train_pool[va_rel]
            te_auc, tp, ty, bv, _ = _train_fold(mean, var, persist, y, tr_idx, va_idx, te_idx, R,
                                                seed, device, epochs, lr, patience, k, learn_edges,
                                                reg=reg, edge_mode=edge_mode, l1=l1)
            fold_auc.append(te_auc); all_p.extend(tp.tolist()); all_y.extend(ty.tolist())
            print(f"  seed={seed} site={test_site:<12} n={len(te_idx):3d} AUC={te_auc:.3f} (val {bv:.3f})",
                  flush=True)
        all_p, all_y = np.array(all_p), np.array(all_y)
        per_seed.append(dict(seed=seed, pooled_auc=roc_auc_score(all_y, all_p),
                             mean_fold_auc=float(np.nanmean(fold_auc)),
                             acc=accuracy_score(all_y, (all_p >= 0.5).astype(int))))
        s = per_seed[-1]
        print(f"[seed {seed}] pooled={s['pooled_auc']:.3f} mean-fold={s['mean_fold_auc']:.3f} acc={s['acc']:.3f}",
              flush=True)
    mf = np.array([s["mean_fold_auc"] for s in per_seed]); pa = np.array([s["pooled_auc"] for s in per_seed])
    ac = np.array([s["acc"] for s in per_seed])
    summary = dict(model=f"braingnn_dyn{'_learn' if learn_edges else ''}", atlas=atlas, strategy=strategy,
                   W=W, frac=frac, k=k, learn_edges=learn_edges, reg=reg, per_seed=per_seed,
                   mean_fold_auc_mean=float(mf.mean()), mean_fold_auc_std=float(mf.std()),
                   pooled_auc_mean=float(pa.mean()), pooled_auc_std=float(pa.std()),
                   acc_mean=float(ac.mean()), acc_std=float(ac.std()))
    out_path = config.OUTPUTS / f"braingnn_dyn_{tag}_loso.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== BrainGNNDyn{'(+learn)' if learn_edges else ''} LOSO {tag} ===")
    print(f"mean-fold AUC = {mf.mean():.3f} ± {mf.std():.3f}  (piso BrainGNN estático=0.645)")
    print(f"pooled AUC    = {pa.mean():.3f} ± {pa.std():.3f}  (piso=0.594)")
    print(f"accuracy      = {ac.mean():.3f} ± {ac.std():.3f}  (piso=0.572)")
    print(f"[saved] {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--gate", action="store_true", help="portão de underfit (poucos folds, train AUC)")
    ap.add_argument("--sweep", action="store_true", help="sweep de regularização (sel. por val AUC)")
    ap.add_argument("--learn-edges", dest="learn_edges", action="store_true")
    ap.add_argument("--edge-mode", dest="edge_mode", default=None,
                    choices=["feat_linear", "feat_mlp", "nodes_only", "gated"],
                    help="nodes_only=Variante 1 'peso 0'; gated=Variante 2 'poda' (use --l1)")
    ap.add_argument("--l1", type=float, default=0.0, help="penalidade L1 nos gates (modo gated → poda)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--W", type=int, default=20)
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = vars(ap.parse_args())
    is_gate = a.pop("gate"); is_sweep = a.pop("sweep")
    t0 = time.time()
    if is_gate:
        gate(atlas=a["atlas"], strategy=a["strategy"], epochs=min(a["epochs"], 60), lr=a["lr"],
             k=a["k"], W=a["W"], frac=a["frac"], learn_edges=a["learn_edges"])
    elif is_sweep:
        reg_sweep(atlas=a["atlas"], strategy=a["strategy"], epochs=min(a["epochs"], 80), lr=a["lr"],
                  k=a["k"], W=a["W"], frac=a["frac"], learn_edges=a["learn_edges"])
    else:
        run(**a)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)
