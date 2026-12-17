"""Runner LOSO transdutivo da GNN hierárquica cérebro→população (modelo central do SIGMA).

Nível 1 (cérebro): nó = perfil de FC do ROI; arestas = scaffold geométrico (kNN distância ∪ same-Yeo)
com edge_attr=[gauss(dist), same_yeo, fc_do_sujeito]. Nível 2: grafo populacional demográfico
site-debiased. End-to-end na GPU. Mede AUC + ACURÁCIA. Ablações: --no-pop, --no-fc-edge.

Uso: python -m sigma.experiments.run_hier --atlas cc400 --strategy nofilt_noglobal
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.eval.loso import loso_splits, stratified_val_indices
from sigma.eval.stats import delong_roc_test
from sigma.models.hierarchical import HierarchicalBrainPopGNN
from sigma.models.population_graph import build_demographic_adjacency
from sigma._reuse import ensure_reuse_on_path

ensure_reuse_on_path()
from tools.atlas_coords import load_dist, build_yeo_for_atlas, knn_graph_from_dist  # noqa: E402

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D", 392), "cc200": ("rois_cc200", "_rois_cc200.1D", 200)}


def _vec_to_mat(vec, n):
    """Reconstrói FC (n,n) simétrica do triângulo superior vetorizado (diag=1)."""
    M = np.eye(n, dtype=np.float32)
    iu = np.triu_indices(n, 1)
    M[iu] = vec; M[(iu[1], iu[0])] = vec
    return M


def _build_scaffold(atlas, n, k=10, sigma=20.0):
    """edge_index (2,E) = kNN(distância) ∪ same-Yeo(>0); + gauss(dist) e same_yeo por aresta."""
    dist = load_dist(atlas)
    yeo = build_yeo_for_atlas(atlas)
    ei_knn, _ = knn_graph_from_dist(dist, k=k, sigma=sigma)
    # arestas same-Yeo (só redes corticais, yeo>0)
    same = (yeo[:, None] == yeo[None, :]) & (yeo[:, None] > 0)
    np.fill_diagonal(same, False)
    src, dst = np.where(same)
    ei = np.concatenate([ei_knn, np.stack([src, dst])], axis=1)
    ei = np.unique(ei, axis=1)                                   # dedup
    d = dist[ei[0], ei[1]]
    gauss = np.exp(-(d ** 2) / (2 * sigma ** 2)).astype(np.float32)
    same_yeo = ((yeo[ei[0]] == yeo[ei[1]]) & (yeo[ei[0]] > 0)).astype(np.float32)
    return ei.astype(np.int64), gauss, same_yeo


def _brain_data(node_feat, fc_mat, ei, gauss, same_yeo, use_fc_edge):
    fc_e = fc_mat[ei[0], ei[1]].astype(np.float32) if use_fc_edge else np.zeros(ei.shape[1], np.float32)
    ea = torch.tensor(np.stack([gauss, same_yeo, fc_e], axis=1))   # (E, 3)
    return Data(x=torch.tensor(node_feat), edge_index=torch.tensor(ei), edge_attr=ea)


def _eval(model, batch, pop_adj, y, mask, device):
    model.eval()
    with torch.no_grad():
        logits = model(batch.to(device), pop_adj)
        p = torch.softmax(logits, 1)[:, 1].cpu().numpy()
    return p[mask], y[mask]


def main(atlas="cc400", strategy="nofilt_noglobal", k=10, epochs=200, use_pop=True,
         use_fc_edge=True, n_seeds=1, val_frac=0.1, patience_lim=25, n_jobs=-1):
    config.setup_determinism()
    sub, suffix, n = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[1/4] {tag}: FC + demografia + scaffold (dist+Yeo) ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    FCv = ext.extract_families(data["ts"], tag=tag)["FC"]
    y, sites, age, sex = (np.asarray(data["y"]), np.asarray(data["sites"]), data["age"], data["sex"])
    ei, gauss, same_yeo = _build_scaffold(atlas, n, k=k)
    print(f"      sujeitos {len(y)} | scaffold E={ei.shape[1]} | use_pop={use_pop} use_fc_edge={use_fc_edge}")

    print("[2/4] grafos do cérebro (nó=perfil FC reduzido por PCA) ...")
    from sklearn.decomposition import PCA
    mats = np.stack([_vec_to_mat(FCv[s], n) for s in range(len(y))])     # (S, n, n)
    # nó = perfil de FC do ROI, reduzido por PCA (392→node_dim) p/ caber na GPU.
    # PCA não-supervisionado (sem rótulos); reduz memória ~6×.
    prof = mats.reshape(-1, n)                                            # (S*n, n)
    node_dim = min(64, n)
    feats = PCA(n_components=node_dim, random_state=config.SEED).fit_transform(prof)
    feats = feats.reshape(len(y), n, node_dim).astype(np.float32)         # (S, n, node_dim)
    brains = [_brain_data(feats[s], mats[s], ei, gauss, same_yeo, use_fc_edge) for s in range(len(y))]
    pop_adj = build_demographic_adjacency(age, sex, sites, mode="exclude_site").to(device) if use_pop else None

    seeds = config.SEEDS[:n_seeds]
    print(f"[3/4] LOSO transdutivo (device={device}) — {len(seeds)} seed(s)={seeds} ...")
    batch = next(iter(DataLoader(brains, batch_size=len(brains)))).to(device)   # 1× (todos os sujeitos)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    def _auc(logits, idx):
        p = torch.softmax(logits.detach(), 1)[idx, 1].cpu().numpy()
        yy = y[idx]
        return roc_auc_score(yy, p) if len(set(yy.tolist())) > 1 else 0.5

    seed_probs = []                                              # (n_seeds, N) p/ pooling + dispersão
    diag = []                                                    # (best_train, best_val) por fold/seed
    for seed in seeds:
        probs = np.zeros(len(y))
        for i, (test_site, train_sites) in enumerate(loso_splits(sorted(set(sites))), 1):
            te = (sites == test_site)
            # validação estratificada DENTRO dos sites de treino (early stopping leakage-free)
            pool = np.where(np.isin(sites, list(train_sites)))[0]
            tr_rel, va_rel = stratified_val_indices(y[pool], val_frac, seed)
            tr_idx, va_idx = pool[tr_rel], pool[va_rel]
            trm = torch.zeros(len(y), dtype=torch.bool, device=device); trm[tr_idx] = True
            torch.manual_seed(seed)
            model = HierarchicalBrainPopGNN(node_in=brains[0].x.shape[1], edge_dim=3, brain_hidden=32,
                                            emb_dim=32, pop_hidden=32, use_pop=use_pop).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            best_val, best_state, best_train, patience = -1.0, None, -1.0, 0
            for ep in range(epochs):
                model.train(); opt.zero_grad()
                logits = model(batch, pop_adj)
                F.cross_entropy(logits[trm], yt[trm]).backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    lg = model(batch, pop_adj)
                tr_auc, va_auc = _auc(lg, tr_idx), _auc(lg, va_idx)
                best_train = max(best_train, tr_auc)
                if (ep + 1) % 50 == 0:
                    print(f"    [{test_site} ep{ep+1}] train={tr_auc:.3f} val={va_auc:.3f}", flush=True)
                if va_auc > best_val:
                    best_val, patience = va_auc, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience += 1
                    if patience >= patience_lim:
                        break
            if best_state:
                model.load_state_dict(best_state)
            p, _ = _eval(model, batch, pop_adj, y, np.ones(len(y), bool), device)
            probs[te] = p[te]
            diag.append((best_train, best_val))
        seed_probs.append(probs)
        bt = np.mean([d[0] for d in diag]); bv = np.mean([d[1] for d in diag])
        print(f"  seed {seed}: test AUC={roc_auc_score(y, probs):.3f} | "
              f"best_train={bt:.3f} best_val={bv:.3f} (médias dos folds)", flush=True)

    seed_probs = np.array(seed_probs)
    probs = seed_probs.mean(0)                                  # pooled (média das seeds)
    per_seed_auc = [roc_auc_score(y, sp) for sp in seed_probs]
    auc = roc_auc_score(y, probs)
    acc = accuracy_score(y, (probs > 0.5).astype(int))
    if len(seeds) > 1:
        print(f"  AUC por seed: média={np.mean(per_seed_auc):.3f} ± {np.std(per_seed_auc):.3f} "
              f"| pooled={auc:.3f}")
    print(f"\n[4/4] HierarchicalBrainPopGNN [{tag}] use_pop={use_pop} use_fc_edge={use_fc_edge}: "
          f"AUC={auc:.3f}  ACC={acc:.3f}")
    out = config.OUTPUTS / "hier"; out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"probs_{tag}_pop{int(use_pop)}_fc{int(use_fc_edge)}.npy", probs)
    return auc, acc, probs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--no-pop", action="store_true")
    ap.add_argument("--no-fc-edge", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=1, help="1 = gate rápido; 5 = número defensável")
    ap.add_argument("--patience", type=int, default=25, help="early stopping (épocas sem melhora no val)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, k=a.k, epochs=a.epochs,
         use_pop=not a.no_pop, use_fc_edge=not a.no_fc_edge, n_seeds=a.n_seeds,
         val_frac=a.val_frac, patience_lim=a.patience)
