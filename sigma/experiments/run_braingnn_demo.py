"""Desenho do George — BrainGNN → embedding → [denoise] → concat(age,sex) → MLP, sob LOSO.

Compara 3 variantes contra o piso (mean-fold 0.645), todas no MESMO protocolo LOSO indutivo leakage-free:
- concat : z → concat[age,sex] → MLP (sem denoise) — baseline justo p/ os denoisers.
- combat : z → ComBat-GAM(z; preserva age+sex, leakfree) → concat[age,sex] → MLP (2 estágios; MESMO
           backbone do concat → o delta é PURAMENTE o ComBat).
- adv    : z com adversário GRL de site (fim-a-fim) → concat[age,sex] → MLP.

Também reporta o SITE-EFFECT no embedding z antes/depois do ComBat (quanto de site é decodável) — a
medida direta de "fechou a calibração entre sites?".

  python -m sigma.experiments.run_braingnn_demo --atlas cc200 --strategy filt_global --epochs 100
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.eval.loso import loso_splits, stratified_val_indices, assert_no_site_leakage
from sigma.experiments.braingnn_data import build_connectomes, topk_edges
from sigma.experiments.roiseries import load_roiseries
from sigma.models.braingnn import topk_loss, consist_loss
from sigma.models.braingnn_demo import BrainGNNDemo, DemoMLP

ensure_reuse_on_path()
from tools.harmonization import harmonize_loso, site_effect_score  # noqa: E402

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}
RATIO, LAMB_TPK, LAMB_GLC, LAMB_ADV = 0.5, 0.1, 0.1, 0.3


def _demo(data, idx, age_mu, age_sd):
    """Covariáveis [idade z-scored, sexo 0/1] (sexo: ABIDE 1=M,2=F → fem=1)."""
    age_z = (data["age"][idx] - age_mu) / age_sd
    sex01 = (data["sex"][idx] == 2).astype(np.float32)
    return np.stack([age_z, sex01], axis=1).astype(np.float32)


def _make_ds(fc, pcorr, y, demo, site, k=20):
    R = fc.shape[1]
    eye = torch.eye(R, dtype=torch.float32)
    ds = []
    for i in range(fc.shape[0]):
        ei, ea = topk_edges(pcorr[i], k=k)
        d = Data(x=torch.from_numpy(fc[i]), edge_index=ei, edge_attr=ea, pos=eye.clone(),
                 y=torch.tensor([int(y[i])], dtype=torch.long),
                 demo=torch.from_numpy(demo[i]).view(1, -1),
                 site=torch.tensor([int(site[i])], dtype=torch.long))
        ds.append(d)
    return ds


def _backbone_loss(o, b, use_adv):
    s1 = o["s1"].view(b.num_graphs, -1)
    s2 = o["s2"].view(b.num_graphs, -1)
    loss = F.nll_loss(o["logits"], b.y)
    loss = loss + LAMB_TPK * (topk_loss(s1, RATIO) + topk_loss(s2, RATIO))
    loss = loss + LAMB_GLC * sum(consist_loss(s1[b.y == c]) for c in range(2))
    if use_adv:
        loss = loss + F.cross_entropy(o["adv"], b.site)
    return loss


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for b in loader:
        b = b.to(device)
        o = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=b.demo)
        ps.extend(torch.exp(o["logits"])[:, 1].cpu().numpy().tolist())
        ys.extend(b.y.cpu().numpy().tolist())
    return np.array(ps), np.array(ys)


@torch.no_grad()
def _embed(model, loader, device):
    """Extrai o embedding z (frozen) para o ComBat."""
    model.eval()
    zs = []
    for b in loader:
        b = b.to(device)
        z, _, _ = model.backbone(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
        zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)


def _train_gnn(loaders, R, n_sites, seed, device, epochs, lr, patience, use_adv, deep_head=False):
    tr_loader, va_loader = loaders
    torch.manual_seed(seed)
    model = BrainGNNDemo(indim=R, R=R, n_demo=2, ratio=RATIO,
                         adv_sites=n_sites if use_adv else 0, deep_head=deep_head).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-3)
    best_val, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        lambd = LAMB_ADV * (2.0 / (1.0 + np.exp(-10 * ep / epochs)) - 1.0)
        model.train()
        for b in tr_loader:
            b = b.to(device)
            opt.zero_grad()
            o = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=b.demo, adv_lambd=lambd)
            _backbone_loss(o, b, use_adv).backward(); opt.step()
        vp, vy = _predict(model, va_loader, device)
        va = roc_auc_score(vy, vp) if len(set(vy.tolist())) > 1 else 0.5
        if va > best_val:
            best_val, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, best_val


def _train_mlp(ztr, demotr, ytr, zva, demova, yva, seed, device, epochs=150, lr=1e-3, patience=15,
               deep_head=False):
    """2º estágio do ComBat: MLP sobre [z_harmonizado ‖ demo]."""
    torch.manual_seed(seed)
    mlp = DemoMLP(ztr.shape[1], demotr.shape[1], deep=deep_head).to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=1e-3)
    ztr_t = torch.tensor(ztr, dtype=torch.float32, device=device)
    dtr_t = torch.tensor(demotr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=device)
    zva_t = torch.tensor(zva, dtype=torch.float32, device=device)
    dva_t = torch.tensor(demova, dtype=torch.float32, device=device)
    n = len(ytr_t)
    best_val, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        mlp.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 32):
            j = perm[i:i + 32]
            if len(j) < 2:
                continue
            opt.zero_grad()
            loss = F.nll_loss(mlp(ztr_t[j], dtr_t[j]), ytr_t[j])
            loss.backward(); opt.step()
        mlp.eval()
        with torch.no_grad():
            vp = torch.exp(mlp(zva_t, dva_t))[:, 1].cpu().numpy()
        va = roc_auc_score(yva, vp) if len(set(yva.tolist())) > 1 else 0.5
        if va > best_val:
            best_val, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        mlp.load_state_dict(best_state)
    return mlp


def _fold(data, fc, pcorr, tr_idx, va_idx, te_idx, R, seed, device, epochs, lr, patience, k,
          deep_head=False):
    y = data["y"]; sites = data["sites"]
    train_pool = np.concatenate([tr_idx, va_idx])
    # z-score das features de nó (leakage-free)
    mu, sd = fc[train_pool].reshape(-1, R).mean(0), fc[train_pool].reshape(-1, R).std(0) + 1e-8
    fc_z = ((fc - mu) / sd).astype(np.float32)
    # demografia + índice de site (só sites de treino p/ o adversário)
    age_mu, age_sd = data["age"][train_pool].mean(), data["age"][train_pool].std() + 1e-8
    train_sites = sorted(set(sites[train_pool]))
    site_map = {s: i for i, s in enumerate(train_sites)}
    demo_all = {sp: _demo(data, idx, age_mu, age_sd)
                for sp, idx in [("tr", tr_idx), ("va", va_idx), ("te", te_idx)]}
    site_all = {sp: np.array([site_map.get(s, 0) for s in sites[idx]])
                for sp, idx in [("tr", tr_idx), ("va", va_idx), ("te", te_idx)]}

    def loader(idx, sp, sh, dl=False):
        ds = _make_ds(fc_z[idx], pcorr[idx], y[idx], demo_all[sp], site_all[sp], k=k)
        return DataLoader(ds, batch_size=16, shuffle=sh, drop_last=dl)

    tr_l, va_l, te_l = loader(tr_idx, "tr", True, True), loader(va_idx, "va", False), loader(te_idx, "te", False)

    out = {}
    # ── concat + (mesmo backbone) combat ─────────────────────────────────────
    m, _ = _train_gnn((tr_l, va_l), R, len(train_sites), seed, device, epochs, lr, patience,
                      use_adv=False, deep_head=deep_head)
    tp, ty = _predict(m, te_l, device)
    out["concat"] = (tp, ty)
    # ComBat no embedding (2 estágios)
    ztr = _embed(m, loader(tr_idx, "tr", False), device)
    zva = _embed(m, loader(va_idx, "va", False), device)
    zte = _embed(m, loader(te_idx, "te", False), device)
    zpool = np.vstack([ztr, zva]); sites_pool = sites[train_pool]
    cov_pool = np.vstack([demo_all["tr"], demo_all["va"]]); cov_te = demo_all["te"]
    zpool_h, zte_h = harmonize_loso(zpool, sites_pool, zte, sites[te_idx], "leakfree",
                                    covars_train=cov_pool, covars_test=cov_te)
    ntr = len(tr_idx)
    se_before = site_effect_score(zpool, sites_pool)
    se_after = site_effect_score(np.vstack([zpool_h, zte_h]),
                                 np.concatenate([sites_pool, sites[te_idx]]))
    mlp = _train_mlp(zpool_h[:ntr], demo_all["tr"], y[tr_idx], zpool_h[ntr:], demo_all["va"], y[va_idx],
                     seed, device, deep_head=deep_head)
    mlp.eval()
    with torch.no_grad():
        cp = torch.exp(mlp(torch.tensor(zte_h, dtype=torch.float32, device=device),
                           torch.tensor(cov_te, dtype=torch.float32, device=device)))[:, 1].cpu().numpy()
    out["combat"] = (cp, y[te_idx])
    out["site_effect"] = (se_before, se_after)
    # ── adversário fim-a-fim ─────────────────────────────────────────────────
    ma, _ = _train_gnn((tr_l, va_l), R, len(train_sites), seed, device, epochs, lr, patience,
                       use_adv=True, deep_head=deep_head)
    ap, ayy = _predict(ma, te_l, device)
    out["adv"] = (ap, ayy)
    return out


def run(atlas="cc200", strategy="filt_global", epochs=100, lr=1e-2, patience=12, k=20,
        seeds=None, device=None, deep_head=False):
    seeds = seeds or config.SEEDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")
    print(f"[load] {atlas}/{strategy} …", flush=True)
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    print(f"[load] {len(y)} sujeitos · {len(set(sites))} sites · ASD={y.mean():.2%}", flush=True)
    fc, pcorr = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    R = fc.shape[1]
    print(f"[connectome] R={R} pronto", flush=True)

    splits = loso_splits(sorted(set(sites)))
    variants = ["concat", "combat", "adv"]
    per_seed = {v: [] for v in variants}
    se_list = []
    for seed in seeds:
        config.setup_determinism(seed)
        acc_p = {v: ([], []) for v in variants}     # (probs, labels) pooled
        fold_auc = {v: [] for v in variants}
        for test_site, train_sites in splits:
            assert_no_site_leakage(train_sites, test_site)
            train_pool = np.where(np.isin(sites, list(train_sites)))[0]
            te_idx = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[train_pool], 0.1, seed)
            tr_idx, va_idx = train_pool[tr_rel], train_pool[va_rel]
            res = _fold(data, fc, pcorr, tr_idx, va_idx, te_idx, R, seed, device, epochs, lr, patience, k,
                        deep_head=deep_head)
            se_list.append(res["site_effect"])
            line = f"  seed={seed} site={test_site:<12} n={len(te_idx):3d}"
            for v in variants:
                tp, ty = res[v]
                au = roc_auc_score(ty, tp) if len(set(ty.tolist())) > 1 else float("nan")
                fold_auc[v].append(au); acc_p[v][0].extend(tp.tolist()); acc_p[v][1].extend(ty.tolist())
                line += f" {v}={au:.3f}"
            print(line, flush=True)
        for v in variants:
            P, Y = np.array(acc_p[v][0]), np.array(acc_p[v][1])
            per_seed[v].append(dict(seed=seed, pooled_auc=roc_auc_score(Y, P),
                                    mean_fold_auc=float(np.nanmean(fold_auc[v])),
                                    acc=accuracy_score(Y, (P >= 0.5).astype(int))))
        msg = " · ".join(f"{v}: mf={per_seed[v][-1]['mean_fold_auc']:.3f} pooled={per_seed[v][-1]['pooled_auc']:.3f}"
                         for v in variants)
        print(f"[seed {seed}] {msg}", flush=True)

    se_arr = np.array(se_list)
    summary = dict(model="braingnn_demo", atlas=atlas, strategy=strategy, n=int(len(y)),
                   seeds=list(seeds), epochs=epochs, k=k, piso_ref=dict(mean_fold=0.645, pooled=0.594),
                   site_effect_z_before=float(se_arr[:, 0].mean()), site_effect_z_after=float(se_arr[:, 1].mean()))
    for v in variants:
        mf = np.array([s["mean_fold_auc"] for s in per_seed[v]])
        pa = np.array([s["pooled_auc"] for s in per_seed[v]])
        ac = np.array([s["acc"] for s in per_seed[v]])
        summary[v] = dict(per_seed=per_seed[v], mean_fold_auc_mean=float(mf.mean()),
                          mean_fold_auc_std=float(mf.std()), pooled_auc_mean=float(pa.mean()),
                          pooled_auc_std=float(pa.std()), acc_mean=float(ac.mean()), acc_std=float(ac.std()))
    suffix = "_deephead" if deep_head else ""
    out_path = config.OUTPUTS / f"braingnn_demo_{atlas}_{strategy}{suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n================ DESENHO GEORGE — RESUMO ================", flush=True)
    print(f"{'variante':<8} {'mean-fold AUC':>16} {'pooled AUC':>16} {'acurácia':>14}")
    print(f"{'piso':<8} {'0.645':>16} {'0.594':>16} {'0.572':>14}")
    for v in variants:
        r = summary[v]
        print(f"{v:<8} {r['mean_fold_auc_mean']:.3f}±{r['mean_fold_auc_std']:.3f}    "
              f"{r['pooled_auc_mean']:.3f}±{r['pooled_auc_std']:.3f}    {r['acc_mean']:.3f}±{r['acc_std']:.3f}",
              flush=True)
    print(f"\nsite-effect no embedding z: antes={summary['site_effect_z_before']:.3f} "
          f"depois ComBat={summary['site_effect_z_after']:.3f} (chance≈{1/len(set(sites)):.3f})", flush=True)
    print(f"[saved] {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global",
                    choices=["filt_global", "filt_noglobal", "nofilt_global", "nofilt_noglobal"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--deep-head", dest="deep_head", action="store_true",
                    help="cabeça profunda (igual ao piso) em vez da rasa")
    t0 = time.time()
    run(**{k: v for k, v in vars(ap.parse_args()).items()})
    print(f"[done] {time.time() - t0:.0f}s", flush=True)
