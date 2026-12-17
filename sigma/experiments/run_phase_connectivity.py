"""FECHAMENTO RIGOROSO da conectividade de FASE — a instância CLÁSSICA do mecanismo dos papers quânticos.

Motivação (2026-07-09): 3 papers de fMRI "quântico" (QTST 2509.00711; HQCG 2408.03596; Quantum-Brain
2411.13378) codificam conectividade via FASE (phase-shifting aprendível + coerência complexa/emaranhamento).
O análogo clássico direto — coerência imaginária (ImCoh) — JÁ foi testado (run_coherence_profile.py) e perdeu:
ImCoh 0.561, pearson+imcoh 0.705 < pearson 0.724. Mas ficou INCOMPLETO:
  (1) ImCoh só na banda "broad"; nunca resolvida por banda (slow5/slow4).
  (2) Medidas de fase ROBUSTAS nunca testadas: PLI (Stam 2007) e wPLI (Vinck 2011) — baseadas no SINAL da
      diferença de fase, imunes a amplitude/ruído; mais próximas do phase-shifting APRENDÍVEL do Quantum-Brain.
  (3) Coerência COMPLEXA completa (Re+Im por aresta) nunca usada como feature conjunta.
  (4) Nunca em cc400 (melhor atlas, 0.741).
  (5) Sem fechamento estatístico (DeLong + Nadeau–Bengio + BH-FDR) como o ramo ReHo teve — só um nº solto.

Este script fecha isso: por família de FASE → logreg LOSO (dx pooled/mean-fold + site_effect) e, para as
famílias mais fiéis aos papers, o PROTOCOLO DE COMPLEMENTARIDADE do ReHo (fc / fase / concat / fusão de scores
→ DeLong pooled + Nadeau–Bengio por-fold + BH-FDR). Converte o negativo mole num negativo CITÁVEL contra os 3
papers, ou (baixa prob.) revela sinal de fase que a ImCoh-broad não pegou.

CONTROLE POSITIVO: pearson DEVE bater ~0.724 (cc200) / ~0.741 (cc400) — pipeline validado.
CRITÉRIO PRÉ-REGISTRADO (= ReHo): fase "ganha" só se (a) dx > pearson, OU (b) concat/fusão > pearson E
sobrevive Nadeau–Bengio + BH-FDR. Senão = negativo rigoroso, fecha a direção quântico-fase.

  python -m sigma.experiments.run_phase_connectivity --atlas cc200            # ~min
  python -m sigma.experiments.run_phase_connectivity --atlas cc400            # mais lento (E~76k)
  python -m sigma.experiments.run_phase_connectivity --atlas cc200 --n-subjects 80   # smoke
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import detrend, get_window
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.eval.loso import assert_no_site_leakage, loso_splits
from sigma.experiments.diag_edge_ladder import _logreg_loso
from sigma.experiments.roiseries import load_roiseries

ensure_reuse_on_path()
from tools.harmonization import site_effect_score  # noqa: E402
from tools.stats import benjamini_hochberg, corrected_resampled_ttest, delong_roc_test  # noqa: E402

# TR (s) por site — protocolos ABIDE I (mesma tabela de run_coherence_profile, só p/ mapear bins FFT → Hz).
SITE_TR = {"CALTECH": 2.0, "CMU": 2.0, "KKI": 2.5, "LEUVEN_1": 1.6667, "LEUVEN_2": 1.6667,
           "MAX_MUN": 3.0, "NYU": 2.0, "OHSU": 2.5, "OLIN": 1.5, "PITT": 1.5, "SBL": 2.2,
           "SDSU": 2.0, "STANFORD": 2.0, "TRINITY": 2.0, "UCLA_1": 3.0, "UCLA_2": 3.0,
           "UM_1": 2.0, "UM_2": 2.0, "USM": 2.0, "YALE": 2.0}

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}
BANDS = {"broad": (0.01, 0.10), "slow5": (0.01, 0.027), "slow4": (0.027, 0.073)}
PEARSON_REF = {"cc200": 0.724, "cc400": 0.741}


def _pearson_edges(ts):
    z = (ts - ts.mean(0)) / (ts.std(0) + 1e-8)
    fc = np.corrcoef(z.T)
    iu = np.triu_indices(fc.shape[0], k=1)
    return fc[iu].astype(np.float32)


def _phase_edges(ts, tr):
    """ts (T,N) → dict de vetores de aresta por família ESPECTRAL/FASE (triângulo sup k=1).

    FFT única (Hann+detrend) por bin de frequência. Para banda com máscara m (Fb bins):
      cross por bin  s_f(i,j) = X_i(f) · conj(X_j(f))    (complexo, por bin)
      Sxy = Σ_f s_f ;  Pb = Σ_f |X|²
      MSC        = |Sxy|² / (Pb_i·Pb_j)                        (magnitude, resolvida)
      coherency  = Sxy / sqrt(Pb_i·Pb_j)  → Re, Im (ImCoh)     (complexa completa)
      wPLI       = |Σ_f Im(s_f)| / Σ_f |Im(s_f)|               (Vinck 2011, robusto a amplitude)
      PLI        = |Σ_f sign(Im(s_f))| / Fb                    (Stam 2007, só sinal da defasagem)
    Im(s_f(i,j)) = Im(X_i)·Re(X_j) − Re(X_i)·Im(X_j) (acumulado por bin p/ não materializar (Fb,N,N)).
    """
    T, N = ts.shape
    z = (ts - ts.mean(0)) / (ts.std(0) + 1e-8)
    w = get_window("hann", T)[:, None]
    X = np.fft.rfft(detrend(z, axis=0) * w, axis=0)          # (F, N) complexo
    freqs = np.fft.rfftfreq(T, d=tr)
    P = np.abs(X) ** 2                                        # (F, N)
    iu = np.triu_indices(N, k=1)
    E = len(iu[0])
    zeros = lambda: np.zeros(E, np.float32)
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        Fb = int(m.sum())
        if Fb < 2:                                            # banda sem bins p/ este TR/T
            for pref in ("coh", "imcoh", "recoh", "pli", "wpli"):
                out[f"{pref}_{name}"] = zeros()
            continue
        Xb = X[m]                                             # (Fb, N)
        Ar, Ai = Xb.real, Xb.imag
        Sxy = np.einsum("fi,fj->ij", Xb, Xb.conj())          # (N,N) cross somado na banda
        Pb = P[m].sum(0)                                      # (N,)
        outer = np.outer(Pb, Pb)
        denom = np.sqrt(outer) + 1e-12
        out[f"coh_{name}"] = ((np.abs(Sxy) ** 2) / (outer + 1e-12))[iu].astype(np.float32)
        out[f"imcoh_{name}"] = (np.imag(Sxy) / denom)[iu].astype(np.float32)
        out[f"recoh_{name}"] = (np.real(Sxy) / denom)[iu].astype(np.float32)
        # PLI/wPLI: acumula por bin (Fb pequeno) sem materializar (Fb,N,N)
        sign_sum = np.zeros((N, N)); abs_sum = np.zeros((N, N)); im_sum = np.zeros((N, N))
        for f in range(Fb):
            ims = np.outer(Ai[f], Ar[f]) - np.outer(Ar[f], Ai[f])   # Im(s_f) (N,N)
            sign_sum += np.sign(ims); abs_sum += np.abs(ims); im_sum += ims
        out[f"pli_{name}"] = (np.abs(sign_sum) / Fb)[iu].astype(np.float32)
        out[f"wpli_{name}"] = (np.abs(im_sum) / (abs_sum + 1e-12))[iu].astype(np.float32)
    return out


def _fold_probs(Xtr, ytr, Xte, C=0.01):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", solver="liblinear")
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def _complementarity(Xfc, Xph, y, sites, splits, C=0.01):
    """Protocolo ReHo: fc / fase / concat / fusão(média de scores) vs fc → DeLong + Nadeau–Bengio + BH."""
    P = {k: [] for k in ("fc", "phase", "concat", "fusion")}
    perfold = {k: [] for k in P}
    Y, n_tests = [], []
    for test_site, train_sites in splits:
        assert_no_site_leakage(train_sites, test_site)
        tr = np.where(np.isin(sites, list(train_sites)))[0]
        te = np.where(sites == test_site)[0]
        p_fc = _fold_probs(Xfc[tr], y[tr], Xfc[te], C)
        p_ph = _fold_probs(Xph[tr], y[tr], Xph[te], C)
        scf = StandardScaler().fit(Xfc[tr]); scp = StandardScaler().fit(Xph[tr])
        Xc_tr = np.hstack([scf.transform(Xfc[tr]), scp.transform(Xph[tr])])
        Xc_te = np.hstack([scf.transform(Xfc[te]), scp.transform(Xph[te])])
        p_cat = LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                   solver="liblinear").fit(Xc_tr, y[tr]).predict_proba(Xc_te)[:, 1]
        p_fus = (p_fc + p_ph) / 2
        for k, p in (("fc", p_fc), ("phase", p_ph), ("concat", p_cat), ("fusion", p_fus)):
            P[k].extend(p.tolist())
            perfold[k].append(roc_auc_score(y[te], p) if len(set(y[te].tolist())) > 1 else np.nan)
        Y.extend(y[te].tolist()); n_tests.append(len(te))
    Y = np.array(Y); P = {k: np.array(v) for k, v in P.items()}
    N = len(Y); n_te = float(np.mean(n_tests)); n_tr = N - n_te
    res = {"auc_pooled": {k: float(roc_auc_score(Y, P[k])) for k in P},
           "auc_meanfold": {k: float(np.nanmean(perfold[k])) for k in P},
           "delong": {}, "nadeau_bengio": {}}
    for k in ("phase", "concat", "fusion"):
        a_fc, a_k, z, p = delong_roc_test(Y, P["fc"], P[k])
        res["delong"][k] = {"auc_fc": a_fc, "auc_other": a_k, "z": z, "p": p}
    for k in ("concat", "fusion"):
        diffs = np.array(perfold[k]) - np.array(perfold["fc"])
        mask = ~np.isnan(diffs)
        md, t, p = corrected_resampled_ttest(diffs[mask], n_train=n_tr, n_test=n_te)
        res["nadeau_bengio"][k] = {"mean_diff": md, "t": t, "p": p}
    fam = [("delong_concat", res["delong"]["concat"]["p"]), ("delong_fusion", res["delong"]["fusion"]["p"]),
           ("nb_concat", res["nadeau_bengio"]["concat"]["p"]), ("nb_fusion", res["nadeau_bengio"]["fusion"]["p"])]
    rej, q = benjamini_hochberg([p for _, p in fam])
    res["bh"] = {name: {"p": p, "q": float(qq), "reject": bool(r)}
                 for (name, p), r, qq in zip(fam, rej, q)}
    return res


def run(atlas="cc200", strategy="filt_global", n_subjects=0, n_jobs=-1, C=0.01):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    ts_list, y, sites = data["ts"], data["y"], data["sites"]
    if n_subjects:
        ts_list, y, sites = ts_list[:n_subjects], y[:n_subjects], sites[:n_subjects]
    y = np.asarray(y); sites = np.asarray(sites)
    trs = np.array([SITE_TR[s] for s in sites])
    print(f"[setup] {atlas}/{strategy}: {len(y)} suj · ASD={int((y==1).sum())} · "
          f"extraindo fase (n_jobs={n_jobs})...", flush=True)
    t0 = time.time()
    feats = Parallel(n_jobs=n_jobs)(delayed(_phase_edges)(ts, tr) for ts, tr in zip(ts_list, trs))
    pear = np.stack([_pearson_edges(ts) for ts in ts_list])
    fams = {"pearson": pear}
    for k in feats[0]:
        fams[k] = np.stack([f[k] for f in feats])
    # coerência complexa completa = [Re, Im] por aresta (broad)
    fams["complex_broad"] = np.hstack([fams["recoh_broad"], fams["imcoh_broad"]])
    print(f"[extração] {time.time()-t0:.0f}s · E(pearson)={pear.shape[1]}", flush=True)

    splits = loso_splits(sorted(set(sites.tolist())))
    # ── 1. Discriminação por família (dx) + invariância de site ──────────────
    order = (["pearson"]
             + [f"{p}_{b}" for b in BANDS for p in ("coh", "imcoh", "recoh", "pli", "wpli")]
             + ["complex_broad"])
    print(f"\n{'família':<16} {'pooled':>8} {'mean-fold':>10} {'acc':>7} {'site-acc':>9}   "
          f"(pearson-ref ~{PEARSON_REF[atlas]})")
    print("-" * 64)
    disc = {}
    for name in order:
        X = np.nan_to_num(fams[name])
        r = _logreg_loso(X, y, sites, splits, None, C=C)
        se = float(site_effect_score(X, sites))
        disc[name] = {**r, "site_acc": se}
        print(f"{name:<16} {r['pooled']:>8.3f} {r['mean_fold']:>10.3f} {r['acc']:>7.3f} {se:>9.3f}", flush=True)

    # ── 2. Complementaridade (protocolo ReHo) p/ as famílias mais fiéis aos papers ──
    phase_fams = [n for n in order if n.split("_")[0] in ("imcoh", "pli", "wpli") or n == "complex_broad"]
    best_phase = max(phase_fams, key=lambda n: disc[n]["pooled"])
    to_test = list(dict.fromkeys([best_phase, "wpli_broad", "complex_broad"]))   # dedup, ordem
    print(f"\n>>> COMPLEMENTARIDADE vs Pearson (DeLong + Nadeau–Bengio + BH-FDR)")
    print(f"    melhor família de fase por pooled = {best_phase}; testando: {to_test}\n")
    comp = {}
    Xfc = np.nan_to_num(fams["pearson"])
    for name in to_test:
        Xph = np.nan_to_num(fams[name])
        r = _complementarity(Xfc, Xph, y, sites, splits, C=C)
        comp[name] = r
        ap = r["auc_pooled"]
        print(f"  [{name}] pooled  fc={ap['fc']:.3f}  fase={ap['phase']:.3f}  "
              f"concat={ap['concat']:.3f}  fusão={ap['fusion']:.3f}")
        for k in ("concat", "fusion"):
            d = r["delong"][k]; nb = r["nadeau_bengio"][k]; bh = r["bh"]
            print(f"      {k:6s}: DeLong z={d['z']:+.2f} p={d['p']:.3f} | "
                  f"NB Δ={nb['mean_diff']:+.3f} t={nb['t']:+.2f} p={nb['p']:.3f} | "
                  f"BH q(delong)={bh['delong_'+k]['q']:.3f} q(nb)={bh['nb_'+k]['q']:.3f} "
                  f"{'SIGNIF' if (bh['delong_'+k]['reject'] or bh['nb_'+k]['reject']) else 'n.s.'}")
        print()

    # ── veredito automático (critério pré-registrado) ────────────────────────
    beats_dx = any(disc[n]["pooled"] > disc["pearson"]["pooled"] + 1e-9 for n in phase_fams)
    adds = any(comp[n]["bh"][f"nb_{k}"]["reject"] and comp[n]["auc_pooled"][k] > comp[n]["auc_pooled"]["fc"]
               for n in comp for k in ("concat", "fusion"))
    verdict = ("FASE AJUDA — investigar mais" if (beats_dx or adds)
               else "NEGATIVO RIGOROSO — fase não bate nem soma à Pearson (fecha direção quântico-fase)")
    print(f"VEREDITO ({atlas}): {verdict}")
    print(f"  (a) alguma fase > pearson no dx? {beats_dx}   (b) concat/fusão soma c/ NB+BH? {adds}")

    out = {"atlas": atlas, "strategy": strategy, "n": int(len(y)), "pearson_ref": PEARSON_REF[atlas],
           "discrimination": disc, "complementarity": comp, "best_phase": best_phase,
           "verdict": verdict, "beats_dx": bool(beats_dx), "adds_incremental": bool(adds)}
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = config.OUTPUTS / f"phase_connectivity_{atlas}_{strategy}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\n[json] {path.name}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--n-subjects", dest="n_subjects", type=int, default=0)
    ap.add_argument("--n-jobs", dest="n_jobs", type=int, default=-1)
    ap.add_argument("--C", type=float, default=0.01)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[total] {time.time() - t0:.0f}s", flush=True)
