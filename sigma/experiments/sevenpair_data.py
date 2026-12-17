"""C1.1 — Features por PAR DE REDES (Yeo 8×8 → 36 pares) para a classificação dos 7 pares.

Para cada sujeito s e par {u,v}:  x_s[uv] = média das arestas FC (Pearson r) cujos ROIs extremos
caem nos sistemas u e v. Diagonal (u==v): só triângulo superior estrito das arestas intra-sistema
(as arestas já vêm de triu k=1 → sem autocorrelação de ROI). NÃO aplica Fisher-z: a trilha linear
(run_dmn_linear_confirm) opera em r cru; ser consistente com ela é o que o sanity-check exige.

Reusa (sem duplicar): loso_splits, build_yeo_for_atlas, _features (mesmas arestas do M0/linear),
YEO7 e _net_contrast (checagem cruzada), _stouffer_Z (sanity + M3).

Classe utilitária/dados (a 2a classe, de modelos, fica em sevenpair_models.py).

Rodar:  python -m sigma.experiments.sevenpair_data --atlas cc200
"""
from __future__ import annotations

import json

import numpy as np

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.experiments.feature_pipeline import YEO7
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_dmn_linear_confirm import _net_contrast, _stouffer_Z
from sigma.experiments.run_tangent_loso import _ROIS, _features

ensure_reuse_on_path()
from tools.atlas_coords import build_yeo_for_atlas  # noqa: E402

N_NET = 8
# 36 pares únicos (triângulo superior incl. diagonal), ordem canônica fixa.
PAIRS = [(a, b) for a in range(N_NET) for b in range(a, N_NET)]
PAIR_NAMES = [f"{YEO7[a]}|{YEO7[b]}" for a, b in PAIRS]


class SevenPairFeatureTools:
    """Carrega FC (mesmas arestas do baseline), mapeia para 36 features por par de redes Yeo, e
    resolve o conjunto canônico dos 7 pares robustos a partir dos JSONs da trilha linear."""

    def __init__(self, atlas: str = "cc200", strategy: str = "filt_global"):
        self.atlas, self.strategy = atlas, strategy
        self.tag = f"{atlas}_{strategy}"
        self._loaded = False

    # ---- carga -------------------------------------------------------------
    def load(self):
        sub, suffix = _ROIS[self.atlas]
        d = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / self.strategy / sub),
                           str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                           suffix, fd_thresh=config.FD_THRESH)
        self.y = d["y"].astype(int)
        self.sites = d["sites"]
        self.fd = d["fd"]
        self.fids = list(d["fids"])
        self.X_edges = _features(d["ts"], "correlation", self.tag)   # (N,19900) r cru, cacheado
        R = d["ts"][0].shape[1]
        iu = np.triu_indices(R, k=1)                                 # MESMA ordem de _features
        yeo = build_yeo_for_atlas(self.atlas, n_networks=7).astype(int)
        self.ia, self.ib = yeo[iu[0]], yeo[iu[1]]
        # máscara de arestas por par {a,b} (não-direcionada)
        self._masks = []
        for a, b in PAIRS:
            if a == b:
                m = (self.ia == a) & (self.ib == a)
            else:
                m = ((self.ia == a) & (self.ib == b)) | ((self.ia == b) & (self.ib == a))
            self._masks.append(m)
        self._loaded = True
        return self

    # ---- features ----------------------------------------------------------
    def features_36(self) -> np.ndarray:
        """(N, 36): média das arestas r por par de redes, na ordem PAIRS."""
        if not self._loaded:
            self.load()
        X = np.zeros((len(self.y), len(PAIRS)), dtype=np.float32)
        for p, m in enumerate(self._masks):
            X[:, p] = self.X_edges[:, m].mean(axis=1)
        # checagem cruzada de reuso: coincide com _net_contrast (linear track) no sujeito 0?
        M0 = _net_contrast(self.X_edges[0].astype(float), self.ia, self.ib)
        ref = np.array([M0[a, b] for a, b in PAIRS])
        assert np.allclose(X[0], ref, atol=1e-5), "features_36 divergem de _net_contrast — bug de mapeamento"
        return X

    # ---- conjunto canônico dos 7 pares ------------------------------------
    def canonical7(self) -> dict:
        """Índices (na ordem PAIRS) dos 7 pares robustos = sig na baseline ∩ sig sob motion-rm,
        lidos dos JSONs da trilha linear já existentes. Retorna dict com indices, nomes, Z."""
        base = json.loads((config.OUTPUTS /
                           f"dmn_linear_confirm_{self.atlas}_{self.strategy}.json").read_text())
        mrm = json.loads((config.OUTPUTS /
                          f"dmn_linear_confirm_{self.atlas}_{self.strategy}_motionrm.json").read_text())

        def sigset(js):
            return {(r["net_a"], r["net_b"]): r["asd_minus_td_Z"] for r in js["pairs"] if r["sig"]}

        sb, sm = sigset(base), sigset(mrm)
        robust = [k for k in sb if k in sm]           # intersecção baseline ∩ motion-rm
        name_to_idx = {(YEO7[a], YEO7[b]): i for i, (a, b) in enumerate(PAIRS)}
        idx, names, zbase = [], [], []
        for na, nb in robust:
            key = (na, nb) if (na, nb) in name_to_idx else (nb, na)
            idx.append(name_to_idx[key]); names.append(f"{key[0]}|{key[1]}"); zbase.append(sb[(na, nb)])
        order = np.argsort(idx)
        return {"indices": [int(idx[i]) for i in order], "names": [names[i] for i in order],
                "z_baseline": [float(zbase[i]) for i in order], "n": len(idx)}

    # ---- sanity check (obrigatório) ---------------------------------------
    def sanity_check(self, X36: np.ndarray) -> dict:
        """O contraste de grupo site-aware sobre as 36 features reproduz o SINAL da Tabela 2?
        Compara o sinal do Stouffer-Z (por feature) com o T_uv da trilha linear nos 7 pares
        robustos, e exige Somatomotor×Somatomotor negativo e entre os maiores efeitos."""
        allsites = sorted(set(self.sites))
        z_feat = _stouffer_Z(X36, self.y, self.sites, allsites)      # (36,) Stouffer sobre features
        base = json.loads((config.OUTPUTS /
                           f"dmn_linear_confirm_{self.atlas}_{self.strategy}.json").read_text())
        tuv = {(r["net_a"], r["net_b"]): r["asd_minus_td_Z"] for r in base["pairs"]}
        can = self.canonical7()
        rank = np.argsort(-np.abs(z_feat))                           # ranking por |efeito|
        rank_of = {p: int(np.where(rank == p)[0][0]) for p in range(len(PAIRS))}

        somato = PAIR_NAMES.index("Somatomotor|Somatomotor")
        checks, sign_ok = [], 0
        for i, nm in zip(can["indices"], can["names"]):
            a, b = nm.split("|")
            t = tuv.get((a, b), tuv.get((b, a)))
            agree = (np.sign(z_feat[i]) == np.sign(t)) or abs(t) < 1e-6
            sign_ok += int(agree)
            checks.append(dict(pair=nm, z_feature=round(float(z_feat[i]), 3),
                               T_uv_linear=round(float(t), 3), sign_agree=bool(agree),
                               rank_abs=rank_of[i]))
        result = dict(
            somato_somato_z=round(float(z_feat[somato]), 3),
            somato_somato_negative=bool(z_feat[somato] < 0),
            somato_somato_rank=rank_of[somato],  # 0 = maior |efeito|
            sign_agreement_7=f"{sign_ok}/{can['n']}",
            per_pair=checks,
        )
        result["passed"] = bool(result["somato_somato_negative"]
                                and result["somato_somato_rank"] <= 3
                                and sign_ok >= can["n"] - 1)
        return result

    # ---- persistência ------------------------------------------------------
    def save(self, X36: np.ndarray, path=None) -> str:
        path = str(path or (config.OUTPUTS / "sevenpair" / "features_36.npz"))
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        can = self.canonical7()
        np.savez(path, X=X36.astype(np.float32), subject_ids=np.array(self.fids),
                 site=self.sites, label=self.y, mean_fd=self.fd,
                 pair_names=np.array(PAIR_NAMES), canonical7_idx=np.array(can["indices"]),
                 canonical7_names=np.array(can["names"]))
        return path


def main(atlas="cc200", strategy="filt_global"):
    t = SevenPairFeatureTools(atlas, strategy).load()
    X = t.features_36()
    can = t.canonical7()
    print(f"[C1.1] X={X.shape} · N={len(t.y)} ASD={int(t.y.sum())} sites={len(set(t.sites))}", flush=True)
    print(f"[C1.1] 7 pares canônicos ({can['n']}): {can['names']}", flush=True)
    san = t.sanity_check(X)
    print("\n=== SANITY CHECK (contraste de grupo vs Tabela 2) ===", flush=True)
    print(f"Somatomotor×Somatomotor: Z={san['somato_somato_z']} · negativo={san['somato_somato_negative']}"
          f" · rank|efeito|={san['somato_somato_rank']} (0=maior)", flush=True)
    print(f"Concordância de sinal nos 7 pares: {san['sign_agreement_7']}", flush=True)
    for c in san["per_pair"]:
        print(f"  {c['pair']:<40} z_feat={c['z_feature']:+.3f}  T_uv={c['T_uv_linear']:+.3f}  "
              f"sinal={'ok' if c['sign_agree'] else 'DIVERGE'}  rank={c['rank_abs']}", flush=True)
    print(f"\nSANITY PASSED = {san['passed']}", flush=True)
    if not san["passed"]:
        raise SystemExit("SANITY FALHOU — parar e investigar mapeamento (C1.1).")
    outp = t.save(X)
    (config.OUTPUTS / "sevenpair" / "sanity_check.json").write_text(json.dumps(san, indent=2))
    print(f"[saved] {outp}", flush=True)
    print(f"[saved] {config.OUTPUTS / 'sevenpair' / 'sanity_check.json'}", flush=True)
    return t, X, san


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    main(**vars(ap.parse_args()))
