"""C2.2 — Determinismo da trilha LINEAR (Stouffer → permutação → BH → regressão de FD).

Roda o pipeline linear COMPLETO duas vezes, em PROCESSOS separados (do zero), e compara o
SHA-256 dos artefatos de saída (tabela dos 36/7 pares com Z=T_uv, p-valores, q-BH). Sustenta a
linha "Deterministic (CPU): Yes" do scorecard.

Rodar:  python -m sigma.experiments.linear_determinism
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from sigma import config


def _canonical(out: dict) -> str:
    """Serialização canônica dos artefatos determinísticos: obs T_uv (Z) + p + q por par, ordenados
    por (net_a, net_b) para remover qualquer dependência de ordem de linha."""
    pairs = sorted(out["pairs"], key=lambda r: (r["net_a"], r["net_b"]))
    slim = [{k: r[k] for k in ("net_a", "net_b", "asd_minus_td_Z", "p", "q_bh",
                               "p_site", "q_bh_site")} for r in pairs]
    return json.dumps({"N": out["N"], "n_perm": out["n_perm"], "pairs": slim},
                      sort_keys=True, ensure_ascii=False)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _run_worker(out_path: str, n_perm: int) -> None:
    from sigma.experiments.run_dmn_linear_confirm import main
    out = main(atlas="cc200", strategy="filt_global", n_perm=n_perm, seed=0)
    Path(out_path).write_text(_canonical(out))
    print(f"[worker] sha={_sha(_canonical(out))[:16]}", flush=True)


def run(n_perm: int = 5000) -> dict:
    outdir = config.OUTPUTS / "determinism"
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = outdir / "_linear"
    tmp.mkdir(exist_ok=True)

    digests = []
    for i in (1, 2):
        p = tmp / f"linear_run{i}.json"
        cmd = [sys.executable, "-m", "sigma.experiments.linear_determinism", "--worker",
               "--out", str(p), "--n-perm", str(n_perm)]
        print(f"[run {i}] {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-2000:], flush=True)
            raise RuntimeError(f"linear worker run {i} falhou (rc={r.returncode})")
        digests.append(_sha(p.read_text()))

    identical = digests[0] == digests[1]
    out = {"pipeline": "linear_stouffer_perm", "n_perm": n_perm,
           "sha256_run1": digests[0], "sha256_run2": digests[1],
           "bitwise_identical": identical,
           "verdict": "Deterministic (CPU): Yes" if identical else "Deterministic (CPU): NO"}
    (outdir / "linear_reproducibility.json").write_text(json.dumps(out, indent=2))
    print(f"\n[C2.2] SHA run1={digests[0][:16]} · run2={digests[1][:16]} · "
          f"idêntico={identical}", flush=True)
    print(f"[saved] {outdir/'linear_reproducibility.json'}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--n-perm", dest="n_perm", type=int, default=5000)
    a = ap.parse_args()
    if a.worker:
        _run_worker(a.out, a.n_perm)
    else:
        run(n_perm=a.n_perm)
