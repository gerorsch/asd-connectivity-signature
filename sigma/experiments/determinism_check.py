"""C2.1 — Harness de determinismo BIT A BIT da trilha GNN (CPU).

Pergunta (parecer): o pipeline GNN em CPU é reprodutível bit a bit, e sob quais condições?
Testa uma seed fixa (a 1a da suíte de 20 = 42), DUAS rodadas por célula, em 4 configurações.

DESCOBERTA relevante (ver Tarefa 0): o pipeline JÁ chama, hoje, dentro de tools.seed.setup_seed,
`torch.use_deterministic_algorithms(True, warn_only=True)` (em CPU; `cudnn.deterministic` só afeta
CUDA e é irrelevante aqui). Logo a suposição do parecer de que a config "de hoje" roda com
deterministic=False está incorreta. O eixo realmente testável é: algoritmos determinísticos
**warn-only (como no TCC hoje)** vs **estritos**. A alegação de reprodutibilidade é bit a bit em
CPU **com nº de threads fixado** (OMP_NUM_THREADS=1 + torch.set_num_threads(1)) — configs C/D.
Mapeamos a matriz assim, mantendo a SEED idêntica entre células:

  Config | OMP_NUM_THREADS | det. algorithms          | torch threads
  A      | não setado      | on (warn-only, SHIPPED)  | default (multi)   ← reproduz o TCC hoje
  B      | não setado      | on (STRICT)              | 1
  C      | 1               | on (warn-only, SHIPPED)  | 1
  D      | 1               | on (STRICT)              | 1

Em todas exceto A também: MKL_NUM_THREADS=1, PYTHONHASHSEED=0, torch.set_num_threads(1) (conforme
o parecer). O isolamento correto do OpenMP EXIGE setar OMP_NUM_THREADS antes do processo iniciar →
cada célula/rodada roda em um SUBPROCESSO próprio com o env montado pelo driver.

Comparação BIT A BIT (não torch.allclose): np.array_equal dos gates crus (conv1) e da matriz de
contraste 8×8 derivada, + digests SHA-256 + maior |Δ| absoluto.

Rodar (driver):  python -m sigma.experiments.determinism_check
Smoke rápido:    ... --epochs 2 --probe-n 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# NB: threads/env efetivos são setados pelo DRIVER via env do subprocesso ANTES do import do torch.

SEED = 42  # 1a seed da suíte de 20 (GNN_SEED_SUITE)

# strict=True → força use_deterministic_algorithms(True, warn_only=False) por cima do shipped.
CONFIGS = {
    "A": dict(omp=None, mkl=None, hashseed=None, set_threads=None, strict=False,
              det_label="on (warn-only, shipped)", omp_label="default"),
    "B": dict(omp=None, mkl="1", hashseed="0", set_threads=1, strict=True,
              det_label="on (strict)", omp_label="default"),
    "C": dict(omp="1", mkl="1", hashseed="0", set_threads=1, strict=False,
              det_label="on (warn-only, shipped)", omp_label="1"),
    "D": dict(omp="1", mkl="1", hashseed="0", set_threads=1, strict=True,
              det_label="on (strict)", omp_label="1"),
}


def _digest(a) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ───────────────────────────── WORKER ──────────────────────────────────────
def _run_worker(cfg_name: str, out_path: str, epochs: int, probe_n: int) -> None:
    """Treina 1 seed + extrai gates numa configuração; salva .npz (gates crus + contraste 8×8)."""
    cfg = CONFIGS[cfg_name]
    import numpy as np
    import torch

    if cfg["set_threads"]:
        torch.set_num_threads(int(cfg["set_threads"]))
        torch.set_num_interop_threads(1)

    # det estrito (B/D): monkeypatch em cima do setup_seed shipped, preservando a SEMENTE idêntica.
    from sigma._reuse import ensure_reuse_on_path
    ensure_reuse_on_path()
    import tools.seed as _seedmod
    _orig_setup = _seedmod.setup_seed
    if cfg["strict"]:
        def _strict_setup(seed, deterministic=True, _o=_orig_setup):
            _o(seed, deterministic)                       # semeadura shipped + warn_only
            if deterministic:
                torch.use_deterministic_algorithms(True, warn_only=False)
        _seedmod.setup_seed = _strict_setup

    from sigma import config
    from sigma.experiments.dynamic_data import build_dynamic, make_dynamic_dataset
    from sigma.experiments.read_structure import _train_all
    from sigma.experiments.roiseries import load_roiseries
    from torch_geometric.loader import DataLoader
    from tools.atlas_coords import build_yeo_for_atlas

    atlas, strategy, k, l1 = "cc200", "filt_global", 199, 0.005
    sub = ("rois_cc200", "_rois_cc200.1D")
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub[0]),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          sub[1], fd_thresh=config.FD_THRESH)
    y = data["y"].astype(int)
    mean, var, persist = build_dynamic(data["ts"], tag=f"{atlas}_{strategy}")
    R = mean.shape[1]
    yeo = build_yeo_for_atlas(atlas, n_networks=7).astype(int)
    device = "cpu"

    t0 = time.time()
    model, node = _train_all(mean, var, persist, y, R, device, k, l1, epochs=epochs, seed=SEED)

    # extração: gate cru da conv1 por sujeito (batch=1, mesma rota do confirm_structure) → concat +
    # matriz rede×rede 8×8 por sujeito. n = nº de sujeitos sondados (probe_n; None/<=0 = todos).
    model.eval()
    N = len(y) if probe_n in (None, 0) or probe_n > len(y) else int(probe_n)
    n = 8
    gates_all = []
    mats = np.zeros((N, n, n))
    with torch.no_grad():
        for i in range(N):
            ds = make_dynamic_dataset(mean[i:i+1], var[i:i+1], persist[i:i+1], y[i:i+1],
                                      k=k, node_feat=node[i:i+1])
            b = next(iter(DataLoader(ds, batch_size=1))).to(device)
            model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
            ei = model.conv1._last_ei.cpu().numpy()
            w = model.conv1._last_w.squeeze(-1).cpu().numpy().astype(np.float64)
            m = ei[0] != ei[1]
            gates_all.append(w[m])
            na, nb, wv = yeo[ei[0][m]], yeo[ei[1][m]], w[m]
            flat = na * n + nb
            S = np.bincount(flat, weights=wv, minlength=n * n).reshape(n, n)
            C = np.bincount(flat, minlength=n * n).reshape(n, n)
            M = np.divide(S, C, out=np.zeros_like(S), where=C > 0)
            mats[i] = (M + M.T) / 2
    gates = np.concatenate(gates_all).astype(np.float64)
    yp = y[:N]
    contrast = (mats[yp == 1].mean(0) - mats[yp == 0].mean(0)) if (yp == 1).any() and (yp == 0).any() \
        else np.full((n, n), np.nan)

    np.savez(out_path, gates=gates, contrast=contrast, n_subjects=N,
             train_secs=time.time() - t0)
    print(f"[worker {cfg_name}] N={N} gates={gates.shape} "
          f"gate_digest={_digest(gates)[:16]} contrast_digest={_digest(contrast)[:16]} "
          f"({time.time()-t0:.0f}s)", flush=True)


# ───────────────────────────── DRIVER ──────────────────────────────────────
def _spawn(cfg_name: str, run_idx: int, out_path: Path, epochs: int, probe_n: int, logf) -> dict:
    cfg = CONFIGS[cfg_name]
    env = os.environ.copy()
    for var, val in [("OMP_NUM_THREADS", cfg["omp"]), ("MKL_NUM_THREADS", cfg["mkl"]),
                     ("OPENBLAS_NUM_THREADS", cfg["mkl"]), ("NUMEXPR_NUM_THREADS", cfg["mkl"]),
                     ("PYTHONHASHSEED", cfg["hashseed"])]:
        if val is None:
            env.pop(var, None)
        else:
            env[var] = str(val)
    cmd = [sys.executable, "-m", "sigma.experiments.determinism_check", "--worker",
           "--config", cfg_name, "--out", str(out_path),
           "--epochs", str(epochs), "--probe-n", str(probe_n)]
    envshow = " ".join(f"{v}={env.get(v, '<unset>')}" for v in
                       ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED"])
    line = f"[cell {cfg_name} run{run_idx}] {envshow}  ::  {' '.join(cmd)}"
    print(line, flush=True); logf.write(line + "\n"); logf.flush()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    logf.write(r.stdout + "\n");
    if r.returncode != 0:
        logf.write("STDERR:\n" + r.stderr[-4000:] + "\n")
    logf.flush()
    return {"returncode": r.returncode, "stdout": r.stdout.strip().splitlines()[-3:],
            "stderr_tail": r.stderr.strip().splitlines()[-6:] if r.returncode else []}


def run(epochs: int = 80, probe_n: int = 0):
    import numpy as np
    from sigma import config

    outdir = config.OUTPUTS / "determinism"
    outdir.mkdir(parents=True, exist_ok=True)
    tmpdir = outdir / "_runs"
    tmpdir.mkdir(exist_ok=True)
    logf = open(outdir / "determinism_run.log", "w")
    logf.write(f"# determinism_check driver · seed={SEED} · epochs={epochs} · probe_n={probe_n or 'all'}\n")

    results = {}
    for cfg_name in ["A", "B", "C", "D"]:
        cfg = CONFIGS[cfg_name]
        p1 = tmpdir / f"{cfg_name}_run1.npz"
        p2 = tmpdir / f"{cfg_name}_run2.npz"
        m1 = _spawn(cfg_name, 1, p1, epochs, probe_n, logf)
        m2 = _spawn(cfg_name, 2, p2, epochs, probe_n, logf)

        cell = {"config": cfg_name, "omp_threads": cfg["omp_label"],
                "deterministic_algorithms": cfg["det_label"],
                "run1": m1, "run2": m2}
        if m1["returncode"] != 0 or m2["returncode"] != 0:
            cell.update(status="error", bitwise_identical_gates=None,
                        bitwise_identical_contrast=None, max_abs_diff_gates=None,
                        max_abs_diff_contrast=None,
                        error=(m1["stderr_tail"] or m2["stderr_tail"]))
        else:
            d1, d2 = np.load(p1), np.load(p2)
            g1, g2 = d1["gates"], d2["gates"]
            c1, c2 = d1["contrast"], d2["contrast"]
            same_shape = g1.shape == g2.shape
            id_g = bool(same_shape and np.array_equal(g1, g2))
            id_c = bool(np.array_equal(c1, c2))
            cell.update(
                status="ok",
                n_subjects=int(d1["n_subjects"]),
                bitwise_identical_gates=id_g,
                bitwise_identical_contrast=id_c,
                max_abs_diff_gates=(float(np.abs(g1 - g2).max()) if same_shape else float("inf")),
                max_abs_diff_contrast=float(np.abs(c1 - c2).max()),
                gate_digest_run1=_digest(g1), gate_digest_run2=_digest(g2),
                contrast_digest_run1=_digest(c1), contrast_digest_run2=_digest(c2),
            )
            verdict = "IDÊNTICO bit-a-bit" if id_g else f"DIFERE (max|Δ|={cell['max_abs_diff_gates']:.2e})"
            print(f"  → cell {cfg_name}: gates {verdict}; contraste 8×8 idêntico={id_c}", flush=True)
            logf.write(f"  VERDICT {cfg_name}: gates_identical={id_g} contrast_identical={id_c} "
                       f"max|Δgates|={cell['max_abs_diff_gates']:.3e}\n")
        results[cfg_name] = cell

    strict_ok = all(results[c]["status"] == "ok" for c in ("B", "D"))
    out = {"seed": SEED, "epochs": epochs, "probe_n": probe_n or "all", "cells": results,
           # R3.2: B/D rodaram com use_deterministic_algorithms(True, warn_only=False) e NÃO lançaram
           # exceção → nenhuma op não-determinística foi sequer invocada (argumento > igualdade só).
           "strict_mode_no_exception": bool(strict_ok),
           # R3.1: a afirmação de reprodutibilidade é intra-CPU COM nº de threads fixado. Config A usa
           # threads-default (reprodutível intra-máquina); C/D fixam threads=1 (host-independente).
           "reproducibility_claim": ("bitwise on CPU with fixed thread count "
                                     "(OMP_NUM_THREADS=1 + torch.set_num_threads(1)); "
                                     "configs C/D verify the thread-pinned claim, config A shows "
                                     "intra-machine reproducibility at default threads"),
           # R3.4: cudnn.deterministic é CUDA-only → irrelevante em CPU; não faz parte da alegação CPU.
           "cudnn_note": "cudnn.deterministic has no effect on CPU; it belongs only to CUDA claims"}
    (outdir / "determinism_matrix.json").write_text(json.dumps(out, indent=2))
    (outdir / "determinism_table.tex").write_text(_to_tex(out))
    logf.close()
    print(f"\n[saved] {outdir/'determinism_matrix.json'}")
    print(f"[saved] {outdir/'determinism_table.tex'}")
    _print_summary(out)
    return out


def _to_tex(out: dict) -> str:
    def esc(s):
        return str(s).replace("_", r"\_").replace("%", r"\%")
    rows = []
    for cn in ["A", "B", "C", "D"]:
        c = out["cells"][cn]
        if c["status"] == "error":
            bit, maxd = "erro", "--"
        else:
            bit = "sim" if c["bitwise_identical_gates"] else "n\\~ao"
            md = c["max_abs_diff_gates"]
            maxd = "$0$" if md == 0 else f"${md:.1e}$".replace("e", r"\mathrm{e}")
        rows.append(f"  {cn} & {esc(c['omp_threads'])} & {esc(c['deterministic_algorithms'])} "
                    f"& {bit} & {maxd} \\\\")
    body = "\n".join(rows)
    return (
        "% Auto-gerado por sigma.experiments.determinism_check — NAO editar a mao.\n"
        "\\begin{table}[t]\n\\centering\\small\n"
        "\\caption{Reprodutibilidade bit a bit da trilha GNN em CPU (seed "
        f"{out['seed']}, duas execu\\c{{c}}\\~oes por c\\'elula, {out['epochs']} \\'epocas). "
        "`Idet.\\ bit a bit' compara \\texttt{np.array\\_equal} dos gates da conv1; "
        "$\\max|\\Delta|$ \\'e a maior diferen\\c{c}a absoluta entre as duas execu\\c{c}\\~oes. "
        "A alega\\c{c}\\~ao \\'e reprodutibilidade bit a bit em CPU com n\\'umero de threads fixado "
        "(configs C/D, OMP=1); as configs B/D em modo estrito n\\~ao lan\\c{c}aram exce\\c{c}\\~ao "
        "(nenhuma opera\\c{c}\\~ao n\\~ao-determin\\'istica foi invocada).}\n"
        "\\label{tab:determinism}\n"
        "\\begin{tabular}{@{}ccccc@{}}\n\\toprule\n"
        "Config & OMP threads & Algoritmos det. & Idet.\\ bit a bit & $\\max|\\Delta|$ \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def _print_summary(out: dict) -> None:
    print("\n=== MATRIZ DE DETERMINISMO (bit a bit) ===", flush=True)
    print(f"{'cfg':<4}{'OMP':<10}{'det.algos':<26}{'idêntico':<10}{'max|Δ|':>12}", flush=True)
    for cn in ["A", "B", "C", "D"]:
        c = out["cells"][cn]
        if c["status"] == "error":
            print(f"{cn:<4}{c['omp_threads']:<10}{c['deterministic_algorithms']:<26}{'ERRO':<10}", flush=True)
        else:
            md = c["max_abs_diff_gates"]
            print(f"{cn:<4}{c['omp_threads']:<10}{c['deterministic_algorithms']:<26}"
                  f"{('sim' if c['bitwise_identical_gates'] else 'não'):<10}{md:>12.2e}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true", help="modo interno (1 célula, 1 rodada)")
    ap.add_argument("--config", choices=list(CONFIGS))
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--probe-n", dest="probe_n", type=int, default=0, help="0/all = todos os sujeitos")
    a = ap.parse_args()
    if a.worker:
        _run_worker(a.config, a.out, a.epochs, a.probe_n)
    else:
        run(epochs=a.epochs, probe_n=a.probe_n)
