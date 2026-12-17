"""C2.3 — Manifesto de ambiente para reprodutibilidade do TCC.

Emite:
  - outputs/environment/manifest.json      (todos os campos, legível por máquina)
  - outputs/environment/environment_table.tex  (tabela LaTeX pronta p/ o Apêndice)
  - outputs/environment/requirements.lock   (pip freeze do venv em uso)

Critério (C2.3): um terceiro reconstrói o ambiente lendo só a tabela; NENHUM campo "unknown".

Rodar:  python -m sigma.experiments.collect_environment
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path

from sigma import config

# Suíte de 20 seeds da trilha GNN (a mesma serializada em confirm_structure_*.json).
GNN_SEED_SUITE = [42, 1337, 2025, 7, 99, 13, 17, 23, 31, 43,
                  51, 61, 71, 83, 101, 111, 123, 137, 149, 151]


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def _read(path: str) -> str:
    try:
        return Path(path).read_text()
    except Exception:
        return ""


def _cpu_model() -> str:
    for line in _read("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    # macOS / fallback
    return platform.processor() or platform.machine()


def _cpu_counts() -> tuple[int, int]:
    """(physical_cores, logical_cpus)."""
    logical = os.cpu_count() or 0
    physical = 0
    lscpu = _run(["lscpu"])
    sockets = cores_per_socket = 0
    for line in lscpu.splitlines():
        if line.startswith("Core(s) per socket:"):
            cores_per_socket = int(re.findall(r"\d+", line)[0])
        elif line.startswith("Socket(s):"):
            sockets = int(re.findall(r"\d+", line)[0])
    if sockets and cores_per_socket:
        physical = sockets * cores_per_socket
    if not physical:  # fallback: contar core ids únicos no /proc/cpuinfo
        ids = set()
        phys = None
        for line in _read("/proc/cpuinfo").splitlines():
            if line.startswith("physical id"):
                phys = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                ids.add((phys, line.split(":", 1)[1].strip()))
        physical = len(ids) or logical
    return physical, logical


def _ram_gib() -> float:
    for line in _read("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            kib = int(re.findall(r"\d+", line)[0])
            return round(kib / (1024 ** 2), 1)
    return 0.0


def _pkg_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except Exception:
        try:  # alguns pacotes só expõem __version__
            mod = __import__(name)
            return getattr(mod, "__version__", "not-installed")
        except Exception:
            return "not-installed"


def _git_info(repo: Path) -> dict:
    if not (repo / ".git").exists():
        return {"repo": str(repo), "tracked": False, "commit": None, "dirty": None}
    head = _run(["git", "-C", str(repo), "rev-parse", "HEAD"])
    status = _run(["git", "-C", str(repo), "status", "--porcelain"])
    return {"repo": str(repo), "tracked": True, "commit": head or None,
            "dirty": bool(status.strip())}


def build_manifest() -> dict:
    import numpy as np
    import scipy
    import torch

    phys, logical = _cpu_counts()

    torch_build = {
        "version": torch.__version__,
        "mkl_available": bool(torch.backends.mkl.is_available()),
        "openmp_available": bool(torch.backends.openmp.is_available()),
        "get_num_threads": int(torch.get_num_threads()),
        "get_num_interop_threads": int(torch.get_num_interop_threads()),
        "cuda_available": bool(torch.cuda.is_available()),
        "config_show": torch.__config__.show(),
        "parallel_info": torch.__config__.parallel_info(),
    }

    env_vars = {k: os.environ.get(k, "<unset>") for k in
                ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG"]}

    packages = {name: _pkg_version(name) for name in
                ["torch", "torch_geometric", "torch_scatter", "torch_sparse",
                 "numpy", "scipy", "scikit-learn", "pandas", "nilearn",
                 "matplotlib", "statsmodels", "hydra-core", "omegaconf"]}

    manifest = {
        "generated_by": "sigma.experiments.collect_environment",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "kernel": _run(["uname", "-srmo"]) or platform.platform(),
            "libc": " ".join(platform.libc_ver()),
        },
        "hardware": {
            "cpu_model": _cpu_model(),
            "cpu_physical_cores": phys,
            "cpu_logical_cpus": logical,
            "ram_gib": _ram_gib(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "venv": str(Path(sys.executable).parent.parent),
        },
        "packages": packages,
        "torch_build": torch_build,
        "env_vars": env_vars,
        "git": {
            "asd_loso": _git_info(config.ASD_LOSO_ROOT),
            "sigma": _git_info(config.PROJECT_ROOT),
        },
        "gnn_seed_suite": GNN_SEED_SUITE,
        "sigma_seed": config.SEED,
        "reproducibility": {
            "claim": "bitwise reproducible on CPU with a FIXED thread count",
            "required_env": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            "required_torch": "torch.set_num_threads(1)",
            "verified_by": "sigma.experiments.determinism_check (configs C/D) + linear_determinism",
            "cudnn_note": "cudnn.deterministic affects CUDA only; not part of the CPU claim",
            "gpu_note": "GPU/CUDA is NOT bitwise reproducible (atomic scatter); CPU only",
        },
        "abide_derivative": {
            "source": "Preprocessed Connectomes Project (PCP) ABIDE I",
            "pipeline": "C-PAC",
            "strategy": "filt_global",
            "atlas": "CC200 (Craddock 200)",
            "n_edges": 19900,
            "qc_fd_thresh_mm": config.FD_THRESH,
            "qc_min_frames": 16,
            "n_subjects_post_qc": 884,
        },
        "numpy_scipy_selfcheck": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    return manifest


def _tex_rows(m: dict) -> str:
    def esc(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    rows = [
        ("Operating system", f"{m['platform']['system']} {m['platform']['release']}"),
        ("Kernel", m["platform"]["kernel"]),
        ("CPU", m["hardware"]["cpu_model"]),
        ("CPU cores (physical / logical)",
         f"{m['hardware']['cpu_physical_cores']} / {m['hardware']['cpu_logical_cpus']}"),
        ("RAM", f"{m['hardware']['ram_gib']} GiB"),
        ("Python", f"{m['python']['version']} ({m['python']['implementation']})"),
        ("PyTorch", m["packages"]["torch"]),
        ("PyTorch Geometric", m["packages"]["torch_geometric"]),
        ("torch-scatter", m["packages"]["torch_scatter"]),
        ("torch-sparse", m["packages"]["torch_sparse"]),
        ("NumPy", m["packages"]["numpy"]),
        ("SciPy", m["packages"]["scipy"]),
        ("scikit-learn", m["packages"]["scikit-learn"]),
        ("pandas", m["packages"]["pandas"]),
        ("nilearn", m["packages"]["nilearn"]),
        ("statsmodels", m["packages"]["statsmodels"]),
        ("matplotlib", m["packages"]["matplotlib"]),
        ("PyTorch MKL available", m["torch_build"]["mkl_available"]),
        ("PyTorch OpenMP available", m["torch_build"]["openmp_available"]),
        ("torch.get_num_threads() at collect", m["torch_build"]["get_num_threads"]),
        ("CUDA available", m["torch_build"]["cuda_available"]),
        ("OMP_NUM_THREADS", m["env_vars"]["OMP_NUM_THREADS"]),
        ("MKL_NUM_THREADS", m["env_vars"]["MKL_NUM_THREADS"]),
        ("PYTHONHASHSEED", m["env_vars"]["PYTHONHASHSEED"]),
        ("CUBLAS_WORKSPACE_CONFIG", m["env_vars"]["CUBLAS_WORKSPACE_CONFIG"]),
        ("asd-loso git commit",
         (m["git"]["asd_loso"]["commit"] or "n/a")[:12]
         + (" (dirty)" if m["git"]["asd_loso"]["dirty"] else " (clean)"
            if m["git"]["asd_loso"]["tracked"] else "")),
        ("ABIDE derivative", "PCP C-PAC, filt_global, CC200"),
        ("QC thresholds", f"mean FD < {m['abide_derivative']['qc_fd_thresh_mm']} mm; "
                          f"$\\geq$ {m['abide_derivative']['qc_min_frames']} frames"),
        ("Subjects post-QC", m["abide_derivative"]["n_subjects_post_qc"]),
        ("GNN seed suite (20)", ", ".join(str(s) for s in m["gnn_seed_suite"])),
    ]
    body = "\n".join(f"  {esc(k)} & {esc(v)} \\\\" for k, v in rows)
    return body


def to_tex(m: dict) -> str:
    body = _tex_rows(m)
    return (
        "% Auto-gerado por sigma.experiments.collect_environment — NAO editar a mao.\n"
        "\\begin{table}[t]\n\\centering\n\\small\n"
        "\\caption{Ambiente de execu\\c{c}\\~ao (hardware, software e vari\\'aveis de "
        "ambiente) usado para todos os resultados. Reprodut\\'ivel a partir de "
        "\\texttt{requirements.lock}.}\n"
        "\\label{tab:environment}\n"
        "\\begin{tabular}{@{}ll@{}}\n\\toprule\n"
        "Item & Valor \\\\\n\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def main():
    outdir = config.OUTPUTS / "environment"
    outdir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest()
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (outdir / "environment_table.tex").write_text(to_tex(manifest))

    # requirements.lock = congelamento do interpretador atual. O venv e' uv-gerido e NAO tem pip,
    # entao montamos o freeze via importlib.metadata (name==version, ordenado, estavel).
    dists = sorted({(d.metadata["Name"], d.version) for d in importlib_metadata.distributions()
                    if d.metadata["Name"]}, key=lambda t: t[0].lower())
    freeze = "\n".join(f"{name}=={ver}" for name, ver in dists)
    (outdir / "requirements.lock").write_text(freeze + "\n")

    # Checagem de completude: nenhum "unknown"/placeholder nos campos que vao para a TABELA
    # (exclui os dumps verbosos torch_build.config_show/parallel_info, que contem flags de
    # compilador como '-Wno-unknown-pragmas' — falso positivo).
    table_facing = {k: v for k, v in manifest.items() if k != "torch_build"}
    table_facing["torch_build"] = {k: v for k, v in manifest["torch_build"].items()
                                   if k not in ("config_show", "parallel_info")}
    flat = json.dumps(table_facing).lower()
    for bad in ("unknown", "not-installed", "placeholder"):
        assert bad not in flat, f"campo '{bad}' em campo de tabela do manifesto — corrigir"
    assert manifest["packages"]["torch"] != "not-installed"
    assert manifest["hardware"]["cpu_physical_cores"] > 0
    assert manifest["hardware"]["ram_gib"] > 0

    print(f"[saved] {outdir/'manifest.json'}")
    print(f"[saved] {outdir/'environment_table.tex'}")
    print(f"[saved] {outdir/'requirements.lock'} ({len(freeze.splitlines())} pacotes)")
    print(f"[cpu]  {manifest['hardware']['cpu_model']} "
          f"({manifest['hardware']['cpu_physical_cores']}c/"
          f"{manifest['hardware']['cpu_logical_cpus']}t) · "
          f"{manifest['hardware']['ram_gib']} GiB")
    print(f"[torch] {manifest['packages']['torch']} · "
          f"PyG {manifest['packages']['torch_geometric']} · "
          f"mkl={manifest['torch_build']['mkl_available']} · "
          f"threads={manifest['torch_build']['get_num_threads']}")
    return manifest


if __name__ == "__main__":
    main()
