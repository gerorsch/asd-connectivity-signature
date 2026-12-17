# What Graph Neural Networks Miss: A Reproducible Connectivity Signature of Autism from Multi-Site fMRI

Code, result artifacts and figures for my B.Sc. thesis in Computer Science (UFRPE, 2026), advised by Prof. André Câmara Alves do Nascimento.

![Brain-network contrast ASD vs. TD](sigma/outputs/fig_brain_connectome.png)

## Summary

Most autism (ASD) studies on the multi-site ABIDE rs-fMRI corpus chase diagnostic accuracy. Under **site-aware (leave-one-site-out) evaluation**, that accuracy saturates around **AUC ≈ 0.72–0.74**, and a regularized linear model matches graph neural networks. The neurobiological stories attached to those models are usually single-run, untested against chance and not reproducible.

This project holds accuracy at that saturated baseline and asks a different question: **what network-level connectivity structure can be claimed about ASD with inferential validity, confound control and full reproducibility?**

- **Cohort:** 884 participants (408 ASD, 476 typically developing), 20 sites, CC200 atlas.
- **Method:** a deterministic, site-aware Stouffer contrast per edge, aggregated over all 36 Yeo-network pairs and tested with 5,000 label permutations under Benjamini–Hochberg FDR. A site-restricted permutation null and a group-level head-motion control are added.
- **Finding:** **seven network pairs survive every control**, defining a distributed cortico-subcortical hypoconnectivity pattern: reduced within-somatomotor, within-subcortical/cerebellar, within-salience and within-default-mode connectivity, plus altered subcortical/salience–executive coupling. The pattern holds under a sample-size-weighted estimator and after dropping the smallest sites, and the two largest effects show near-zero correlation with head motion (r ≈ 0.01).
- **GNN audit:** learned GNN edge gates, run across 20 seeds with deterministic CPU execution, were unstable (split-half seed correlation 95% CI [−0.02, 0.92]), agreed only weakly with the linear contrast (r = 0.23), over-declared significance (24 of 36 pairs) and missed the most confound-robust effect. **GNN gate interpretation adds no trustworthy structure over a deterministic permutation test.**

## Engineering for reproducibility

- **Leave-one-site-out** evaluation harness, leakage-free ComBat harmonization fitted inside each training fold
- **Deterministic execution**: fixed seeds, deterministic algorithms, CPU runs for GNN interpretation, plus determinism checks that rerun and compare
- **No hand-typed numbers**: every number in the thesis comes from a machine-readable registry (`sigma/outputs/audit/thesis_numbers.json`). A checker flags hard-coded values, and tables and figures are regenerated from the pipeline artifacts (`make figures-tables`)
- **Provenance and environment manifests** for each result (`sigma/outputs/audit/`, `sigma/outputs/environment/`)
- 130 unit tests (`pytest`)

## Repository layout

```
tools/                 LOSO splitter, statistics (Nadeau–Bengio, DeLong, BH-FDR), harmonization,
                       atlas utilities, prediction store, seeding, ABIDE downloader
assets/atlas/          CC200 / CC400 centroids, distances and Yeo memberships
sigma/
  data/ features/      ROI time-series loading, QC and feature extraction
  models/              GNN models (BrainGNN-style, edge-gated, population graph, …)
  eval/                LOSO and statistics adapters, interpretability
  experiments/         every experiment (run_*.py), confirmation analyses, audits
  figures/             thesis figures and LaTeX tables, regenerated from artifacts
  outputs/             result JSON/CSV, figures, audit and provenance files
  tests/               unit tests
```

Key entry points:

| Script | Produces |
|---|---|
| `python -m sigma.experiments.run_dmn_linear_confirm --atlas cc200` | main result: network-pair contrast with permutation + FDR (`--motion-rm`, `--weighted`, `--min-site-n` for the robustness checks) |
| `python -m sigma.experiments.confirm_structure` | GNN edge-gate interpretation across seeds |
| `python -m sigma.experiments.compute_motion_correlations` | head-motion control |
| `python -m sigma.experiments.compute_gnn_linear_agreement` | GNN vs. linear agreement |
| `cd sigma && make figures-tables` | regenerates the thesis tables and figures |

## Data

The project uses the public **ABIDE I** preprocessed derivatives from the Preprocessed Connectomes Project (C-PAC pipeline, `filt_global`, CC200 ROI time series). Raw data is not redistributed here.

```bash
python tools/download_abide.py --out data/ABIDE_I --derivative rois_cc200
export ABIDE_DATA_ROOT=$PWD/data          # expects data/ABIDE_I/...
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest -q
```

## Citation

```bibtex
@thesis{queiroz2026gnnmiss,
  title  = {What Graph Neural Networks Miss: A Reproducible Connectivity Signature of Autism from Multi-Site fMRI},
  author = {Queiroz, George Justino de},
  school = {Universidade Federal Rural de Pernambuco},
  type   = {B.Sc. thesis},
  year   = {2026}
}
```

## License

Code released under the MIT License. ABIDE data are subject to the ABIDE data usage terms.
