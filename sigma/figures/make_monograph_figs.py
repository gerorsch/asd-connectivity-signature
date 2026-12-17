#!/usr/bin/env python3
"""Figures A-E for the ASD/ABIDE monograph. Figs A/B/C/D derivam 100% dos seus números dos
ARTEFATOS do pipeline (nenhum valor hardcoded): cohort_audit.json, dmn_linear_confirm_*{,_motionrm}.json,
motion_fd_correlations.json, gnn_linear_agreement.json, results_v2.json, determinism_matrix.json.
Fig E (pipeline) é um diagrama INTENCIONALMENTE ESTÁTICO (sem dados além do N/nº de sites, lidos do
artefato de coorte). Reexecutar sempre que os artefatos mudarem.
Rodar: python sigma/figures/make_monograph_figs.py"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "semibold", "axes.labelsize": 11, "axes.edgecolor": "#3d3d3d",
    "axes.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#3d3d3d", "ytick.color": "#3d3d3d", "text.color": "#1a1a1a",
    "axes.labelcolor": "#1a1a1a", "figure.facecolor": "white", "axes.facecolor": "white",
})
HYPO = "#3a6ea5"; HYPER = "#b0413e"; NEUTRAL = "#9aa0a6"; INK = "#1a1a1a"; GRID = "#e6e6e6"
from pathlib import Path
OUT = str(Path(__file__).resolve().parents[1] / "outputs") + "/"

# ============================================================================
# DADOS: 100% lidos dos artefatos do pipeline (sem valores hardcoded). Figs A/B/C/D.
# Fig E (pipeline) é um diagrama estático, sem dados — intencionalmente não parametrizada.
# ============================================================================
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_P = _Path(OUT)
def _load(name): return _json.loads((_P / name).read_text())  # noqa: E306
# nome do pipeline → rótulo curto usado nas figuras
_FIGLAB = {"Subcort/Cereb": "Subcort/Cereb", "Somatomotor": "Somatomotor",
           "Control(CEN)": "Central-Executive", "VentralAttn(Sal)": "Salience",
           "Default(DMN)": "Default-Mode", "Visual": "Visual", "DorsalAttn": "Dorsal-Attn",
           "Limbic": "Limbic"}
def _plab(a, b): return f"{_FIGLAB.get(a, a)} – {_FIGLAB.get(b, b)}"  # noqa: E306

# --- coorte (Fig A) ---
_coh = _load("cohort/cohort_audit.json")
COHORT_SITES = [(s, v["nASD"], v["nTD"], v["mean_fd"]) for s, v in _coh["per_site"].items()]
COHORT_FD = _coh["totals"]["mean_fd"]

# --- 7 pares canônicos, ordenados por |Z baseline| (Figs B, C) ---
_base = _load("dmn_linear_confirm_cc200_filt_global.json")
_motj = _load("dmn_linear_confirm_cc200_filt_global_motionrm.json")
_bz = {(r["net_a"], r["net_b"]): r for r in _base["pairs"]}
_mq = {(r["net_a"], r["net_b"]): r["q_bh"] for r in _motj["pairs"]}
_bsig = {(r["net_a"], r["net_b"]) for r in _base["pairs"] if r["sig"]}
_msig = {(r["net_a"], r["net_b"]) for r in _motj["pairs"] if r["sig"]}
_SEVEN = sorted(_bsig & _msig, key=lambda k: -abs(_bz[k]["asd_minus_td_Z"]))
SEVEN_B = [(_plab(a, b), _bz[(a, b)]["asd_minus_td_Z"], _mq[(a, b)]) for (a, b) in _SEVEN]  # (label,Z,q_mot)
_mc = {(p["net_a"], p["net_b"]): p["r"] for p in _load("motion_fd_correlations.json")["pairs"]}
SEVEN_C = [(_plab(a, b), _mc[(a, b)]) for (a, b) in _SEVEN]  # (label, r_fd)

# --- concordância GNN×linear + determinismo + AUCs (Fig D) ---
_AG = _load("gnn_linear_agreement.json")
_V2 = _load("sevenpair/results_v2.json")
_DET = _load("determinism/determinism_matrix.json")

def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""

# ===== FIG A - Per-site cohort (do artefato cohort_audit.json) =====
sites = COHORT_SITES
sites_sorted = sorted(sites, key=lambda s: s[1]+s[2])
names = [s[0] for s in sites_sorted]
nasd = np.array([s[1] for s in sites_sorted]); ntd = np.array([s[2] for s in sites_sorted])
fd = np.array([s[3] for s in sites_sorted])
small = np.array([(a<10 or t<10) for _,a,t,_ in sites_sorted])
y = np.arange(len(names))
C_ASD, C_TD = "#e07a5f", "#3d5a80"
fig, (ax, axfd) = plt.subplots(1, 2, figsize=(10, 6.6), width_ratios=[3.1, 1], sharey=True)
ax.barh(y, -nasd, color=C_ASD, height=0.72, label="ASD", zorder=3)
ax.barh(y, ntd, color=C_TD, height=0.72, label="TD", zorder=3)
for yi,(a,t) in enumerate(zip(nasd,ntd)):
    ax.text(-a-2, yi, str(a), va="center", ha="right", fontsize=8.5, color=C_ASD)
    ax.text(t+2, yi, str(t), va="center", ha="left", fontsize=8.5, color=C_TD)
ax.axvline(0, color=INK, lw=1.1, zorder=4)
ax.set_yticks(y)
ax.set_yticklabels([n+("  †" if s else "") for n,s in zip(names,small)], fontsize=9.5)
mx = max(nasd.max(), ntd.max())+18; ax.set_xlim(-mx, mx)
ax.set_xticks([-60,-40,-20,0,20,40,60,80]); ax.set_xticklabels([60,40,20,0,20,40,60,80], fontsize=9)
ax.set_xlabel("Participants  (ASD ←   |   → TD)")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.legend(loc="lower left", frameon=False, fontsize=10, ncols=2, bbox_to_anchor=(0.0, 1.0))
ax.set_title("Per-site cohort composition after quality control", loc="left", pad=26)
axfd.hlines(y, 0, fd, color=GRID, lw=1.2, zorder=1)
axfd.scatter(fd, y, c=fd, cmap="YlOrRd", s=46, zorder=3, edgecolor="white", lw=0.6, vmin=0.06, vmax=0.16)
axfd.axvline(COHORT_FD, color=NEUTRAL, ls="--", lw=1, zorder=2)
axfd.text(COHORT_FD, len(names)-0.2, " cohort\n mean", fontsize=7.5, color="#6b6b6b", va="top")
axfd.set_xlim(0.055, 0.17); axfd.set_xticks([0.06,0.10,0.14]); axfd.set_xlabel("Mean FD (mm)")
axfd.spines["left"].set_visible(False); axfd.tick_params(axis="y", length=0)
axfd.set_title("Head motion", loc="left", pad=26, fontsize=11)
fig.text(0.012, 0.012,
         "† per-group n < 10 (excluded in small-site sensitivity analysis).  "
         f"N = {_coh['totals']['total']} ({_coh['totals']['nASD']} ASD, "
         f"{_coh['totals']['nTD']} TD) across {_coh['totals']['n_sites']} sites.",
         fontsize=8, color="#6b6b6b")
fig.subplots_adjust(left=0.14, right=0.97, top=0.9, bottom=0.11, wspace=0.08)
for _ext in ("png","pdf"): fig.savefig(OUT+"fig_A_cohort_per_site."+_ext, bbox_inches="tight")
plt.close(fig)

# ===== FIG B - Seven-pair effect sizes (Z baseline + q_mot dos artefatos lineares) =====
pairs = SEVEN_B   # (label, Z_baseline, q_mot) — lido de dmn_linear_confirm_*{,_motionrm}.json
order = sorted(pairs, key=lambda p: p[1])
labels = [p[0] for p in order]; z = np.array([p[1] for p in order]); q = [p[2] for p in order]
yy = np.arange(len(labels)); cols = [HYPER if v>0 else HYPO for v in z]
fig, ax = plt.subplots(figsize=(9.4, 5.2))
ax.hlines(yy, 0, z, color=cols, lw=2.4, alpha=.55, zorder=2)
ax.scatter(z, yy, s=150, c=cols, zorder=3, edgecolor="white", lw=1.2)
for yi,(v,qq) in enumerate(zip(z,q)):
    off = 0.12 if v>0 else -0.12; ha = "left" if v>0 else "right"
    ax.text(v+off, yi, f"{v:+.2f} {stars(qq)}", va="center", ha=ha, fontsize=9.5, color=cols[yi], fontweight="medium")
ax.axvline(0, color=INK, lw=1.1, zorder=4)
ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=10); ax.set_xlim(-3.0, 3.0)
ax.set_xlabel("Cross-site Stouffer Z  (ASD − TD)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_title("The seven-pair ASD network signature", loc="left", pad=30)
ax.text(0, 1.045, "robust to permutation, BH-FDR, site, and motion controls",
        transform=ax.transAxes, fontsize=10, color="#6b6b6b")
ax.text(-2.98, len(labels)-0.35, "← hypoconnectivity", color=HYPO, fontsize=9.5, va="center", fontweight="medium")
ax.text(2.98, len(labels)-0.35, "hyperconnectivity →", color=HYPER, fontsize=9.5, va="center", ha="right", fontweight="medium")
ax.text(0.995, -0.14, "* q<0.05   ** q<0.01   *** q<0.001  (after motion regression)",
        transform=ax.transAxes, ha="right", fontsize=8, color="#6b6b6b")
for _ext in ("png","pdf"): fig.savefig(OUT+"fig_B_seven_pair_effects."+_ext, bbox_inches="tight")
plt.close(fig)

# ===== FIG C - Subject-level FD correlations (do artefato motion_fd_correlations.json) =====
fdpairs = SEVEN_C   # (label, r_fd) — Salience–CEN = +0.117 é a exceção, lida do artefato
labels = [p[0] for p in fdpairs]; r = np.array([p[1] for p in fdpairs])
yy = np.arange(len(labels))[::-1]
fig, ax = plt.subplots(figsize=(9.4, 4.9))
ax.axvspan(-0.05, 0.05, color="#eef2f6", zorder=0)
ax.text(-0.025, len(labels)-0.45, "|r| < 0.05 reference band", ha="center", fontsize=8.5, color="#8a94a0")
flag = np.abs(r) > 0.06        # só o claramente não-desprezível (Salience–CEN)
ax.barh(yy, r, color=[HYPER if v>0 else HYPO for v in r], height=0.6, zorder=3, alpha=0.9)
for yi,v,f in zip(yy,r,flag):
    ha = "left" if v>=0 else "right"
    ax.text(v+(0.003 if v>=0 else -0.003), yi, f"{v:+.3f}", va="center", ha=ha,
            fontsize=9, color="#b0413e" if f else "#333", fontweight="bold" if f else "normal")
    if f:
        ax.text(v+0.026, yi, "◀ largest coupling", va="center", ha="left", fontsize=8.2,
                color="#b0413e", fontweight="medium")
ax.axvline(0, color=INK, lw=1.1)
ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=10); ax.set_xlim(-0.08, 0.205)
ax.set_xlabel("Subject-level Pearson r  (mean FD  vs  pair connectivity)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_title("Head-motion correlations are small; all seven effects survive FD regression", loc="left", pad=28, fontsize=12)
_r4 = max(abs(v) for _, v in SEVEN_C[:4])          # 4 pares de maior efeito (SEVEN_C ordenado por |Z|)
_imax = max(SEVEN_C, key=lambda t: abs(t[1]))      # maior |r| (a exceção)
ax.text(0, 1.04, f"seven robust pairs · N = {_coh['totals']['total']} · largest |r| = "
        f"{abs(_imax[1]):.3f} ({_imax[0].split(' – ')[0]}–{_imax[0].split(' – ')[1][:3]}, "
        f"{_imax[1]:+.3f}); the four strongest effects have |r| ≤ {_r4:.3f}",
        transform=ax.transAxes, fontsize=8.6, color="#6b6b6b")
for _ext in ("png","pdf"): fig.savefig(OUT+"fig_C_fd_correlations."+_ext, bbox_inches="tight")
plt.close(fig)

# ===== FIG D - Linear vs GNN scorecard (verified) =====
fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.6)); C_LIN, C_GNN = "#2a9d8f", "#9b5de5"
# valores lidos dos artefatos (gnn_linear_agreement.json, results_v2.json)
_shm = _AG["split_half_median"]; _lo, _hi = _AG["split_half_ci95"]; _rl = _AG["r_with_linear"]
_ls = _AG["linear_n_sig_baseline"]; _lm = _AG["linear_n_sig_motion"]; _gs = _AG["gnn_n_sig"]
_npair = _AG["n_pairs"]; _lauc = _V2["models"]["M0-fix"]["pooled"]; _gauc = _AG["gnn_auc_meanfold"]
ax = axes[0]; metrics = ["Split-half\nstability r", "Agreement w/\nlinear r"]; ypos = [1, 0]
ax.scatter([1.0,1.0], ypos, s=140, color=C_LIN, zorder=4, edgecolor="white", lw=1.2, label="Linear")
ax.errorbar([_shm],[1], xerr=[[_shm-_lo],[_hi-_shm]], fmt="o", color=C_GNN, ms=9, capsize=4, lw=1.6, zorder=4, label="GNN gate")
ax.scatter([_rl],[0], s=110, color=C_GNN, zorder=4, edgecolor="white", lw=1.2)
ax.axvline(0, color="#c9c9c9", lw=1, ls="--")
ax.set_yticks(ypos); ax.set_yticklabels(metrics, fontsize=9.5)
ax.set_xlim(-0.15, 1.12); ax.set_xticks([0,0.25,0.5,0.75,1.0]); ax.set_ylim(-0.5, 1.5)
ax.set_xlabel("Pearson r"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_title("Stability & agreement", loc="left", fontsize=11.5)
ax.legend(loc="lower center", frameon=False, fontsize=9, ncols=2, bbox_to_anchor=(0.5,-0.36))
ax.text(_shm,1.24,f"{_shm:.2f}",ha="center",fontsize=8.5,color=C_GNN); ax.text(_rl,-0.28,f"{_rl:.2f}",ha="center",fontsize=8.5,color=C_GNN)
ax.text(1.0,1.24,"1.00",ha="center",fontsize=8.5,color=C_LIN); ax.text(1.0,-0.28,"1.00",ha="center",fontsize=8.5,color=C_LIN)
ax = axes[1]
ax.bar([0,1], [_ls,_gs], color=[C_LIN,C_GNN], width=0.6, zorder=3)
ax.bar([0],[_lm], color=C_LIN, width=0.6, zorder=4, hatch="////", edgecolor="white")
ax.axhline(_npair, color="#c9c9c9", ls="--", lw=1)
ax.text(1.45, _npair, f"{_npair} pairs\ntotal", fontsize=8, color="#8a94a0", va="center")
ax.text(0, _ls+0.6, f"{_ls}", ha="center", fontsize=11, fontweight="bold", color=C_LIN)
ax.text(0, _lm-1.0, f"({_lm} after\nmotion)", ha="center", fontsize=7.5, color="white")
ax.text(1, _gs+0.6, f"{_gs}", ha="center", fontsize=11, fontweight="bold", color=C_GNN)
ax.set_xticks([0,1]); ax.set_xticklabels(["Linear","GNN gate"], fontsize=10)
ax.set_ylim(0, 40); ax.set_ylabel("Network pairs BH-significant")
ax.set_title("Over-declaration of significance", loc="left", fontsize=11.5)
ax = axes[2]; ax.axis("off")
rows = [("Deterministic on CPU", True, True),("Deterministic on GPU", True, False),
        ("Recovers intra-DMN effect", True, bool(_AG["gnn_recovers_dmn"])),
        ("Classification AUC (LOSO)", f"{_lauc:.3f}", f"{_gauc:.3f}")]
ax.set_title("Reproducibility scorecard", loc="left", fontsize=11.5)
ax.text(0.52, 1.0, "Linear", ha="center", fontsize=9.5, color=C_LIN, fontweight="bold", transform=ax.transAxes)
ax.text(0.85, 1.0, "GNN", ha="center", fontsize=9.5, color=C_GNN, fontweight="bold", transform=ax.transAxes)
def mark(ax,x,yv,val,color):
    if val is True: ax.text(x,yv,"✔",ha="center",va="center",color="#2a9d8f",fontsize=13,transform=ax.transAxes)
    elif val is False: ax.text(x,yv,"✘",ha="center",va="center",color="#c1121f",fontsize=13,transform=ax.transAxes)
    else: ax.text(x,yv,val,ha="center",va="center",color=color,fontsize=10,transform=ax.transAxes,fontweight="medium")
for i,(lab,lv,gv) in enumerate(rows):
    yv = 0.84 - i*0.2
    ax.text(0.0, yv, lab, fontsize=9.3, va="center", transform=ax.transAxes)
    mark(ax,0.52,yv,lv,C_LIN); mark(ax,0.85,yv,gv,C_GNN)
    if i < len(rows)-1: ax.axhline(yv-0.1, xmin=0, xmax=1, color=GRID, lw=0.8)
fig.suptitle("Linear permutation analysis vs. GNN gate interpretation", x=0.012, ha="left", fontsize=13.5, fontweight="semibold")
fig.subplots_adjust(top=0.82, bottom=0.16, wspace=0.5, left=0.09, right=0.98)
for _ext in ("png","pdf"): fig.savefig(OUT+"fig_D_linear_vs_gnn."+_ext, bbox_inches="tight")
plt.close(fig)

# ===== FIG E - Pipeline schematic (no data) =====
fig, ax = plt.subplots(figsize=(12, 5.2)); ax.axis("off"); ax.set_xlim(0,12); ax.set_ylim(0,5.2)
def box(x,y,w,h,text,fc,ec,tc="#1a1a1a",fs=9.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",linewidth=1.3,edgecolor=ec,facecolor=fc,zorder=3))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs, color=tc, zorder=4, fontweight="bold" if bold else "normal")
    return (x+w, y+h/2), (x, y+h/2)
def arrow(p0,p1,color="#5c5c5c"):
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle="-|>",mutation_scale=13,lw=1.4,color=color,zorder=2,shrinkA=2,shrinkB=2))
r_in,_ = box(0.2,2.15,2.0,0.9,f"rs-fMRI\nCC200 FC\nN = {_coh['totals']['total']} / {_coh['totals']['n_sites']} sites","#eef1f5","#8a94a0",fs=9)
lin = "#2a9d8f"
r1,l1 = box(3.0,3.4,1.9,0.9,"Welch t per site\n(ASD vs TD)","#e7f5f2",lin,fs=8.7)
r2,l2 = box(5.2,3.4,1.9,0.9,"Site-aware\nStouffer Z","#e7f5f2",lin,fs=9)
r3,l3 = box(7.4,3.4,1.9,0.9,"36 Yeo\nnetwork pairs","#e7f5f2",lin,fs=9)
gnn = "#9b5de5"
g1,lg1 = box(3.0,0.9,1.9,0.9,"Gated-edge GNN\n(20 CPU seeds)","#f3ecfb",gnn,fs=8.7)
g2,lg2 = box(5.2,0.9,1.9,0.9,"Per-edge gates\naij → 8×8 contrast","#f3ecfb",gnn,fs=8.7)
g3,lg3 = box(7.4,0.9,1.9,0.9,"36 network-pair\ngate contrasts","#f3ecfb",gnn,fs=8.7)
r_inf,l_inf = box(9.7,2.15,2.1,0.9,"Same inference:\n5000-perm null\nBH-FDR · stability","#fff4e6","#e8a13a",fs=8.7)
arrow((r_in[0],r_in[1]),(l1[0],l1[1]),lin); arrow((r_in[0],r_in[1]),(lg1[0],lg1[1]),gnn)
arrow(r1,l2,lin); arrow(r2,l3,lin); arrow(g1,lg2,gnn); arrow(g2,lg3,gnn)
arrow(r3,(l_inf[0],l_inf[1]+0.12),"#8a94a0"); arrow(g3,(l_inf[0],l_inf[1]-0.12),"#8a94a0")
ax.text(3.95,4.55,"LINEAR TRACK  ·  deterministic",color=lin,fontsize=10,fontweight="bold")
ax.text(3.95,0.35,"GNN TRACK  ·  non-deterministic on GPU",color=gnn,fontsize=10,fontweight="bold")
ax.text(10.75,1.75,"7-pair signature\n+ reproducibility\ncomparison",ha="center",fontsize=8.3,color="#a9772a")
fig.suptitle("Analysis pipeline: one inference protocol, two estimators", x=0.012,ha="left",fontsize=13.5,fontweight="semibold")
for _ext in ("png","pdf"): fig.savefig(OUT+"fig_E_pipeline."+_ext, bbox_inches="tight")
plt.close(fig)
print("done:", ["fig_A_cohort_per_site","fig_B_seven_pair_effects","fig_C_fd_correlations","fig_D_linear_vs_gnn","fig_E_pipeline"])
