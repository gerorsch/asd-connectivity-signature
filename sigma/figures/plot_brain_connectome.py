"""Cérebro reconstruído (glass-brain connectome) do achado de rede ASD−TD.
Nós = redes Yeo-8 no centroide MNI; COR/TAMANHO do nó = efeito WITHIN-network (diagonal);
ARESTAS = efeitos BETWEEN-network significativos. azul=hipo, vermelho=hiper."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from nilearn import plotting

import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.atlas_coords import build_yeo_for_atlas

YEO = {0: "Subcort/Cereb", 1: "Visual", 2: "Somatomotor", 3: "DorsalAttn",
       4: "VentralAttn(Sal)", 5: "Limbic", 6: "Control(CEN)", 7: "Default(DMN)"}
SHORT = {0: "Subcort/Cereb", 1: "Visual", 2: "Somatomotor", 3: "DorsalAttn",
         4: "Salience", 5: "Limbic", 6: "CEN", 7: "DMN"}
base = str(REPO) + "/"
cent = np.load(base + "assets/atlas/cc200_centroids.npy")          # (200,3) MNI
yeo = build_yeo_for_atlas("cc200", 7).astype(int)                          # (200,)
netc = np.array([cent[yeo == u].mean(0) for u in range(8)])                # (8,3) centroide de rede

raw = json.load(open(base + "sigma/outputs/dmn_linear_confirm_cc200_filt_global.json"))
mot = json.load(open(base + "sigma/outputs/dmn_linear_confirm_cc200_filt_global_motionrm.json"))
name2i = {v: k for k, v in YEO.items()}
Z = np.zeros((8, 8)); sig = np.zeros((8, 8), bool); robust = np.zeros((8, 8), bool)
motsig = {(min(name2i[r["net_a"]], name2i[r["net_b"]]), max(name2i[r["net_a"]], name2i[r["net_b"]])): r["sig"]
          for r in mot["pairs"]}
for r in raw["pairs"]:
    a, b = name2i[r["net_a"]], name2i[r["net_b"]]
    Z[a, b] = Z[b, a] = r["asd_minus_td_Z"]
    if r["sig"]:
        sig[a, b] = sig[b, a] = True
        if motsig.get((min(a, b), max(a, b)), False):
            robust[a, b] = robust[b, a] = True

vmax = np.abs(Z[sig]).max()
norm = TwoSlopeNorm(0, -vmax, vmax); cmap = plt.get_cmap("RdBu_r")

# nós: cor = Z within (diagonal); tamanho ∝ |Z within| (mínimo p/ visibilidade)
withinZ = np.array([Z[u, u] if robust[u, u] else 0.0 for u in range(8)])
node_color = [cmap(norm(z)) if z != 0 else (0.85, 0.85, 0.85, 1) for z in withinZ]
node_size = np.array([420 * abs(z) / vmax + 40 if z != 0 else 45 for z in withinZ])

# arestas: só between-network robustas
adj = np.where(robust & ~np.eye(8, dtype=bool), Z, 0.0)

fig = plt.figure(figsize=(11, 5.2))
disp = plotting.plot_connectome(
    adj, netc, node_color=node_color, node_size=node_size,
    edge_cmap="RdBu_r", edge_vmin=-vmax, edge_vmax=vmax, edge_threshold=None,
    display_mode="lyrz", node_kwargs={"edgecolors": "k", "linewidths": 0.6},
    edge_kwargs={"linewidth": 4}, colorbar=False, figure=fig,
    title="ASD − TD network connectivity (blue=hypo, red=hyper)")
# rótulos das redes envolvidas (nó colorido ou endpoint de aresta)
involved = [u for u in range(8) if withinZ[u] != 0 or robust[u].any()]
for ax_name, proj in [("x", (1, 2)), ("y", (0, 2)), ("z", (0, 1))]:
    pass  # rótulos ficam poluídos em glass-brain multi-view; legenda textual abaixo

sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
cb = fig.colorbar(sm, ax=fig.axes, fraction=0.015, pad=0.01)
cb.set_label("ASD − TD (Stouffer Z)", fontsize=9)
fig.text(0.01, 0.02,
         "Nós = redes (tamanho/cor = efeito within-network robusto); arestas = efeitos between-network robustos. "
         "Redes com efeito: Somatomotor, Subcort/Cereb, Salience, DMN (within); Subcort–Somato/–CEN, Salience–CEN (between).",
         fontsize=7, ha="left")
for p in (base + "sigma/outputs/fig_brain_connectome.png",
          "/tmp/claude-1000/-home-gerorsch-Documents-bcc-tcc/a956ae93-becb-4331-a7fc-8a661e351cf3/scratchpad/fig_brain_connectome.png"):
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("saved", p)

print("\nRedes envolvidas e efeitos:")
for u in range(8):
    if withinZ[u] != 0:
        print(f"  {YEO[u]:14s} within Z={Z[u,u]:+.2f}")
for a in range(8):
    for b in range(a + 1, 8):
        if robust[a, b]:
            print(f"  {YEO[a]} — {YEO[b]}  Z={Z[a,b]:+.2f}")
