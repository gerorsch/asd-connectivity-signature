"""Mapa anatômico de contexto: as 200 ROIs CC200 no glass-brain, coloridas pela rede Yeo-8.
Mostra ONDE ficam os sistemas envolvidos no achado (destaca os com efeito robusto)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from nilearn import plotting

import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.atlas_coords import build_yeo_for_atlas

SHORT = {0: "Subcort/Cereb", 1: "Visual", 2: "Somatomotor", 3: "DorsalAttn",
         4: "Salience", 5: "Limbic", 6: "CEN", 7: "DMN"}
EFFECT = {0, 2, 4, 7}   # redes com efeito robusto (within): Subcort, Somato, Salience, DMN
base = str(REPO) + "/"
cent = np.load(base + "assets/atlas/cc200_centroids.npy")
yeo = build_yeo_for_atlas("cc200", 7).astype(int)
pal = plt.get_cmap("tab10")
colors = [pal(u) for u in range(8)]

node_color = [colors[yeo[i]] for i in range(len(yeo))]   # cor explícita → bate com a legenda
node_size = [42 if yeo[i] in EFFECT else 14 for i in range(len(yeo))]   # destaca redes com efeito

fig = plt.figure(figsize=(11, 4.6))
plotting.plot_connectome(
    np.zeros((len(yeo), len(yeo))), cent, node_color=node_color, node_size=node_size,
    display_mode="lyrz", colorbar=False, figure=fig,
    node_kwargs={"edgecolors": "k", "linewidths": 0.3, "alpha": 0.9},
    title="CC200 ROIs coloured by Yeo system (larger = system with robust ASD effect)")
handles = [Line2D([0], [0], marker="o", ls="", mfc=colors[u], mec="k", ms=9 if u in EFFECT else 6,
                  label=SHORT[u] + (" *" if u in EFFECT else "")) for u in range(8)]
fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=7.5, frameon=False,
           bbox_to_anchor=(0.5, -0.02))
for p in (base + "sigma/outputs/fig_brain_systems.png",
          "/tmp/claude-1000/-home-gerorsch-Documents-bcc-tcc/a956ae93-becb-4331-a7fc-8a661e351cf3/scratchpad/fig_brain_systems.png"):
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("saved", p)
