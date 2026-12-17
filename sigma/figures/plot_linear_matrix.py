"""Figura principal (nova): contraste de rede ASD−TD linear (Stouffer Z), permutação+BH,
núcleo robusto a site+movimento marcado. Fonte: dmn_linear_confirm_cc200_filt_global{,_motionrm}.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

ORDER = ["Somatomotor", "Subcort/Cereb", "Control(CEN)", "VentralAttn(Sal)",
         "Default(DMN)", "Limbic", "Visual", "DorsalAttn"]
SHORT = {"Somatomotor": "Somato\nmotor", "Subcort/Cereb": "Subcort/\nCereb", "Control(CEN)": "CEN",
         "VentralAttn(Sal)": "Salience", "Default(DMN)": "DMN", "Limbic": "Limbic",
         "Visual": "Visual", "DorsalAttn": "Dorsal\nAttn"}
idx = {n: i for i, n in enumerate(ORDER)}
n = 8
from pathlib import Path
base = str(Path(__file__).resolve().parents[1] / "outputs") + "/"


def load(path):
    d = {}
    for r in json.load(open(path))["pairs"]:
        d[(r["net_a"], r["net_b"])] = r
    return d

raw = load(base + "dmn_linear_confirm_cc200_filt_global.json")
mot = load(base + "dmn_linear_confirm_cc200_filt_global_motionrm.json")

M = np.full((n, n), np.nan)
info = {}
for (a, b), r in raw.items():
    i, j = idx[a], idx[b]
    M[i, j] = M[j, i] = r["asd_minus_td_Z"]
    rm = mot.get((a, b), mot.get((b, a), {}))
    info[(i, j)] = info[(j, i)] = dict(q=r["q_bh"], sig=r["sig"],
                                       robust=bool(r["sig"] and rm.get("sig")))

vmax = np.nanmax(np.abs(M))
fig, ax = plt.subplots(figsize=(8.4, 7.6))
im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax))

def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*"

for i in range(n):
    for j in range(n):
        if np.isnan(M[i, j]):
            continue
        it = info.get((i, j), {})
        if it.get("robust"):        # significativo E robusto a site+movimento → borda preta sólida
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="black", lw=2.4))
            ax.text(j, i - .16, stars(it["q"]), ha="center", va="center", fontsize=13, fontweight="bold")
            ax.text(j, i + .24, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8)
        elif it.get("sig"):         # significativo mas NÃO sobrevive ao controle de movimento → tracejado
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="dimgray", lw=1.5, ls="--"))
            ax.text(j, i, "*", ha="center", va="center", fontsize=11, color="dimgray")

ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels([SHORT[x] for x in ORDER], fontsize=8.5)
ax.set_yticklabels([SHORT[x] for x in ORDER], fontsize=8.5)
ax.set_title("Network-level connectivity contrast in autism (ASD − TD)\n"
             "linear cross-site Stouffer Z · 5000 permutations · BH-FDR · CC200 · N=884",
             fontsize=10.5, pad=12)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("ASD − TD  (blue = hypoconnectivity · red = hyperconnectivity)", fontsize=9)
fig.text(0.012, 0.015,
         "Solid border + */**/***: BH q<0.05/0.01/0.001 AND robust to site- and motion-permutation controls "
         "(7 pairs).  Dashed *: significant but not motion-robust.",
         fontsize=7.2, ha="left")
plt.tight_layout(rect=[0, 0.03, 1, 1])
for p in (base + "fig_network_contrast_asd.png",
          "/tmp/claude-1000/-home-gerorsch-Documents-bcc-tcc/a956ae93-becb-4331-a7fc-8a661e351cf3/scratchpad/fig_network_contrast_asd.png"):
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("saved", p)
