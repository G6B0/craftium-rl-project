"""Gráfico PNG de CartPole: un panel por algoritmo (sin compararlos), retorno en evaluación.

Uso:
  python scripts/grafico_cartpole.py RESULTS_DIR SALIDA.png

Lee RESULTS_DIR/cartpole-ppo/metrics.jsonl y RESULTS_DIR/cartpole-ppg/metrics.jsonl
(filas kind="evaluation"). Colores: PPO #2E6DB4 y PPG #C8781A, validados para daltonismo
contra el fondo #F5F7F4 de la presentación.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BG, INK, MUTED, GRID = "#F5F7F4", "#13231B", "#5B6660", "#D9D8D0"
COLORS = {"ppo": "#2E6DB4", "ppg": "#C8781A"}
NAMES = {"ppo": "PPO propio", "ppg": "PPG (CleanRL adaptado)"}
font_manager.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=100, sharey=True)
    fig.patch.set_facecolor(BG)
    for ax, alg in zip(axes, ("ppo", "ppg")):
        rows = [json.loads(l) for l in (root / f"cartpole-{alg}" / "metrics.jsonl").read_text().splitlines()]
        ev = [r for r in rows if r["kind"] == "evaluation"]
        x = [r["step"] / 1000 for r in ev]
        y = [r["mean_return_base"] for r in ev]
        ax.set_facecolor(BG)
        ax.axhline(450, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.plot(x, y, color=COLORS[alg], lw=3, marker="o", ms=6, markeredgecolor=BG, markeredgewidth=1.5, zorder=3)
        ax.set_title(NAMES[alg], loc="left", fontsize=21, fontweight="bold", color=INK, pad=14)
        ax.set_xlim(0, 200); ax.set_ylim(0, 520)
        ax.set_xlabel("Pasos de entrenamiento (miles)")
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.text(198, 440, "criterio ≥ 450", ha="right", va="top", color=MUTED, fontsize=15)
        ax.annotate(f"{y[-1]:.0f}", (x[-1], y[-1]), xytext=(0, 10), textcoords="offset points",
                    ha="right", va="bottom", fontsize=18, fontweight="bold", color=INK)
    axes[0].set_ylabel("Retorno medio en evaluación (máx. 500)")
    fig.text(0.99, 0.005, "Evaluación cada 5k pasos (10 episodios) · 1 semilla por algoritmo",
             ha="right", va="bottom", fontsize=13, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=BG)
    print(out)


if __name__ == "__main__":
    main()
