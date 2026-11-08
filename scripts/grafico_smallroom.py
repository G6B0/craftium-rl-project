"""Gráfico PNG de SmallRoom: un panel por algoritmo (sin compararlos).

Arriba, % de episodios de entrenamiento que llegan al objetivo; abajo, pasos por episodio
(media móvil de 5 actualizaciones). En SmallRoom moverse al azar ya llega a veces, así que
la mejora se ve sobre todo en los pasos.

Uso:
  python scripts/grafico_smallroom.py RESULTS_DIR SALIDA.png

Lee RESULTS_DIR/smallroom-ppo/metrics.jsonl y RESULTS_DIR/smallroom-ppg/metrics.jsonl
(filas kind="train"); si falta uno, dibuja solo el otro.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

BG, INK, MUTED, GRID = "#F5F7F4", "#13231B", "#5B6660", "#D9D8D0"
COLORS = {"ppo": "#2E6DB4", "ppg": "#C8781A"}
NAMES = {"ppo": "PPO propio", "ppg": "PPG (CleanRL adaptado)"}
font_manager.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def smooth(y, k=5):
    y = np.asarray(y, dtype=float)
    return np.array([np.nanmean(y[max(0, i - k + 1):i + 1]) for i in range(len(y))])


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    algs = [a for a in ("ppo", "ppg") if (root / f"smallroom-{a}" / "metrics.jsonl").exists()]
    fig, axes = plt.subplots(2, len(algs), figsize=(16, 9), dpi=100, sharex="col", squeeze=False)
    fig.patch.set_facecolor(BG)
    for c, alg in enumerate(algs):
        rows = [json.loads(l) for l in (root / f"smallroom-{alg}" / "metrics.jsonl").read_text().splitlines()]
        tr = [r for r in rows if r["kind"] == "train" and r.get("train_success_rate") is not None]
        x = [r["step"] / 1000 for r in tr]
        succ = smooth([100 * r["train_success_rate"] for r in tr])
        length = smooth([r["mean_episode_length"] for r in tr])
        col = COLORS[alg]
        for r_, (ax, y, ylab) in enumerate(((axes[0, c], succ, "Episodios que llegan al objetivo (%)"),
                                            (axes[1, c], length, "Pasos por episodio"))):
            ax.set_facecolor(BG)
            ax.plot(x, y, color=col, lw=3)
            ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            if c == 0:
                ax.set_ylabel(ylab)
            ax.set_xlim(0, x[-1] if x else 1)
        axes[0, c].set_ylim(0, 105)
        axes[1, c].set_ylim(0, max(520, max(length) * 1.05) if len(length) else 520)
        axes[0, c].set_title(NAMES[alg], loc="left", fontsize=20, fontweight="bold", color=INK, pad=12)
        axes[1, c].set_xlabel("Pasos de entrenamiento (miles)")
        if len(succ):
            axes[0, c].annotate(f"{succ[-1]:.0f}%", (x[-1], succ[-1]), xytext=(-8, -26),
                                textcoords="offset points", ha="right", fontsize=18, fontweight="bold", color=INK)
            axes[1, c].annotate(f"{length[-1]:.0f} pasos", (x[-1], length[-1]), xytext=(-8, 14),
                                textcoords="offset points", ha="right", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.99, 0.005, "Entrenamiento con recompensa shaped · media móvil de 5 actualizaciones · tope del episodio: 500 pasos",
             ha="right", va="bottom", fontsize=13, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=BG)
    print(out)


if __name__ == "__main__":
    main()
