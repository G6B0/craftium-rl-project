"""Figuras y tabla del informe final: Room, RoomDistractor y RoomObstaculos, PPO vs PPG.

Lee results/final/room/room-* y results/final/custom/room*-*, quita filas repetidas de
metrics.jsonl (quedan al pausar y retomar) y guarda en results/final/graficos/:
  curvas_aprendizaje.png  éxito en entrenamiento (media de 3 semillas ± DE), 3 entornos × 2 recompensas
  exito_final.png         éxito en la evaluación final (100 episodios greedy) con cada semilla como punto
  tabla_final.md / .csv   media ± DE muestral (n=3) de éxito y pasos hasta la meta
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/gabriel/projects/craftium-rl-project")
OUT = REPO / "results/final/graficos"
BG, INK, MUTED, GRID = "#F5F7F4", "#13231B", "#5B6660", "#D9D8D0"
COLORS = {"ppo": "#2E6DB4", "ppg": "#C8781A"}
NAMES = {"ppo": "PPO propio", "ppg": "PPG (CleanRL adaptado)"}
ENVS = [("room", "Room"), ("roomdistractor", "RoomDistractor"), ("roomobstaculos", "RoomObstaculos")]
REWARDS = [("sparse", "Recompensa escasa"), ("shaped", "Reward shaping")]
SMOOTH = 10
plt.rcParams.update({"font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def smooth(y, k=SMOOTH):
    y = np.asarray(y, dtype=float)
    return np.array([np.nanmean(y[max(0, i - k + 1):i + 1]) for i in range(len(y))])


def load(folder):
    rows = {}
    for line in (folder / "metrics.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r["kind"], r["step"])] = r  # la última fila de cada paso gana (retomas)
    train = sorted((r for (k, _), r in rows.items() if k == "train" and r.get("train_success_rate") is not None),
                   key=lambda r: r["step"])
    final = json.loads((folder / "evaluation.json").read_text())
    # se descartan las primeras SMOOTH-1 actualizaciones: su media móvil tiene muy pocos episodios
    return {"x": np.array([r["step"] / 1000 for r in train])[SMOOTH - 1:],
            "y": smooth([100 * r["train_success_rate"] for r in train])[SMOOTH - 1:],
            "success": 100 * final["success_rate"], "steps": final["mean_steps_success"]}


def style(ax):
    ax.set_facecolor(BG)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


runs = defaultdict(list)  # (entorno, alg, recompensa) -> corridas
for folder in sorted(list((REPO / "results/final/room").glob("room-*-seed*"))
                     + list((REPO / "results/final/custom").glob("room*-*-seed*"))):
    env, alg, reward, _ = folder.name.split("-")
    if (folder / "evaluation.json").exists():
        runs[(env, alg, reward)].append(load(folder))
baseline = {}
for env, label in ENVS:
    eps = json.loads((REPO / f"results/final/custom/linea-base/random-{label}.json").read_text())["episodes"]
    baseline[env] = 100 * np.mean([e["success"] for e in eps])

OUT.mkdir(parents=True, exist_ok=True)

# 1) Curvas de aprendizaje
fig, axes = plt.subplots(len(ENVS), len(REWARDS), figsize=(13, 13), sharex=True, sharey=True)
fig.patch.set_facecolor(BG)
for i, (env, env_label) in enumerate(ENVS):
    for j, (reward, reward_label) in enumerate(REWARDS):
        ax = axes[i, j]
        style(ax)
        for alg in ("ppo", "ppg"):
            sel = runs[(env, alg, reward)]
            grid = np.linspace(max(r["x"][0] for r in sel), min(r["x"][-1] for r in sel), 200)
            ys = np.array([np.interp(grid, r["x"], r["y"]) for r in sel])
            m, sd = ys.mean(0), ys.std(0, ddof=1)
            ax.fill_between(grid, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100),
                            color=COLORS[alg], alpha=0.16, lw=0)
            ax.plot(grid, m, color=COLORS[alg], lw=2, label=NAMES[alg])
        ax.axhline(baseline[env], color=MUTED, lw=1.2, ls=(0, (4, 3)))
        ax.text(995, baseline[env] - 1.5, f"al azar {baseline[env]:.0f} %", color=MUTED, fontsize=10.5,
                ha="right", va="top", bbox=dict(facecolor=BG, edgecolor="none", pad=1.5))
        ax.set_ylim(0, 102)
        ax.set_xlim(0, 1000)
        ax.set_title(f"{env_label} · {reward_label}", loc="left", fontsize=14, fontweight="bold", pad=8)
        if j == 0:
            ax.set_ylabel("Episodios que llegan a la meta (%)")
        if i == len(ENVS) - 1:
            ax.set_xlabel("Pasos de entrenamiento (miles)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.99, 0.995))
fig.suptitle("Aprendizaje durante el entrenamiento", x=0.01, ha="left", fontsize=17, fontweight="bold")
fig.text(0.99, 0.004, f"Línea: media de 3 semillas · banda: ± desviación estándar · "
                      f"media móvil de {SMOOTH} actualizaciones (4096 pasos c/u) · política estocástica",
         ha="right", va="bottom", fontsize=9.5, color=MUTED)
fig.tight_layout(rect=(0, 0.015, 1, 0.965))
fig.savefig(OUT / "curvas_aprendizaje.png", dpi=150, facecolor=BG)
plt.close(fig)

# 2) Éxito final: barras = media, puntos = semillas
fig, axes = plt.subplots(1, len(REWARDS), figsize=(13, 5.6), sharey=True)
fig.patch.set_facecolor(BG)
width = 0.36
for j, (reward, reward_label) in enumerate(REWARDS):
    ax = axes[j]
    style(ax)
    for i, (env, env_label) in enumerate(ENVS):
        for k, alg in enumerate(("ppo", "ppg")):
            vals = [r["success"] for r in runs[(env, alg, reward)]]
            x = i + (k - 0.5) * (width + 0.03)
            ax.bar(x, np.mean(vals), width, color=COLORS[alg], alpha=0.85,
                   label=NAMES[alg] if i == 0 else None)
            ax.scatter([x] * len(vals), vals, s=38, color="white", edgecolor=INK, lw=1.1, zorder=3,
                       label="semilla" if (i == 0 and k == 0) else None)
            if np.mean(vals) >= 15:  # valor dentro de la barra, en la altura más lejana a los puntos
                cands = np.linspace(2, np.mean(vals) - 8, 40)
                y = max(cands, key=lambda c: min(abs(c + 3 - v) for v in vals))
                ax.text(x, y, f"{np.mean(vals):.0f}", ha="center", va="bottom", fontsize=12,
                        color="white", fontweight="bold")
            else:
                ax.text(x, max(max(vals), baseline[env]) + 3, f"{np.mean(vals):.0f}", ha="center", va="bottom",
                        fontsize=12, color=INK, fontweight="bold")
        ax.plot([i - 0.42, i + 0.42], [baseline[env]] * 2, color=MUTED, lw=1.4, ls=(0, (4, 3)),
                label="al azar" if i == 0 else None)
    ax.set_xticks(range(len(ENVS)), [e[1] for e in ENVS])
    ax.tick_params(axis="x", colors=INK, length=0)
    ax.set_ylim(0, 108)
    ax.set_title(reward_label, loc="left", fontsize=14, fontweight="bold", pad=8)
    if j == 0:
        ax.set_ylabel("Éxito en evaluación final (%)")
handles, labels = axes[0].get_legend_handles_labels()
order = [labels.index(n) for n in (NAMES["ppo"], NAMES["ppg"], "semilla", "al azar")]
handles, labels = [handles[i] for i in order], [labels[i] for i in order]
fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.99, 0.99))
fig.suptitle("Éxito final tras 1M de pasos", x=0.01, ha="left", fontsize=17, fontweight="bold")
fig.text(0.99, 0.006, "Barra: media de 3 semillas · punto: cada semilla · 100 episodios con política greedy por corrida",
         ha="right", va="bottom", fontsize=9.5, color=MUTED)
fig.tight_layout(rect=(0, 0.025, 1, 0.93))
fig.savefig(OUT / "exito_final.png", dpi=150, facecolor=BG)
plt.close(fig)

# 3) Tabla
md = ["| Entorno | Algoritmo | Recompensa | Éxito (%) media ± DE | Semillas 100/200/300 | Pasos hasta la meta |",
      "|---|---|---|---|---|---|"]
rows_csv = []
for env, env_label in ENVS:
    for alg in ("ppo", "ppg"):
        for reward, _ in REWARDS:
            sel = runs[(env, alg, reward)]
            s = [r["success"] for r in sel]
            st = [r["steps"] for r in sel if r["steps"] is not None]
            st_txt = f"{np.mean(st):.0f} ± {np.std(st, ddof=1):.0f}" if len(st) > 1 else "—"
            if np.mean(s) < 10:
                st_txt += " (pocos éxitos)"
            md.append(f"| {env_label} | {alg.upper()} | {reward} | {np.mean(s):.1f} ± {np.std(s, ddof=1):.1f} | "
                      f"{'/'.join(f'{v:.0f}' for v in s)} | {st_txt} |")
            rows_csv.append([env_label, alg.upper(), reward, round(np.mean(s), 1), round(np.std(s, ddof=1), 1),
                             *[round(v) for v in s], round(np.mean(st), 1) if st else ""])
    md.append(f"| {env_label} | al azar | — | {baseline[env]:.0f} | — | — |")
(OUT / "tabla_final.md").write_text("\n".join(md) + "\n\nDE muestral (n = 3 semillas). Pasos hasta la meta: "
                                    "media entre semillas de los pasos de los episodios exitosos.\n", encoding="utf-8")
with open(OUT / "tabla_final.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["entorno", "algoritmo", "recompensa", "exito_media", "exito_de", "seed100", "seed200", "seed300",
                "pasos_meta_media"])
    w.writerows(rows_csv)
print("\n".join(md))
print({k: len(v) for k, v in runs.items()})
