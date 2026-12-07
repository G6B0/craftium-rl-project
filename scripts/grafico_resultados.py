"""Gráficos comunes de resultados: PPO y PPG en el mismo panel, promediados por semilla.

Recibe cualquier lista de carpetas de corrida (p. ej. results/final/room/*). Cada carpeta
debe tener config.yaml y metrics.jsonl; evaluation.json es opcional (para la tabla).
Agrupa por (entorno, recompensa) y dibuja un panel por grupo: arriba el % de episodios de
entrenamiento que llegan al objetivo, abajo los pasos por episodio; línea = media de las
semillas, banda = ± desviación estándar (media móvil de 5 actualizaciones antes de promediar).

Uso:
  python scripts/grafico_resultados.py results/final/room/* --salida room.png --tabla room.md
  python scripts/grafico_resultados.py results/final/custom/* --salida custom.png --titulo "Entornos custom"
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

BG, INK, MUTED, GRID = "#F5F7F4", "#13231B", "#5B6660", "#D9D8D0"
COLORS = {"ppo": "#2E6DB4", "ppg": "#C8781A"}
NAMES = {"ppo": "PPO propio", "ppg": "PPG (CleanRL adaptado)"}
REWARD_NAMES = {"native": "Recompensa original", "sparse": "Recompensa escasa", "shaped": "Reward shaping"}
REWARD_ORDER = ("native", "sparse", "shaped")
plt.rcParams.update({"font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def smooth(y, k=5):
    y = np.asarray(y, dtype=float)
    return np.array([np.nanmean(y[max(0, i - k + 1):i + 1]) for i in range(len(y))])


def load_run(folder):
    """Leer una corrida; devuelve None si falta la configuración o las métricas."""
    folder = Path(folder)
    if not (folder / "config.yaml").exists() or not (folder / "metrics.jsonl").exists():
        return None
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (folder / "metrics.jsonl").read_text().splitlines() if l.strip()]
    train = [r for r in rows if r["kind"] == "train" and r.get("train_success_rate") is not None]
    final = None
    if (folder / "evaluation.json").exists():
        final = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    return {"config": config, "folder": folder, "final": final,
            "x": np.array([r["step"] / 1000 for r in train]),
            "success": smooth([100 * r["train_success_rate"] for r in train]),
            "length": smooth([r["mean_episode_length"] for r in train])}


def mean_curve(runs, key):
    """Media y desviación entre semillas sobre una grilla común (hasta la corrida más corta)."""
    end = min(r["x"][-1] for r in runs)
    grid = np.linspace(max(r["x"][0] for r in runs), end, 120)
    ys = np.array([np.interp(grid, r["x"], r[key]) for r in runs])
    return grid, ys.mean(axis=0), ys.std(axis=0)


def final_stats(runs):
    """Media ± desviación de la evaluación final entre semillas (None si no hay)."""
    finals = [r["final"] for r in runs if r["final"]]
    if not finals:
        return None
    def stat(name, scale=1.0):
        vals = [f[name] * scale for f in finals if f.get(name) is not None]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else None
    return {"n": len(finals), "success": stat("success_rate", 100),
            "steps": stat("mean_steps_success"), "return": stat("mean_return_base")}


def fmt(pair, digits=1):
    return "—" if pair is None else f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("carpetas", nargs="+", help="carpetas de corrida (config.yaml + metrics.jsonl)")
    parser.add_argument("--salida", default="resultados.png")
    parser.add_argument("--tabla", default=None, help="guardar la tabla de evaluación final (Markdown)")
    parser.add_argument("--titulo", default=None)
    args = parser.parse_args()

    groups = defaultdict(list)  # (entorno, recompensa) -> algoritmo -> corridas
    for folder in args.carpetas:
        run = load_run(folder)
        if run and len(run["x"]) > 1:
            c = run["config"]
            groups[(c["env_id"], c["reward_mode"])].append(run)
    if not groups:
        raise SystemExit("Ninguna carpeta tiene config.yaml y metrics.jsonl con datos de entrenamiento.")

    keys = sorted(groups, key=lambda k: (k[0], REWARD_ORDER.index(k[1])))
    envs = sorted({k[0] for k in keys})
    rewards = [r for r in REWARD_ORDER if any(k[1] == r for k in keys)]
    fig, axes = plt.subplots(2 * len(envs), len(rewards), figsize=(5.6 * len(rewards), 8 * len(envs)),
                             dpi=100, squeeze=False)
    fig.patch.set_facecolor(BG)
    table = ["| Entorno | Recompensa | Algoritmo | Semillas | Éxito (%) | Pasos hasta la meta | Retorno base |",
             "|---|---|---|---|---|---|---|"]
    for e, env in enumerate(envs):
        for c, reward in enumerate(rewards):
            runs = groups.get((env, reward), [])
            for r_, (key, ylab) in enumerate((("success", "Episodios que llegan al objetivo (%)"),
                                              ("length", "Pasos por episodio"))):
                ax = axes[2 * e + r_, c]
                ax.set_facecolor(BG)
                ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                for s in ("left", "bottom"):
                    ax.spines[s].set_color(GRID)
                for alg in ("ppo", "ppg"):
                    sel = [r for r in runs if r["config"]["algorithm"] == alg]
                    if not sel:
                        continue
                    x, m, sd = mean_curve(sel, key)
                    ax.plot(x, m, color=COLORS[alg], lw=2.6, label=f"{NAMES[alg]} (n={len(sel)})")
                    ax.fill_between(x, m - sd, m + sd, color=COLORS[alg], alpha=0.18, lw=0)
                if key == "success":
                    ax.set_ylim(0, 105)
                    ax.set_title(f"{env.split('/')[-1].replace('-v0', '')} · {REWARD_NAMES[reward]}",
                                 loc="left", fontsize=15, fontweight="bold", pad=10)
                    ax.legend(frameon=False, fontsize=11, loc="lower right")
                else:
                    ax.set_ylim(bottom=0)
                    ax.set_xlabel("Pasos de entrenamiento (miles)")
                if c == 0:
                    ax.set_ylabel(ylab)
            for alg in ("ppo", "ppg"):
                sel = [r for r in runs if r["config"]["algorithm"] == alg]
                if sel:
                    st = final_stats(sel)
                    table.append(f"| {env.split('/')[-1]} | {reward} | {alg.upper()} | {len(sel)} | "
                                 + (f"{fmt(st['success'])} | {fmt(st['steps'])} | {fmt(st['return'])} |" if st
                                    else "— | — | — |"))
    if args.titulo:
        fig.suptitle(args.titulo, x=0.01, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.99, 0.003, "Línea: media entre semillas · banda: ± desviación estándar · media móvil de 5 actualizaciones",
             ha="right", va="bottom", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97 if args.titulo else 1))
    fig.savefig(args.salida, facecolor=BG)
    print(args.salida)
    print("\n".join(table))
    if args.tabla:
        Path(args.tabla).write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
