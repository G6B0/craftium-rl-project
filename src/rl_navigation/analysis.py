"""Agregar métricas existentes y generar CSV/gráficos sin interfaz gráfica.

Espera el esquema histórico de config.yaml, evaluation.json y metrics.jsonl.
El equipo debe conservarlo o adaptar este lector a sus futuras salidas.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def main():
    """Leer ejecuciones dentro de directory y escribir resúmenes junto a ellas.

    Agrupa por entorno/algoritmo/recompensa y usa semillas como réplicas.
    Si encuentra las cuatro condiciones PPO/PPG y sparse/shaped, calcula
    contrastes descriptivos emparejados. No realiza pruebas de significación.
    Los gráficos muestran curvas individuales, no bandas de confianza.
    Falla si no existen evaluaciones o faltan archivos/campos requeridos;
    sobrescribe los archivos de análisis de una ejecución anterior.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    root = Path(args.directory)
    runs, curves = [], []
    for result_path in root.rglob("evaluation.json"):
        folder = result_path.parent
        config = yaml.safe_load((folder / "config.yaml").read_text())
        result = json.loads(result_path.read_text())
        identifiers = {k: config[k] for k in ("algorithm", "env_id", "reward_mode", "seed")}
        runs.append({**identifiers, **{k: v for k, v in result.items() if k not in {"episodes", "protocol"}}})
        for line in (folder / "metrics.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "evaluation":
                curves.append({**identifiers, **row})
    if not runs:
        raise SystemExit("No hay evaluaciones finales; no se fabricarán resultados")
    data = pd.DataFrame(runs)
    data.to_csv(root / "runs.csv", index=False)
    keys = ["env_id", "algorithm", "reward_mode"]
    data.groupby(keys).agg(n_seeds=("seed", "nunique"), success_mean=("success_rate", "mean"),
                          success_std=("success_rate", "std"), return_mean=("mean_return_base", "mean"),
                          steps_success_mean=("mean_steps_success", "mean")).to_csv(root / "summary.csv")
    # Contrastes emparejados por seed. No convertir episodios en réplicas independientes.
    factorial = data.pivot_table(index=["env_id", "seed"], columns=["algorithm", "reward_mode"],
                                values="success_rate", aggfunc="first")
    needed = [(a, r) for a in ("ppo", "ppg") for r in ("sparse", "shaped")]
    if all(column in factorial.columns for column in needed):
        complete = factorial.dropna(subset=needed)
        effects = pd.DataFrame(index=complete.index)
        effects["shaping_ppo"] = complete["ppo", "shaped"] - complete["ppo", "sparse"]
        effects["shaping_ppg"] = complete["ppg", "shaped"] - complete["ppg", "sparse"]
        effects["ppg_minus_ppo_sparse"] = complete["ppg", "sparse"] - complete["ppo", "sparse"]
        effects["ppg_minus_ppo_shaped"] = complete["ppg", "shaped"] - complete["ppo", "shaped"]
        effects["interaction"] = effects.shaping_ppg - effects.shaping_ppo
        effects.to_csv(root / "factorial_by_seed.csv")
        effects.groupby("env_id").agg(["mean", "std", "count"]).to_csv(root / "factorial_summary.csv")
    if curves:
        frame = pd.DataFrame(curves)
        frame.to_csv(root / "learning_curves.csv", index=False)
        for env, subset in frame.groupby("env_id"):
            for axis in ("step", "seconds"):
                fig, ax = plt.subplots()
                for (algorithm, reward, seed), group in subset.groupby(["algorithm", "reward_mode", "seed"]):
                    ax.plot(group[axis], group.success_rate, alpha=0.5, label=f"{algorithm}/{reward}/s{seed}")
                ax.set(xlabel="Interacciones" if axis == "step" else "Segundos", ylabel="Tasa de éxito", ylim=(0, 1), title=env)
                ax.legend(fontsize=5)
                fig.tight_layout()
                fig.savefig(root / f"{env.split('/')[-1]}-{axis}.png", dpi=180)
                plt.close(fig)
    print(f"Resumen de {len(runs)} ejecuciones en {root}")


if __name__ == "__main__":
    main()
