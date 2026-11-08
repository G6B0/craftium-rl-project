"""Borrador de matriz factorial: listar configuraciones no ejecuta entrenamiento.

Conserva el plan anterior de 40 ejecuciones; debe revisarse con el docente.
--run llama a train() con un solo entorno por corrida (lento en Craftium); para
corridas sueltas con varios entornos usar rl_navigation.training --n-envs.
"""
import argparse
from dataclasses import replace
import itertools
from pathlib import Path

from .config import Config, write_json
from .training import train


def matrix(base, output):
    """Generar 2 algoritmos x 2 habitaciones x 2 recompensas x 5 seeds.

    Reemplaza campos de base sin modificarla; usa horizontes 500/1000.
    No incluye recompensa native y no valida cada configuración por sí sola.
    output define nombres de carpetas, pero la función no crea archivos.
    """
    for algorithm, env, reward, seed in itertools.product(
            ("ppo", "ppg"), ("SmallRoom", "Room"), ("sparse", "shaped"), range(5)):
        yield replace(base, algorithm=algorithm, env_id=f"Craftium/{env}-v0",
                      reward_mode=reward, seed=seed, max_episode_steps=500 if env == "SmallRoom" else 1000,
                      output_dir=str(Path(output) / f"{env}-{algorithm}-{reward}-seed{seed}"))


def main():
    """Mostrar las configuraciones; con --run las entrena una tras otra."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/navigation.yaml")
    parser.add_argument("--output", default="results/final")
    parser.add_argument("--run", action="store_true", help="Sin este flag solo muestra las 40 configuraciones")
    args = parser.parse_args()
    configs = list(matrix(Config.load(args.config), args.output))
    for config in configs:
        config.validate()
        print(config.output_dir, config.total_steps, flush=True)
        if args.run:
            train(config)


if __name__ == "__main__":
    main()

