"""Matriz de corridas de Room: 3 recompensas x 3 semillas por algoritmo (9 por algoritmo).

Cada integrante lanza solo su algoritmo (PPO o PPG) en su turno de GPU. Sin --run solo
lista las corridas, en orden de prioridad, y marca las que ya terminaron.

Orden de prioridad (por si no alcanza el tiempo):
  1. semilla 100 con las 3 recompensas;
  2. semillas 200 y 300 con shaped y sparse;
  3. semillas 200 y 300 con native.

Ejemplos:
  python -m rl_navigation.experiments --algorithm ppo
  python -m rl_navigation.experiments --algorithm ppo --run --n-envs 8
  python -m rl_navigation.experiments --algorithm ppo --seeds 100 --rewards sparse \\
      --total-steps 300000 --output results/pilot --run --n-envs 8     # piloto
  python -m rl_navigation.experiments --algorithm ppo --env RoomObstaculos \\
      --rewards sparse shaped --output results/final/custom --run      # entornos propios

Una corrida terminada (con evaluation.json) se salta; una interrumpida se retoma desde
su último checkpoint. Cada carpeta se llama <entorno>-<algoritmo>-<recompensa>-seed<N>.
"""
import argparse
from dataclasses import replace
from pathlib import Path

from .config import Config
from .training import train

SEEDS = (100, 200, 300)
REWARDS = ("native", "sparse", "shaped")
# RoomObstaculos y RoomDistractor: entornos propios derivados de Room (custom_envs.py).
MAX_STEPS = {"SmallRoom": 500, "Room": 1000, "RoomObstaculos": 1000, "RoomDistractor": 1000}


def _priority(reward, seed):
    if seed == SEEDS[0]:
        return 1
    return 3 if reward == "native" else 2


def run_dir(output, env, algorithm, reward, seed):
    return Path(output) / f"{env.lower()}-{algorithm}-{reward}-seed{seed}"


def matrix(base, output, env="Room", rewards=REWARDS, seeds=SEEDS):
    """Generar las corridas de un algoritmo (el de base) en orden de prioridad.

    Reemplaza env_id, reward_mode, seed, tope del episodio y output_dir de una copia
    de base; el resto de los hiperparámetros se mantiene igual en todas las corridas.
    No crea carpetas ni entrena.
    """
    combos = [(r, s) for s in seeds for r in rewards]
    combos.sort(key=lambda rs: (_priority(*rs), rs[1], rewards.index(rs[0])))
    for reward, seed in combos:
        yield replace(base, env_id=f"Craftium/{env}-v0", reward_mode=reward, seed=seed,
                      max_episode_steps=MAX_STEPS[env],
                      output_dir=str(run_dir(output, env, base.algorithm, reward, seed)))


def is_done(config):
    return (Path(config.output_dir) / "evaluation.json").exists()


def main():
    parser = argparse.ArgumentParser(description="Lista o lanza las corridas de Room de un algoritmo.")
    parser.add_argument("--algorithm", choices=("ppo", "ppg"), required=True)
    parser.add_argument("--env", choices=tuple(MAX_STEPS), default="Room")
    parser.add_argument("--config", default=None, help="por defecto configs/room_<algoritmo>.yaml")
    parser.add_argument("--output", default="results/final/room")
    parser.add_argument("--rewards", nargs="+", choices=REWARDS, default=list(REWARDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--total-steps", type=int, default=None, help="reemplaza total_steps del YAML")
    parser.add_argument("--n-envs", type=int, default=8, help="entornos en paralelo")
    parser.add_argument("--run", action="store_true", help="sin este flag solo lista las corridas")
    args = parser.parse_args()

    base = Config.load(args.config or f"configs/room_{args.algorithm}.yaml")
    base = replace(base, algorithm=args.algorithm)
    if args.total_steps:
        base = replace(base, total_steps=args.total_steps)
    configs = list(matrix(base, args.output, args.env, tuple(args.rewards), tuple(args.seeds)))

    for i, config in enumerate(configs, 1):
        config.validate()
        state = "lista" if is_done(config) else "pendiente"
        print(f"{i:>2}. {config.output_dir}  [{state}]  {config.total_steps} pasos", flush=True)
    if not args.run:
        return

    failed = []
    for config in configs:
        if is_done(config):
            continue
        resume = (Path(config.output_dir) / "train_state.pt").exists()
        print(f"\n=== {config.output_dir} ({'retoma' if resume else 'nueva'}) ===", flush=True)
        try:
            train(config, n_envs=args.n_envs, resume=resume)
        except Exception as error:  # una corrida caída no debe tirar las que siguen
            failed.append(config.output_dir)
            print(f"FALLÓ {config.output_dir}: {error!r}", flush=True)
    if failed:
        print("\nCorridas a repetir (se retoman con el mismo comando):", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
