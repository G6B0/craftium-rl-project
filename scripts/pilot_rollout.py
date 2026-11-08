"""Piloto de velocidad y memoria usando el MISMO código del entrenamiento (training.py).

Mide, antes de fijar el presupuesto de pasos: pasos por segundo con varios
entornos, duración de una actualización completa (GAE + épocas de PPO) y memoria
del buffer. Usa el RolloutBuffer, collect_rollout, update y make_vector_env de
training.py, así que lo que se mide es lo que correrá en el entrenamiento real.
No evalúa ni guarda checkpoints; los pesos parten al azar, no se busca aprender.

Ejemplos (con PYTHONPATH apuntando a src/):
    python scripts/pilot_rollout.py --env CartPole-v1 --n-envs 4
    python scripts/pilot_rollout.py --env Craftium/SmallRoom-v0 --n-envs 4 \
        --output "results/$USER/piloto-smallroom.json"

Antes de usar Craftium, comprueba que la forma sea [12, 64, 64]; si dice otra
(por ejemplo 512x512), falta el PYTHONPATH.
"""
import argparse
import json
import subprocess
import time

import numpy as np
import torch

from rl_navigation.config import Config, seed_everything, write_json
from rl_navigation.training import RolloutBuffer, build_agent, collect_rollout, make_vector_env, update


def sync(device):
    """Esperar a la GPU para que los tiempos sean reales (no hace nada en CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def commit_sha():
    """SHA corto del commit actual, o None si no se puede leer (guardar junto a los resultados)."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def parse_args():
    """Leer opciones de línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="CartPole-v1",
                   choices=["CartPole-v1", "Craftium/SmallRoom-v0", "Craftium/Room-v0"])
    p.add_argument("--reward-mode", default="native", choices=["native", "sparse", "shaped"])
    p.add_argument("--algorithm", default="ppo", choices=["ppo", "ppg"])
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128, help="pasos por entorno en cada rollout")
    p.add_argument("--rollouts", type=int, default=3, help="cuántos rollouts medir (tras 1 de calentamiento)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max-episode-steps", type=int, default=500)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--output", default=None, help="ruta del JSON de resultados (la carpeta debe existir)")
    return p.parse_args()


def main():
    """Crear entornos, medir rollouts y actualizaciones, y escribir el resumen."""
    a = parse_args()
    config = Config(algorithm=a.algorithm, env_id=a.env, reward_mode=a.reward_mode, seed=a.seed,
                    rollout_steps=a.rollout_steps, batch_size=a.batch_size, epochs=a.epochs,
                    max_episode_steps=a.max_episode_steps, device=a.device,
                    output_dir="results/piloto").validate()
    total = a.rollout_steps * a.n_envs
    if total < a.batch_size:
        raise SystemExit(f"rollout_steps * n_envs = {total} es menor que batch_size = {a.batch_size}")
    seed_everything(config.seed, config.torch_threads)

    t0 = time.perf_counter()
    env = make_vector_env(config, a.n_envs)
    try:
        create_s = time.perf_counter() - t0
        shape = tuple(env.single_observation_space.shape)
        n_actions = int(env.single_action_space.n)
        print(f"Entorno: {a.env} x{a.n_envs} | forma de observación: {list(shape)} | acciones: {n_actions}")

        agent = build_agent(config, shape, n_actions)
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)
        rng = np.random.default_rng(config.seed)

        t0 = time.perf_counter()
        obs, _ = env.reset(seed=[config.seed + i for i in range(a.n_envs)])
        reset_s = time.perf_counter() - t0

        sample = np.asarray(obs)
        buf = RolloutBuffer(a.rollout_steps, a.n_envs, sample.shape[1:], sample.dtype)
        ep_return = np.zeros(a.n_envs, dtype=np.float64)
        ep_len = np.zeros(a.n_envs, dtype=np.int64)

        collect_times, update_times, epochs_run, finished_all = [], [], [], []
        for i in range(a.rollouts + 1):  # el primero es calentamiento y no se cuenta
            t0 = time.perf_counter()
            obs, last_value, finished = collect_rollout(agent, env, buf, obs, ep_return, ep_len)
            sync(agent.device)
            collect_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            stats, _ = update(agent, optimizer, buf, last_value, config, rng)
            sync(agent.device)
            update_s = time.perf_counter() - t0

            tag = "calentamiento" if i == 0 else f"rollout {i}"
            print(f"{tag}: recolección {collect_s:.1f}s ({total / collect_s:.0f} pasos/s) | "
                  f"actualización {update_s:.1f}s ({stats['epochs_run']} épocas)")
            if i > 0:
                collect_times.append(collect_s)
                update_times.append(update_s)
                epochs_run.append(stats["epochs_run"])
                finished_all += finished
    finally:
        env.close()

    collect_mean, update_mean = float(np.mean(collect_times)), float(np.mean(update_times))
    iteration_s = collect_mean + update_mean
    overall = total / iteration_s
    successes = [s for _, _, s in finished_all if s is not None]
    summary = {
        "env_id": a.env, "algorithm": a.algorithm, "reward_mode": a.reward_mode, "n_envs": a.n_envs,
        "obs_shape": list(shape), "device": str(agent.device), "commit": commit_sha(),
        "rollout_steps": a.rollout_steps, "transitions_per_rollout": total,
        "batch_size": a.batch_size, "epochs_configured": a.epochs,
        "epochs_run_mean": round(float(np.mean(epochs_run)), 2),
        "create_env_s": round(create_s, 2), "first_reset_s": round(reset_s, 2),
        "collect_s_mean": round(collect_mean, 2), "update_s_mean": round(update_mean, 2),
        "env_steps_per_s": round(total / collect_mean, 1),
        "overall_steps_per_s": round(overall, 1),
        "buffer_obs_mib": round(buf.obs.nbytes / 2**20, 1),
        "episodes_finished": len(finished_all),
        "mean_episode_length": round(float(np.mean([n for _, n, _ in finished_all])), 1) if finished_all else None,
        "train_success_rate": round(float(np.mean(successes)), 3) if successes else None,
        "hours_for_1M_steps": round(1_000_000 / overall / 3600, 2),
        "hours_for_2M_steps": round(2_000_000 / overall / 3600, 2),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if a.output:
        write_json(a.output, summary)
        print(f"Guardado en {a.output}")


if __name__ == "__main__":
    main()
