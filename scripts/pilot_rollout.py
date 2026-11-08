"""Script para medir velocidad y memoria antes de fijar el presupuesto de pasos.

No entrena de verdad: usa ventajas en cero solo para medir cuánto tarda
ppo_loss + backward + step. El GAE real va en el bucle de entrenamiento.

Ejemplos:
    python scripts/pilot_rollout.py --env CartPole-v1 --n-envs 4
    python scripts/pilot_rollout.py --env Craftium/SmallRoom-v0 --n-envs 4 \
        --output "results/$USER/piloto-smallroom.json"

Nota: con Craftium verifica que la forma sea [12, 64, 64]. Si sale otra cosa (512x512)
falta setear PYTHONPATH=src/
"""
import argparse
import json
import subprocess
import time

import numpy as np
import torch
from torch import nn

from rl_navigation.actor_critic import ActorCriticAgent
from rl_navigation.config import Config, seed_everything, write_json
from rl_navigation.losses import ppo_loss
from rl_navigation.rollout import RolloutBuffer, collect_rollout, make_vector_env


def sync(device):
    """Espera a que termine la GPU (en CPU no hace nada)."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def commit_sha():
    """SHA corto del commit actual, o None si falla."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def parse_args():
    """Lee los argumentos de la línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="CartPole-v1",
                   choices=["CartPole-v1", "Craftium/SmallRoom-v0", "Craftium/Room-v0"])
    p.add_argument("--reward-mode", default="native", choices=["native", "sparse", "shaped"])
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128, help="pasos por entorno en cada rollout")
    p.add_argument("--rollouts", type=int, default=3, help="cuántos rollouts medir (el primero es calentamiento)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max-episode-steps", type=int, default=500)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--output", default=None, help="donde guardar el JSON (la carpeta tiene que existir)")
    return p.parse_args()


def main():
    """Crea entornos, mide rollouts y actualizaciones, y guarda los resultados."""
    a = parse_args()
    config = Config(env_id=a.env, reward_mode=a.reward_mode, seed=a.seed, rollout_steps=a.rollout_steps,
                    batch_size=a.batch_size, epochs=a.epochs, max_episode_steps=a.max_episode_steps,
                    device=a.device, output_dir="results/piloto").validate()
    total = a.rollout_steps * a.n_envs
    if total < a.batch_size:
        raise SystemExit(f"rollout_steps * n_envs = {total} pero batch_size = {a.batch_size}, muy grande")
    seed_everything(config.seed, config.torch_threads)

    t0 = time.perf_counter()
    env = make_vector_env(config, a.n_envs)
    try:
        create_s = time.perf_counter() - t0
        shape = tuple(env.single_observation_space.shape)
        n_actions = int(env.single_action_space.n)
        print(f"Entorno: {a.env} x{a.n_envs} | forma de observación: {list(shape)} | acciones: {n_actions}")

        agent = ActorCriticAgent(shape, n_actions, config)
        buf = RolloutBuffer.from_env(env, a.rollout_steps)
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate)
        rng = np.random.default_rng(config.seed)
        zeros = np.zeros((a.rollout_steps, a.n_envs), np.float32)

        t0 = time.perf_counter()
        obs, _ = env.reset(seed=config.seed)
        reset_s = time.perf_counter() - t0

        collect_times, update_times, ep_returns, ep_lengths = [], [], [], []
        for i in range(a.rollouts + 1):  # el primero es warmup y no cuenta
            t0 = time.perf_counter()
            obs, stats = collect_rollout(env, agent, buf, obs)
            sync(agent.device)
            collect_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            for _ in range(a.epochs):
                for batch in buf.minibatches(zeros, zeros, a.batch_size, rng, agent.device):
                    total_loss, _ = ppo_loss(agent, batch, config)
                    optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
                    optimizer.step()
            sync(agent.device)
            update_s = time.perf_counter() - t0

            tag = "calentamiento" if i == 0 else f"rollout {i}"
            print(f"{tag}: recolección {collect_s:.1f}s ({total / collect_s:.0f} pasos/s) | "
                  f"actualización {update_s:.1f}s")
            if i > 0:
                collect_times.append(collect_s)
                update_times.append(update_s)
                ep_returns += stats.returns
                ep_lengths += stats.lengths
    finally:
        env.close()

    steps_per_s = total / float(np.mean(collect_times))
    update_s = float(np.mean(update_times))
    iteration_s = float(np.mean(collect_times)) + update_s
    summary = {
        "env_id": a.env, "reward_mode": a.reward_mode, "n_envs": a.n_envs,
        "obs_shape": list(shape), "device": str(agent.device), "commit": commit_sha(),
        "rollout_steps": a.rollout_steps, "transitions_per_rollout": total,
        "batch_size": a.batch_size, "epochs": a.epochs,
        "create_env_s": round(create_s, 2), "first_reset_s": round(reset_s, 2),
        "collect_s_mean": round(float(np.mean(collect_times)), 2),
        "update_s_mean": round(update_s, 2),
        "env_steps_per_s": round(steps_per_s, 1),
        "overall_steps_per_s": round(total / iteration_s, 1),
        "buffer_obs_mib": round(buf.obs.nbytes / 2**20, 1),
        "episodes_finished": len(ep_returns),
        "mean_episode_length": round(float(np.mean(ep_lengths)), 1) if ep_lengths else None,
        "hours_for_1M_steps": round(1_000_000 / (total / iteration_s) / 3600, 2),
        "hours_for_2M_steps": round(2_000_000 / (total / iteration_s) / 3600, 2),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if a.output:
        write_json(a.output, summary)
        print(f"Guardado en {a.output}")


if __name__ == "__main__":
    main()
