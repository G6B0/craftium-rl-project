"""Bucle de entrenamiento PPO: recolectar, GAE, actualizar, registrar, evaluar y guardar.

Usa tal cual lo ya hecho por el equipo:
  * ``ActorCriticAgent`` y ``ppo_loss`` (Gabriel).
  * ``compute_gae`` (``gae.py``).
  * ``evaluate()`` para la evaluación periódica y final.

Con ``algorithm: ppg`` el mismo bucle agrega la fase auxiliar de PPG (``ppg.py``,
adaptado de CleanRL): cada ``aux_interval`` actualizaciones se destila el valor
en el encoder. La fase de política es idéntica a la de PPO.

``RolloutBuffer`` y ``collect_rollout`` de este archivo son los que usa el
entrenamiento; con ellos se hicieron las 36 corridas finales. ``rollout.py`` tiene
un buffer equivalente con el mismo contrato (ver los comentarios ``# CONTRATO BUFFER``).
El de aquí además registra si cada episodio llegó a la meta, dato de las curvas de éxito.

Convención: ``rollout_steps`` son pasos POR ENTORNO. Cada actualización consume
``rollout_steps * n_envs`` pasos y ``total_steps`` cuenta pasos de todos los entornos.

Salidas en ``config.output_dir``:
  config.yaml, metrics.jsonl, evaluation.json, checkpoint.pt (pesos, vía
  ``agent.save``), train_state.pt (optimizador y contador, para retomar) y
  run_info.json (SHA del commit, n_envs, duración).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from .actor_critic import ActorCriticAgent
from .config import Config, seed_everything, write_json
from .environments import make_env
from .evaluation import evaluate
from .gae import compute_gae
from .losses import ppo_loss
from .ppg import AuxBuffer, PPGAgent, auxiliary_phase, check_aux_memory

SAVE_EVERY_SECONDS = 60.0


# --------------------------------------------------------------------------- #
# Buffer del entrenamiento (mismo contrato que rollout.RolloutBuffer)
# --------------------------------------------------------------------------- #
class RolloutBuffer:
    """Guarda un rollout de ``n_steps`` pasos × ``n_envs`` entornos."""

    def __init__(self, n_steps, n_envs, obs_shape, obs_dtype):
        self.n_steps, self.n_envs = n_steps, n_envs
        self.obs = np.zeros((n_steps, n_envs, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros((n_steps, n_envs), dtype=np.int64)
        self.rewards = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.terminated = np.zeros((n_steps, n_envs), dtype=bool)
        self.truncated = np.zeros((n_steps, n_envs), dtype=bool)
        # V(estado final real) en los pasos truncados; 0 en el resto.
        self.final_values = np.zeros((n_steps, n_envs), dtype=np.float32)

    def add(self, t, obs, action, reward, log_prob, value, terminated, truncated, final_value):
        self.obs[t] = obs
        self.actions[t] = action
        self.rewards[t] = reward
        self.log_probs[t] = log_prob
        self.values[t] = value
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.final_values[t] = final_value

    def minibatches(self, advantages, returns, batch_size, device, rng):
        """Rinde diccionarios de tensores del MISMO tamaño para ``ppo_loss``.

        Mezcla todos los pasos de todos los entornos. El resto que no completa
        un minibatch se descarta (``ppo_loss`` normaliza ventajas por minibatch
        y con tamaño 1 daría ``nan``).
        """
        total = self.n_steps * self.n_envs
        batch_size = min(batch_size, total)
        flat = {
            "obs": self.obs.reshape(total, *self.obs.shape[2:]),
            "actions": self.actions.reshape(total),
            "log_probs": self.log_probs.reshape(total),
            "values": self.values.reshape(total),
            "advantages": advantages.reshape(total),
            "returns": returns.reshape(total),
        }
        order = rng.permutation(total)
        for start in range(0, total - batch_size + 1, batch_size):
            idx = order[start:start + batch_size]
            batch = {k: torch.as_tensor(v[idx], device=device) for k, v in flat.items()}
            batch["actions"] = batch["actions"].long()
            yield batch


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _builtin(x):
    """Convierte NumPy/NaN/Inf a tipos que ``json`` acepta (NaN/Inf → None)."""
    if isinstance(x, dict):
        return {k: _builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_builtin(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def _git_sha():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_builtin(row), ensure_ascii=False, allow_nan=False) + "\n")


def make_vector_env(config, n_envs, reward_scale=1.0):
    """Entornos en paralelo. Craftium usa procesos (``AsyncVectorEnv``).

    ``reward_scale`` multiplica la recompensa SOLO en entrenamiento (``evaluate()``
    crea sus propios entornos y mide con la recompensa base).
    """
    def make_one():
        env = make_env(config)
        if reward_scale != 1.0:
            env = gym.wrappers.TransformReward(env, lambda r: r * reward_scale)
        return env

    fns = [make_one for _ in range(n_envs)]
    if config.env_id.startswith("Craftium") and n_envs > 1:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)


def build_agent(config, obs_shape, n_actions):
    """Agente según ``config.algorithm`` (``agents.make_agent`` hace lo mismo al evaluar)."""
    if config.algorithm == "ppg":
        return PPGAgent(obs_shape, n_actions, config)
    return ActorCriticAgent(obs_shape, n_actions, config)


def _final_values(agent, infos, terminated, truncated, n_envs):
    """V(estado final real) en los entornos cortados por límite de pasos.

    Con autoreset, la observación que devuelve ``step`` ya es la del reinicio;
    la real viene en ``infos["final_observation"]`` (Gymnasium 0.29).
    """
    out = np.zeros(n_envs, dtype=np.float32)
    idx = [i for i in range(n_envs) if truncated[i] and not terminated[i]]
    if idx:
        finals = np.stack([infos["final_observation"][i] for i in idx])
        out[idx] = np.asarray(agent.value(finals), dtype=np.float32).reshape(-1)
    return out


def _explained_variance(values, returns):
    var = np.var(returns)
    return float("nan") if var < 1e-12 else float(1.0 - np.var(returns - values) / var)


# --------------------------------------------------------------------------- #
# Recolección y actualización
# --------------------------------------------------------------------------- #
def collect_rollout(agent, envs, buffer, obs, ep_return, ep_len, reward_scale=1.0):
    """Llena el buffer. Devuelve ``(obs_siguiente, last_value, episodios_terminados)``.

    Los retornos de episodio se registran en unidades ORIGINALES (se deshace ``reward_scale``).
    """
    n_envs = buffer.n_envs
    finished = []  # (retorno_de_entrenamiento, largo, exito|None)
    for t in range(buffer.n_steps):
        actions, log_probs, values = agent.act(obs)
        next_obs, rewards, term, trunc, infos = envs.step(actions)
        term, trunc = np.asarray(term, dtype=bool), np.asarray(trunc, dtype=bool)
        trunc_only = trunc & ~term
        final_values = _final_values(agent, infos, term, trunc_only, n_envs)

        # CONTRATO BUFFER: add(t, obs, action, reward, log_prob, value, terminated, truncated, final_value)
        buffer.add(t, obs, actions, rewards, log_probs, values, term, trunc_only, final_values)

        ep_return += rewards / reward_scale
        ep_len += 1
        for i in np.flatnonzero(term | trunc):
            final_info = infos.get("final_info", [None] * n_envs)[i] or {}
            success = final_info.get("is_success")
            finished.append((float(ep_return[i]), int(ep_len[i]), None if success is None else bool(success)))
            ep_return[i], ep_len[i] = 0.0, 0
        obs = next_obs

    last_value = np.asarray(agent.value(obs), dtype=np.float32).reshape(-1)
    return obs, last_value, finished


def update(agent, optimizer, buffer, last_value, config, rng):
    """GAE + épocas de PPO. Devuelve ``(métricas, returns)``; PPG reusa los retornos."""
    # CONTRATO BUFFER: rewards, values, terminated, truncated y final_values con forma (T, n_envs)
    advantages, returns = compute_gae(
        buffer.rewards, buffer.values, buffer.terminated, buffer.truncated,
        last_value, config.gamma, config.gae_lambda, final_values=buffer.final_values,
    )

    sums, n_batches, epochs_run, stopped_early = {}, 0, 0, False
    for _ in range(config.epochs):
        epoch_kl = []
        # CONTRATO BUFFER: minibatches(advantages, returns, batch_size, device, rng) → dicts para ppo_loss
        for batch in buffer.minibatches(advantages, returns, config.batch_size, agent.device, rng):
            total, stats = ppo_loss(agent, batch, config)
            optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            epoch_kl.append(float(stats["approx_kl"]))
            n_batches += 1
        epochs_run += 1
        # target_kl = 0 desactiva el corte. 1.5× es la tolerancia habitual (SB3).
        if config.target_kl > 0 and epoch_kl and np.mean(epoch_kl) > 1.5 * config.target_kl:
            stopped_early = True
            break

    metrics = {k: v / max(n_batches, 1) for k, v in sums.items()}
    metrics["explained_variance"] = _explained_variance(buffer.values, returns)
    metrics["epochs_run"] = epochs_run
    metrics["stopped_early_kl"] = stopped_early
    return metrics, returns


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(agent, optimizer, out_dir, step, n_update):
    # Pesos (los lee ``rl-evaluate``) y, aparte, optimizador + contador para retomar.
    agent.save(str(out_dir / "checkpoint.pt"), step=step)
    torch.save({"optimizer": optimizer.state_dict(), "step": step, "update": n_update},
               out_dir / "train_state.pt")


def load_train_state(agent, optimizer, out_dir):
    agent.load(str(out_dir / "checkpoint.pt"))
    state = torch.load(out_dir / "train_state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    return int(state["step"]), int(state["update"])


# --------------------------------------------------------------------------- #
# Entrenamiento
# --------------------------------------------------------------------------- #
def train(config, n_envs=None, resume=False, reward_scale=None):
    """Entrena PPO según ``config`` y devuelve el resultado de la evaluación final.

    Args:
        config: ``Config`` (ya validada).
        n_envs: entornos en paralelo. ``None`` → ``config.n_envs`` si existe, si no 1.
        resume: retoma desde ``checkpoint.pt`` y ``train_state.pt`` de ``output_dir``
            (pasar el mismo ``reward_scale`` que en la corrida original).
        reward_scale: factor de la recompensa de ENTRENAMIENTO. ``None`` → ``config.reward_scale``
            si existe, si no 1.0. Útil cuando los retornos son grandes (p. ej. ±100):
            la cabeza lineal del crítico de PPG, sobre features desacoplados, no los
            aprende bien (CleanRL lo evita con ``NormalizeReward``). Usar el mismo valor
            en PPO y PPG para que la comparación sea justa.
    """
    n_envs = n_envs or getattr(config, "n_envs", 1)
    reward_scale = float(reward_scale or getattr(config, "reward_scale", 1.0))
    if reward_scale <= 0:
        raise ValueError("reward_scale debe ser positivo")
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed, config.torch_threads)
    rng = np.random.default_rng(config.seed)

    envs = make_vector_env(config, n_envs, reward_scale)
    try:
        obs_shape = tuple(envs.single_observation_space.shape)
        n_actions = int(envs.single_action_space.n)
        agent = build_agent(config, obs_shape, n_actions)
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)

        step, n_update = 0, 0
        if resume:
            step, n_update = load_train_state(agent, optimizer, out_dir)
            print(f"Retomando desde step={step}, update={n_update}")
        else:
            config.save(out_dir / "config.yaml")
            (out_dir / "metrics.jsonl").write_text("", encoding="utf-8")

        steps_per_update = config.rollout_steps * n_envs
        next_eval = (step // config.eval_interval + 1) * config.eval_interval
        metrics_path = out_dir / "metrics.jsonl"

        obs, _ = envs.reset(seed=[config.seed + i + n_update * n_envs for i in range(n_envs)])
        sample = np.asarray(obs)
        buffer = RolloutBuffer(config.rollout_steps, n_envs, sample.shape[1:], sample.dtype)
        ep_return, ep_len = np.zeros(n_envs, dtype=np.float64), np.zeros(n_envs, dtype=np.int64)

        aux = None
        if config.algorithm == "ppg":
            mib = check_aux_memory(config, n_envs, sample.shape[1:], sample.dtype)
            aux = AuxBuffer(config.rollout_steps, n_envs, config.aux_interval, sample.shape[1:], sample.dtype)
            print(f"PPG: buffer auxiliar de {mib:.0f} MiB, fase auxiliar cada {config.aux_interval} actualizaciones")

        t_start = time.time()
        step_at_start = step
        last_save = time.time()
        while step < config.total_steps:
            t_rollout = time.time()
            obs, last_value, finished = collect_rollout(agent, envs, buffer, obs, ep_return, ep_len, reward_scale)
            step += steps_per_update
            n_update += 1

            stats, returns = update(agent, optimizer, buffer, last_value, config, rng)
            elapsed = time.time() - t_start
            successes = [s for _, _, s in finished if s is not None]
            row = {
                "kind": "train", "update": n_update, "step": step, "seconds": elapsed,
                "steps_per_second": steps_per_update / max(time.time() - t_rollout, 1e-9),
                "episodes": len(finished),
                "mean_train_return": float(np.mean([r for r, _, _ in finished])) if finished else None,
                "mean_episode_length": float(np.mean([n for _, n, _ in finished])) if finished else None,
                "train_success_rate": float(np.mean(successes)) if successes else None,
                **stats,
            }
            _append_jsonl(metrics_path, row)
            print(f"[{step:>9}] ret={row['mean_train_return']} kl={stats['approx_kl']:.4f} "
                  f"ent={stats['entropy']:.3f} ev={stats['explained_variance']:.2f} "
                  f"sps={row['steps_per_second']:.0f}", flush=True)

            if aux is not None:
                aux.add(buffer.obs, returns)
                if aux.full:  # al reanudar, una fase a medias se pierde: el contador parte en 0
                    t_aux = time.time()
                    aux_stats = auxiliary_phase(agent, optimizer, aux, config, rng,
                                                config.aux_rollouts_per_minibatch or None)
                    aux.reset()
                    _append_jsonl(metrics_path, {
                        "kind": "aux", "update": n_update, "step": step,
                        "seconds": time.time() - t_start, "aux_seconds": time.time() - t_aux,
                        **aux_stats,
                    })
                    print(f"  aux: kl={aux_stats['aux_kl']:.4f} aux_v={aux_stats['aux_value_loss']:.3f} "
                          f"({time.time() - t_aux:.1f}s)", flush=True)

            if step >= next_eval:
                result = evaluate(agent, config, seed_start=config.eval_seed)
                _append_jsonl(metrics_path, {
                    "kind": "evaluation", "step": step, "seconds": time.time() - t_start,
                    "success_rate": result["success_rate"],
                    "mean_return_base": result["mean_return_base"],
                    "mean_steps_success": result["mean_steps_success"],
                })
                print(f"  eval: success_rate={result['success_rate']:.2f} "
                      f"return_base={result['mean_return_base']:.1f}", flush=True)
                while next_eval <= step:
                    next_eval += config.eval_interval
                save_checkpoint(agent, optimizer, out_dir, step, n_update)
                last_save = time.time()
            elif time.time() - last_save > SAVE_EVERY_SECONDS:
                save_checkpoint(agent, optimizer, out_dir, step, n_update)
                last_save = time.time()

        save_checkpoint(agent, optimizer, out_dir, step, n_update)
        final = evaluate(agent, config, config.final_eval_episodes, config.final_eval_seed)
        write_json(out_dir / "evaluation.json", _builtin(final))
        write_json(out_dir / "run_info.json", {
            "git_sha": _git_sha(), "n_envs": n_envs, "reward_scale": reward_scale, "total_steps": step,
            "steps_this_run": step - step_at_start, "seconds": time.time() - t_start,
        })
        print({k: v for k, v in final.items() if k != "episodes"})
        return final
    finally:
        envs.close()


def main():
    parser = argparse.ArgumentParser(description="Entrena PPO propio o PPG adaptado (según algorithm).")
    parser.add_argument("--config", required=True, help="YAML, p. ej. configs/cartpole_ppo.yaml")
    parser.add_argument("--n-envs", type=int, default=None, help="entornos en paralelo")
    parser.add_argument("--reward-scale", type=float, default=None,
                        help="factor de la recompensa de entrenamiento (la evaluación no cambia)")
    parser.add_argument("--output-dir", default=None, help="reemplaza output_dir del YAML")
    parser.add_argument("--resume", action="store_true", help="retomar desde output_dir")
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.output_dir:
        config.output_dir = args.output_dir
    train(config, n_envs=args.n_envs, resume=args.resume, reward_scale=args.reward_scale)


if __name__ == "__main__":
    main()
