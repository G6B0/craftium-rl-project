"""Buffer de rollouts para PPO.

El mismo buffer funciona para CartPole (vector de floats) y Craftium (imágenes uint8).
La forma y tipo vienen del observation_space del entorno.

Cómo está organizado:
- Todo tiene forma (n_steps, n_envs, ...)
- En el paso t guardamos la obs que generó la acción a_t, junto con r_t, log_prob_t y V(s_t)
- terminated y truncated van separados. Solo truncated usa bootstrap
- final_values[t,e] = V de la última obs real cuando hubo truncamiento (0 en el resto)
  Esto es necesario porque el entorno reinicia solo y next_obs ya es del nuevo episodio
- last_value = V(next_obs) al terminar el rollout, para cerrar el cálculo de GAE
- Las obs se guardan en su tipo original (uint8 sigue siendo uint8)

El flujo es: recolectar → calcular advantages/returns → iterar minibatches → actualizar red.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, n_steps: int, n_envs: int, obs_shape, obs_dtype=np.float32):
        self.n_steps = int(n_steps)
        self.n_envs = int(n_envs)
        self.obs_shape = tuple(obs_shape)
        shape = (self.n_steps, self.n_envs)
        self.obs = np.zeros(shape + self.obs_shape, dtype=obs_dtype)
        self.actions = np.zeros(shape, dtype=np.int64)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.log_probs = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.terminated = np.zeros(shape, dtype=bool)
        self.truncated = np.zeros(shape, dtype=bool)
        self.final_values = np.zeros(shape, dtype=np.float32)
        self.last_value = np.zeros(self.n_envs, dtype=np.float32)
        self.pos = 0

    @classmethod
    def from_env(cls, env, n_steps: int) -> "RolloutBuffer":
        """Crea el buffer desde un entorno vectorizado."""
        space = env.single_observation_space
        return cls(n_steps, env.num_envs, space.shape, space.dtype)

    @property
    def full(self) -> bool:
        return self.pos >= self.n_steps

    def reset(self) -> None:
        self.pos = 0

    def add(self, obs, action, reward, log_prob, value, terminated, truncated) -> int:
        if self.full:
            raise RuntimeError("Buffer lleno, llama a reset() primero.")
        t = self.pos
        self.obs[t] = obs
        self.actions[t] = action
        self.rewards[t] = reward
        self.log_probs[t] = log_prob
        self.values[t] = value
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.pos += 1
        return t

    def __len__(self) -> int:
        return self.pos * self.n_envs

    def minibatches(
        self,
        advantages: np.ndarray,
        returns: np.ndarray,
        batch_size: int,
        rng: np.random.Generator | None = None,
        device: str | torch.device = "cpu",
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Genera minibatches barajados para entrenar.

        Aplana (tiempo × entornos) y baraja. Todos los minibatches miden batch_size.
        Si sobran muestras se descartan (es distinto en cada época así que no se pierde siempre lo mismo).
        Evita minibatches de tamaño 1 porque normalizarían a nan.
        """
        if not self.full:
            raise RuntimeError("Rollout incompleto.")
        total = self.n_steps * self.n_envs
        if not 1 < batch_size <= total:
            raise ValueError(f"batch_size tiene que estar entre 2 y {total}, pero llegó {batch_size}")
        advantages = np.asarray(advantages, dtype=np.float32)
        returns = np.asarray(returns, dtype=np.float32)
        if advantages.shape != (self.n_steps, self.n_envs) or returns.shape != advantages.shape:
            raise ValueError("advantages y returns tienen que tener forma (n_steps, n_envs)")

        rng = rng if rng is not None else np.random.default_rng()
        flat = {
            "obs": self.obs.reshape((total,) + self.obs_shape),
            "actions": self.actions.reshape(total),
            "log_probs": self.log_probs.reshape(total),
            "values": self.values.reshape(total),
            "advantages": advantages.reshape(total),
            "returns": returns.reshape(total),
        }
        order = rng.permutation(total)
        for start in range(0, total - batch_size + 1, batch_size):
            idx = order[start : start + batch_size]
            batch = {}
            for key, arr in flat.items():
                tensor = torch.from_numpy(arr[idx])  # mantiene uint8 si venía así
                if key == "actions":
                    tensor = tensor.long()
                batch[key] = tensor.to(device)
            yield batch


@dataclass
class EpisodeStats:
    """Stats de los episodios que terminaron durante el rollout."""

    returns: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)


class EpisodeTracker:
    """Acumula retorno y longitud de cada entorno entre rollouts."""

    def __init__(self, n_envs: int):
        self.ret = np.zeros(n_envs, dtype=np.float64)
        self.len = np.zeros(n_envs, dtype=np.int64)

    def update(self, reward, done, stats: EpisodeStats) -> None:
        self.ret += reward
        self.len += 1
        for e in np.flatnonzero(done):
            stats.returns.append(float(self.ret[e]))
            stats.lengths.append(int(self.len[e]))
            self.ret[e] = 0.0
            self.len[e] = 0


def _final_observations(info: dict, env_ids: np.ndarray, n_envs: int):
    """Extrae la última obs real de los entornos que truncaron (Gymnasium 0.29.1)."""
    finals = info.get("final_observation")
    if finals is None:
        raise KeyError("info no tiene 'final_observation', verifica que uses Gymnasium 0.29+")
    return np.stack([finals[e] for e in env_ids])


def make_vector_env(config, n_envs):
    """Crea un entorno vectorizado para recolectar rollouts.

    CartPole usa SyncVectorEnv (rápido, sin procesos).
    Craftium usa AsyncVectorEnv (cada entorno lanza su propio Luanti, en modo síncrono
    uno solo da ~60 pasos/s). No probado con Craftium en local, se corre en servidor.

    Importante: llamar close() al terminar (usar un bloque finally).

    Args:
        config: configuración del entorno (id, recompensa, horizonte, etc)
        n_envs: cuántos entornos en paralelo
    """
    import gymnasium as gym

    from .environments import make_env

    fns = [lambda: make_env(config) for _ in range(n_envs)]
    if config.env_id == "CartPole-v1":
        return gym.vector.SyncVectorEnv(fns)
    return gym.vector.AsyncVectorEnv(fns)


def collect_rollout(
    env,
    agent,
    buffer: RolloutBuffer,
    obs: np.ndarray,
    tracker: EpisodeTracker | None = None,
) -> tuple[np.ndarray, EpisodeStats]:
    """Llena el buffer con buffer.n_steps pasos del entorno.

    obs: observación actual (n_envs, *shape)
    Devuelve: (próxima obs, estadísticas de episodios terminados)
    """
    buffer.reset()
    stats = EpisodeStats()
    tracker = tracker if tracker is not None else EpisodeTracker(buffer.n_envs)

    for _ in range(buffer.n_steps):
        actions, log_probs, values = agent.act(obs)
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        t = buffer.add(obs, actions, rewards, log_probs, values, terminated, truncated)

        # Bootstrap en truncamiento: V de la última obs real, no la del reinicio
        trunc_only = np.asarray(truncated) & ~np.asarray(terminated)
        if trunc_only.any():
            ids = np.flatnonzero(trunc_only)
            final_obs = _final_observations(info, ids, buffer.n_envs)
            buffer.final_values[t, ids] = np.asarray(agent.value(final_obs), dtype=np.float32).reshape(-1)

        tracker.update(rewards, np.asarray(terminated) | np.asarray(truncated), stats)
        obs = next_obs

    buffer.last_value[:] = np.asarray(agent.value(obs), dtype=np.float32).reshape(-1)
    return obs, stats
