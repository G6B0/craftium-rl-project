"""GAE y retornos (Schulman et al. 2016) para PPO.

Función pura sobre arreglos NumPy: no depende del buffer de Kaori ni de las
redes de Gabriel. Quien la llame solo debe entregar los arreglos con la forma
indicada abajo.

Formas: todo es ``(T, n_envs)``. También se aceptan arreglos ``(T,)``
(un solo entorno); en ese caso la salida también es ``(T,)``.

Recurrencia (de atrás hacia adelante):

    δ_t = r_t + γ · V(s_{t+1}) · (1 - terminated_t) − V(s_t)
    Â_t = δ_t + γ · λ · (1 - done_t) · Â_{t+1}        done = terminated | truncated
    V_targ_t = Â_t + V(s_t)

Fin de episodio:
  * ``terminated``: el estado siguiente es terminal, no hay bootstrap.
  * ``truncated``: corte por límite de pasos, sí hay bootstrap, pero con el
    valor del estado final REAL del episodio. Con autoreset (Gymnasium
    vectorizado) la observación que sigue ya es la del reinicio, así que ese
    valor no está en ``values[t+1]``: hay que pasarlo en ``final_values``.
  * En ambos casos se corta la traza de λ: el avance no cruza episodios.
"""

from __future__ import annotations

import numpy as np


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    last_value: np.ndarray | float,
    gamma: float,
    gae_lambda: float,
    final_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula ``(advantages, returns)``.

    Args:
        rewards: ``r_t`` recibida al ejecutar la acción en el paso ``t``.
        values: ``V(s_t)`` guardado al recolectar (salida de ``agent.act``).
        terminated: ``True`` si el episodio terminó tras el paso ``t``.
        truncated: ``True`` si el episodio se cortó por límite tras el paso ``t``.
        last_value: ``V(s_T)``, de ``agent.value(next_obs)`` al cerrar el
            rollout. Forma ``(n_envs,)`` (o escalar si hay un solo entorno).
            Se ignora en los entornos donde el último paso terminó o se cortó.
        gamma: factor de descuento.
        gae_lambda: λ de GAE.
        final_values: ``V(s_final)`` en los pasos truncados, forma ``(T, n_envs)``.
            Solo se leen donde ``truncated`` es ``True``. Obligatorio si hay
            algún truncamiento.

    Returns:
        ``advantages`` y ``returns`` (``V_targ``), ``float32`` con la forma de entrada.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)

    squeeze = rewards.ndim == 1
    if squeeze:
        rewards, values = rewards[:, None], values[:, None]
        terminated, truncated = terminated[:, None], truncated[:, None]
        if final_values is not None:
            final_values = np.asarray(final_values)[:, None]

    if rewards.ndim != 2:
        raise ValueError(f"se esperaba (T, n_envs) o (T,), llegó {rewards.shape}")
    shape = rewards.shape
    for name, arr in (("values", values), ("terminated", terminated), ("truncated", truncated)):
        if arr.shape != shape:
            raise ValueError(f"{name} tiene forma {arr.shape}, se esperaba {shape}")

    n_steps, n_envs = shape
    last_value = np.broadcast_to(np.asarray(last_value, dtype=np.float64), (n_envs,))

    if truncated.any():
        if final_values is None:
            raise ValueError(
                "hay pasos truncados: pasa final_values con V(estado final) "
                "(con autoreset, values[t+1] ya es el valor del reinicio)"
            )
        final_values = np.asarray(final_values, dtype=np.float64)
        if final_values.shape != shape:
            raise ValueError(f"final_values tiene forma {final_values.shape}, se esperaba {shape}")
    else:
        final_values = np.zeros(shape)

    done = terminated | truncated
    advantages = np.zeros(shape)
    gae = np.zeros(n_envs)

    for t in reversed(range(n_steps)):
        next_value = last_value if t == n_steps - 1 else values[t + 1]
        # Valor del estado siguiente: 0 si terminó, V(final) si se cortó.
        next_value = np.where(truncated[t], final_values[t], next_value)
        next_value = np.where(terminated[t], 0.0, next_value)

        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * gae_lambda * (~done[t]) * gae
        advantages[t] = gae

    returns = advantages + values

    advantages = advantages.astype(np.float32)
    returns = returns.astype(np.float32)
    if squeeze:
        return advantages[:, 0], returns[:, 0]
    return advantages, returns