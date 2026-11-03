"""Pérdidas de PPO (Schulman et al., 2017): política recortada, valor y entropía.

Esqueleto con firmas; los cuerpos marcados con TODO los escribe el equipo.
tests/test_losses.py falla hasta completarlos. Aquí no se llama al optimizador:
backward(), el recorte de gradientes (max_grad_norm) y step() son del bucle.

Todas las funciones reciben tensores 1D de forma (B,) del mismo minibatch.
Convención de signo: se devuelven pérdidas a MINIMIZAR, por eso el objetivo
recortado y la entropía aparecen con signo negativo.
"""
import torch


def policy_loss(new_log_prob, old_log_prob, advantages, clip_epsilon):
    """Calcular la pérdida recortada de la política y estadísticas de diagnóstico.

    ratio = exp(new_log_prob - old_log_prob)
    L = -mean(min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A))

    Devuelve (loss, stats). loss es un tensor escalar con gradiente.
    stats contiene floats sin gradiente:
      - "approx_kl": mean((ratio - 1) - log(ratio)), estimador de KL(viejo||nuevo).
      - "clip_fraction": fracción de muestras con |ratio - 1| > eps.
    old_log_prob y advantages vienen del rollout y no deben recibir gradiente.
    """
    # TODO
    raise NotImplementedError


def value_loss(new_value, returns, old_value=None, clip_epsilon=None):
    """Calcular el error cuadrático medio mean((V - R)^2) del crítico.

    Si se entregan old_value y clip_epsilon, aplicar además el recorte de
    valor usado en implementaciones como baselines/CleanRL:
      V_clip = old_value + clip(V - old_value, -eps, eps)
      L = mean(max((V - R)^2, (V_clip - R)^2))
    El recorte es opcional; documentar en el informe si se usa.
    """
    # TODO
    raise NotImplementedError


def normalize(advantages, eps=1e-8):
    """Restar la media y dividir por la desviación estándar (más eps) del minibatch."""
    # TODO
    raise NotImplementedError


def ppo_loss(agent, batch, config, normalize_advantages=True, clip_value=False):
    """Combinar las tres pérdidas para un minibatch; devolver (total, stats).

    batch: diccionario de tensores en agent.device (claves a acordar con el
    buffer y GAE; ver docs/ACTOR_CRITICO.md):
      obs (B, *shape), actions (B,) long, log_probs (B,), values (B,),
      advantages (B,), returns (B,).
    total = L_politica + config.value_coef * L_valor - config.entropy_coef * mean(entropía)

    stats agrega a las de policy_loss: "policy_loss", "value_loss" y
    "entropy" como floats, para registrarlas en TensorBoard.
    """
    # TODO: evaluate_actions, normalizar ventajas si corresponde, combinar.
    raise NotImplementedError
