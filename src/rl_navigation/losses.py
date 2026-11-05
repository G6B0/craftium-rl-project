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
    advantages = advantages.detach()
    ratio = torch.exp(new_log_prob - old_log_prob.detach())
    L = -torch.mean(torch.min(ratio * advantages, torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages))
    approx_kl = torch.mean((ratio - 1) - torch.log(ratio))
    boolean_tensor = torch.abs(ratio -1 ) > clip_epsilon
    clip_fraction = boolean_tensor.float().mean()
    return L, {"approx_kl": approx_kl.item(), "clip_fraction": clip_fraction.item()}


def value_loss(new_value, returns, old_value=None, clip_epsilon=None):
    """Calcular el error cuadrático medio mean((V - R)^2) del crítico.

    Si se entregan old_value y clip_epsilon, aplicar además el recorte de
    valor usado en implementaciones como baselines/CleanRL:
        V_clip = old_value + clip(V - old_value, -eps, eps)
        L = mean(max((V - R)^2, (V_clip - R)^2))
    El recorte es opcional; documentar en el informe si se usa.
    """

    if old_value is not None and clip_epsilon is not None:
        V_clip = old_value + torch.clamp(new_value - old_value, -clip_epsilon, clip_epsilon)
        L = torch.mean(torch.max((new_value - returns) ** 2, (V_clip - returns) ** 2))
        return L
    L = torch.mean((new_value - returns) ** 2)
    return L

def normalize(advantages, eps=1e-8):
    """Restar la media y dividir por la desviación estándar (más eps) del minibatch."""
    mean = advantages.mean()
    std = advantages.std()
    return (advantages - mean) / (std + eps)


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
    log_prob, entropy , value = agent.evaluate_actions(batch["obs"], batch["actions"])
    advantages= batch["advantages"]
    if normalize_advantages:
        advantages = normalize(advantages)
    policy_loss_value, policy_stats = policy_loss(log_prob, batch["log_probs"], advantages, config.clip_epsilon)
    if clip_value:
        value_loss_value = value_loss(value, batch["returns"], batch["values"], config.clip_epsilon)
    else:
        value_loss_value = value_loss(value, batch["returns"])
    
    entropy_mean = torch.mean(entropy)
    total_loss = policy_loss_value + config.value_coef * value_loss_value - config.entropy_coef * entropy_mean
    stats = {**policy_stats, "policy_loss": policy_loss_value.item(), "value_loss": value_loss_value.item(), "entropy": entropy_mean.item()}
    return total_loss, stats
    
