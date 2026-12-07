"""PPG (Cobbe et al. 2021) ADAPTADO de CleanRL ``cleanrl/ppg_procgen.py``.

ARCHIVO ADAPTADO, NO ESCRITO DESDE CERO: para el informe, todo lo de aquí cuenta
como código de librería adaptado. Lo escrito por el equipo es el resto del
paquete (``training.py`` lo integra; ``gae.py`` y ``losses.py`` no cambian).

Fuente: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppg_procgen.py
Licencia de CleanRL (MIT), conservada aquí como exige:

    MIT License
    Copyright (c) 2019 CleanRL developers
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions: The above copyright
    notice and this permission notice shall be included in all copies or
    substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
    WITHOUT WARRANTY OF ANY KIND.

Copiado SIN cambios: ``layer_init_normed``, ``flatten01``, ``unflatten01``,
``ResidualBlock``, ``ConvSequence`` y la arquitectura de la CNN IMPALA.

Cambios respecto al original:
  1. Entorno: Procgen/gym viejo → ``make_env`` + Gymnasium (lo hace ``training.py``).
  2. Orden de canales: se elimina ``permute(0, 3, 1, 2)``; ``RGBStack`` ya entrega
     canales primero, ``(12, 64, 64)``. La entrada ``uint8`` se divide por 255 dentro.
  3. ``Agent`` → ``PPGNet`` + ``PPGAgent``, con la interfaz que usa el resto del
     proyecto (``act``, ``value``, ``evaluate_actions``, ``policy``, ``critic``,
     ``save``, ``load``), de modo que ``evaluate()`` y ``ppo_loss`` sirven tal cual.
  4. Fase de política: en vez de la pérdida inline de CleanRL se usa ``ppo_loss``
     del equipo. Diferencias: ventajas normalizadas por minibatch (CleanRL, sobre
     el batch completo) y sin recorte de valor (CleanRL: ``clip_vloss=True``).
  5. GAE del equipo (``gae.py``), que distingue ``terminated`` de ``truncated``.
  6. Se quitan ``NormalizeReward`` y el recorte de recompensa: PPO no los usa, y
     ambos algoritmos deben ver la misma recompensa.
  7. Se agrega ``VectorEncoder`` (MLP, escrito por el equipo) para poder probar
     PPG en CartPole sin Craftium. Con imágenes, el encoder sale de
     ``actor_critic.make_encoder`` según ``config.encoder`` (``nature`` por
     defecto, como PPO; ``impala`` usa la CNN de CleanRL de abajo).
  8. El buffer auxiliar guarda las observaciones en su dtype original (``uint8``
     en Craftium) y se valida contra ``config.aux_memory_mib``.
  9. Sin TensorBoard/tyro/wandb; las métricas van a ``metrics.jsonl``.
 10. Sin acumulación de gradiente en la fase auxiliar (``n_aux_grad_accum = 1``).
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from torch import distributions as td
from torch.distributions.categorical import Categorical

from .actor_critic import make_encoder


# --------------------------------------------------------------------------- #
# Copiado de CleanRL (sin cambios)
# --------------------------------------------------------------------------- #
def layer_init_normed(layer, norm_dim, scale=1.0):
    with torch.no_grad():
        layer.weight.data *= scale / layer.weight.norm(dim=norm_dim, p=2, keepdim=True)
        layer.bias *= 0
    return layer


def flatten01(arr):
    return arr.reshape((-1, *arr.shape[2:]))


def unflatten01(arr, targetshape):
    return arr.reshape((*targetshape, *arr.shape[1:]))


# taken from https://github.com/AIcrowd/neurips2020-procgen-starter-kit/blob/142d09586d2272a17f44481a115c4bd817cf6a94/models/impala_cnn_torch.py
class ResidualBlock(nn.Module):
    def __init__(self, channels, scale):
        super().__init__()
        # scale = (1/3**0.5 * 1/2**0.5)**0.5 # For default IMPALA CNN this is the final scale value in the PPG code
        scale = np.sqrt(scale)
        conv0 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv0 = layer_init_normed(conv0, norm_dim=(1, 2, 3), scale=scale)
        conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv1 = layer_init_normed(conv1, norm_dim=(1, 2, 3), scale=scale)

    def forward(self, x):
        inputs = x
        x = nn.functional.relu(x)
        x = self.conv0(x)
        x = nn.functional.relu(x)
        x = self.conv1(x)
        return x + inputs


class ConvSequence(nn.Module):
    def __init__(self, input_shape, out_channels, scale):
        super().__init__()
        self._input_shape = input_shape
        self._out_channels = out_channels
        conv = nn.Conv2d(in_channels=self._input_shape[0], out_channels=self._out_channels, kernel_size=3, padding=1)
        self.conv = layer_init_normed(conv, norm_dim=(1, 2, 3), scale=1.0)
        nblocks = 2  # Set to the number of residual blocks
        scale = scale / np.sqrt(nblocks)
        self.res_block0 = ResidualBlock(self._out_channels, scale=scale)
        self.res_block1 = ResidualBlock(self._out_channels, scale=scale)

    def forward(self, x):
        x = self.conv(x)
        x = nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.res_block0(x)
        x = self.res_block1(x)
        assert x.shape[1:] == self.get_output_shape()
        return x

    def get_output_shape(self):
        _c, h, w = self._input_shape
        return (self._out_channels, (h + 1) // 2, (w + 1) // 2)


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
class ImpalaEncoder(nn.Module):
    """Parte ``network`` del ``Agent`` de CleanRL. Entrada ``(B, C, H, W)``, canales primero."""

    def __init__(self, shape):
        super().__init__()
        shape = tuple(shape)
        conv_seqs = []
        chans = [16, 32, 32]
        scale = 1 / np.sqrt(len(chans))  # Not fully sure about the logic behind this but its used in PPG code
        for out_channels in chans:
            conv_seq = ConvSequence(shape, out_channels, scale=scale)
            shape = conv_seq.get_output_shape()
            conv_seqs.append(conv_seq)

        encodertop = nn.Linear(in_features=shape[0] * shape[1] * shape[2], out_features=256)
        encodertop = layer_init_normed(encodertop, norm_dim=1, scale=1.4)
        conv_seqs += [nn.Flatten(), nn.ReLU(), encodertop, nn.ReLU()]
        self.network = nn.Sequential(*conv_seqs)
        self.output_dim = 256  # CAMBIO: mismo nombre que los encoders de actor_critic.py

    def forward(self, x):
        # CAMBIO: sin permute (ya viene como "bchw"); uint8 → float en [0, 1].
        return self.network(x.float() / 255.0)


class VectorEncoder(nn.Module):
    """MLP para observaciones vectoriales (CartPole). Escrito por el equipo, no de CleanRL."""

    def __init__(self, n_in, hidden):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.output_dim = hidden

    def forward(self, x):
        return self.network(x.float())


class PPGNet(nn.Module):
    """Encoder compartido + actor + crítico (sobre ``hidden.detach()``) + crítico auxiliar."""

    def __init__(self, shape, n_actions, hidden_size, encoder="nature"):
        super().__init__()
        shape = tuple(shape)
        if len(shape) == 3:
            # Misma fábrica que PPO: la red de imágenes es igual en ambos algoritmos.
            self.encoder = make_encoder(shape, hidden_size, encoder)
        elif len(shape) == 1:
            self.encoder = VectorEncoder(shape[0], hidden_size)
        else:
            raise ValueError(f"forma de observación no soportada: {shape}")
        features = self.encoder.output_dim
        self.actor = layer_init_normed(nn.Linear(features, n_actions), norm_dim=1, scale=0.1)
        self.critic = layer_init_normed(nn.Linear(features, 1), norm_dim=1, scale=0.1)
        self.aux_critic = layer_init_normed(nn.Linear(features, 1), norm_dim=1, scale=0.1)

    # Nombres equivalentes a los métodos del Agent de CleanRL.
    def get_pi(self, x):
        return Categorical(logits=self.actor(self.encoder(x)))

    def get_pi_and_value(self, x):
        hidden = self.encoder(x)
        # El crítico no manda gradiente al encoder en la fase de política (idea central de PPG).
        return Categorical(logits=self.actor(hidden)), self.critic(hidden.detach()).squeeze(-1)

    def get_pi_value_and_aux_value(self, x):
        hidden = self.encoder(x)
        return (Categorical(logits=self.actor(hidden)),
                self.critic(hidden.detach()).squeeze(-1),
                self.aux_critic(hidden).squeeze(-1))


# --------------------------------------------------------------------------- #
# Agente con la interfaz del proyecto
# --------------------------------------------------------------------------- #
class PPGAgent:
    """Mismo contrato que ``ActorCriticAgent``: sirve con ``evaluate()`` y ``ppo_loss``.

    ``policy`` y ``critic`` apuntan al MISMO ``nn.Module`` (red compartida), así que
    ``evaluate()`` puede llamar ``.eval()``/``.train()`` sobre ambos sin problema.
    """

    def __init__(self, shape, n_actions, config):
        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.shape, self.n_actions, self.config = tuple(shape), int(n_actions), config
        self.net = PPGNet(self.shape, self.n_actions, config.hidden_size, config.encoder).to(self.device)
        self.policy = self.critic = self.net

    def parameters(self):
        return list(self.net.parameters())

    def _tensor(self, obs):
        return torch.as_tensor(np.asarray(obs), device=self.device)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        x = self._tensor(obs)
        single = x.ndim == len(self.shape)
        if single:
            x = x.unsqueeze(0)
        pi, value = self.net.get_pi_and_value(x)
        action = pi.logits.argmax(-1) if deterministic else pi.sample()
        log_prob = pi.log_prob(action)
        if single:
            return int(action[0]), float(log_prob[0]), float(value[0])
        return action.cpu().numpy(), log_prob.cpu().numpy(), value.cpu().numpy()

    @torch.no_grad()
    def value(self, obs):
        x = self._tensor(obs)
        single = x.ndim == len(self.shape)
        if single:
            x = x.unsqueeze(0)
        value = self.net.get_pi_and_value(x)[1]
        return float(value[0]) if single else value.cpu().numpy()

    def evaluate_actions(self, obs, actions):
        """Con gradientes. ``(log_prob, entropía, valor)``, cada uno ``(B,)``."""
        pi, value = self.net.get_pi_and_value(torch.as_tensor(obs, device=self.device))
        return pi.log_prob(actions), pi.entropy(), value

    def save(self, path, **extra):
        torch.save({"model": self.net.state_dict(), "config": asdict(self.config),
                    "shape": list(self.shape), "n_actions": self.n_actions,
                    "algorithm": "ppg", **extra}, path)

    def load(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(state["model"])


# --------------------------------------------------------------------------- #
# Buffer auxiliar y fase auxiliar
# --------------------------------------------------------------------------- #
def aux_buffer_mib(n_steps, n_envs, n_iterations, obs_shape, obs_dtype):
    rollouts = n_envs * n_iterations
    obs_bytes = n_steps * rollouts * int(np.prod(obs_shape)) * np.dtype(obs_dtype).itemsize
    return (obs_bytes + n_steps * rollouts * 4) / 2**20


def check_aux_memory(config, n_envs, obs_shape, obs_dtype):
    """Falla con un mensaje claro si el buffer auxiliar supera ``aux_memory_mib``."""
    mib = aux_buffer_mib(config.rollout_steps, n_envs, config.aux_interval, obs_shape, obs_dtype)
    if mib > config.aux_memory_mib:
        raise ValueError(
            f"el buffer auxiliar de PPG ocuparía {mib:.0f} MiB y aux_memory_mib es "
            f"{config.aux_memory_mib}. Baja aux_interval, rollout_steps o n_envs (o sube aux_memory_mib)."
        )
    return mib


class AuxBuffer:
    """Guarda las observaciones y retornos de ``aux_interval`` rollouts, SIN aplanar."""

    def __init__(self, n_steps, n_envs, n_iterations, obs_shape, obs_dtype):
        self.n_envs, self.n_iterations, self.stored = n_envs, n_iterations, 0
        rollouts = n_envs * n_iterations
        self.obs = np.zeros((n_steps, rollouts, *obs_shape), dtype=obs_dtype)
        self.returns = np.zeros((n_steps, rollouts), dtype=np.float32)

    def add(self, obs, returns):
        """``obs``: ``(T, n_envs, *obs_shape)``; ``returns``: ``(T, n_envs)``."""
        sl = slice(self.stored * self.n_envs, (self.stored + 1) * self.n_envs)
        self.obs[:, sl] = obs
        self.returns[:, sl] = returns
        self.stored += 1

    @property
    def full(self):
        return self.stored >= self.n_iterations

    def reset(self):
        self.stored = 0


def auxiliary_phase(agent, optimizer, aux, config, rng, rollouts_per_minibatch=None):
    """Fase auxiliar de PPG: destila el valor en el encoder sin cambiar la política.

    Pérdida: ``aux_value_loss + aux_kl_coef · KL(π_vieja ‖ π_nueva) + real_value_loss``.
    ``π_vieja`` se calcula una vez, antes de tocar los pesos. Se muestrean rollouts
    completos (no pasos sueltos), como en CleanRL. Devuelve métricas promedio.
    """
    net, device = agent.net, agent.device
    total_rollouts = aux.obs.shape[1]
    k = max(1, min(rollouts_per_minibatch or aux.n_envs, total_rollouts))
    inds = np.arange(total_rollouts)

    # Política vieja sobre todo el buffer auxiliar (sin gradientes).
    old_logits = np.zeros((aux.obs.shape[0], total_rollouts, agent.n_actions), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, total_rollouts, k):
            sub = inds[start:start + k]
            x = torch.as_tensor(aux.obs[:, sub], device=device)
            logits = net.get_pi(flatten01(x)).logits.cpu().numpy()
            old_logits[:, sub] = unflatten01(logits, x.shape[:2])

    sums = {"aux_kl": 0.0, "aux_value_loss": 0.0, "real_value_loss": 0.0}
    n_updates = 0
    for _ in range(config.aux_epochs):
        rng.shuffle(inds)
        for start in range(0, total_rollouts, k):
            sub = inds[start:start + k]
            x = flatten01(torch.as_tensor(aux.obs[:, sub], device=device))
            returns = flatten01(torch.as_tensor(aux.returns[:, sub], device=device))
            old_pi = Categorical(logits=flatten01(torch.as_tensor(old_logits[:, sub], device=device)))

            new_pi, new_values, new_aux_values = net.get_pi_value_and_aux_value(x)
            kl_loss = td.kl_divergence(old_pi, new_pi).mean()
            real_value_loss = 0.5 * ((new_values - returns) ** 2).mean()
            aux_value_loss = 0.5 * ((new_aux_values - returns) ** 2).mean()
            loss = aux_value_loss + config.aux_kl_coef * kl_loss + real_value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()

            sums["aux_kl"] += float(kl_loss.detach())
            sums["aux_value_loss"] += float(aux_value_loss.detach())
            sums["real_value_loss"] += float(real_value_loss.detach())
            n_updates += 1

    out = {k_: v / max(n_updates, 1) for k_, v in sums.items()}
    out["aux_minibatches"] = n_updates
    return out