"""Pruebas del actor-crítico: formas, contrato de act() y checkpoints; no arrancan Craftium."""
import math

import numpy as np
import pytest
import torch
from torch import nn

from rl_navigation.actor_critic import ActorCriticAgent, layer_init
from rl_navigation.config import Config

CARTPOLE = ((4,), 2)
CRAFTIUM = ((12, 64, 64), 4)


def make(shape, n_actions, hidden_size=32):
    torch.manual_seed(0)
    return ActorCriticAgent(shape, n_actions, Config(hidden_size=hidden_size, device="cpu"))


def observations(shape, batch=None, rng=np.random.default_rng(0)):
    size = shape if batch is None else (batch, *shape)
    if len(shape) == 3:
        return rng.integers(0, 256, size, dtype=np.uint8)
    return rng.standard_normal(size).astype(np.float32)


def test_layer_init_orthogonal_and_bias():
    """La matriz de pesos queda ortogonal con la ganancia pedida y el sesgo constante."""
    layer = layer_init(nn.Linear(8, 8), std=2.0, bias=0.5)
    weight = layer.weight.detach()
    assert torch.allclose(weight @ weight.T, 4.0 * torch.eye(8), atol=1e-4)
    assert torch.all(layer.bias == 0.5)


@pytest.mark.parametrize("shape,n_actions", [CARTPOLE, CRAFTIUM])
def test_act_single_observation(shape, n_actions):
    """Una observación devuelve tipos simples, como espera evaluation.evaluate()."""
    agent = make(shape, n_actions)
    action, log_prob, value = agent.act(observations(shape))
    assert isinstance(action, int) and 0 <= action < n_actions
    assert isinstance(log_prob, float) and log_prob <= 0
    assert isinstance(value, float)


@pytest.mark.parametrize("shape,n_actions", [CARTPOLE, CRAFTIUM])
def test_act_batch(shape, n_actions):
    """Un batch de entornos devuelve tres arreglos (B,)."""
    agent = make(shape, n_actions)
    actions, log_probs, values = agent.act(observations(shape, batch=5))
    for array in (actions, log_probs, values):
        assert isinstance(array, np.ndarray) and array.shape == (5,)
    assert np.all((0 <= actions) & (actions < n_actions))


def test_act_has_no_gradients():
    """act() es de inferencia: sus salidas no deben conectar con el grafo."""
    agent = make(*CARTPOLE)
    obs = observations(CARTPOLE[0], batch=3)
    agent.act(obs)
    assert all(p.grad is None for p in agent.parameters())


def test_deterministic_is_argmax():
    """deterministic=True elige la acción con mayor logit."""
    agent = make(*CARTPOLE)
    obs = observations(CARTPOLE[0], batch=16)
    actions, _, _ = agent.act(obs, deterministic=True)
    logits = agent.policy(torch.as_tensor(obs))
    assert np.array_equal(actions, logits.argmax(dim=-1).numpy())


def test_initial_policy_is_near_uniform():
    """Con la cabeza en std=0.01 la entropía inicial es casi log(n_actions)."""
    agent = make(*CRAFTIUM)
    obs, _ = agent.to_tensor(observations(CRAFTIUM[0], batch=8))
    _, entropy, _ = agent.evaluate_actions(obs, torch.zeros(8, dtype=torch.long))
    assert torch.allclose(entropy, torch.full((8,), math.log(4)), atol=1e-2)


@pytest.mark.parametrize("shape,n_actions", [CARTPOLE, CRAFTIUM])
def test_evaluate_actions_matches_act(shape, n_actions):
    """evaluate_actions() reproduce log_prob y valor de act() para las mismas acciones."""
    agent = make(shape, n_actions)
    raw = observations(shape, batch=6)
    actions, log_probs, values = agent.act(raw)
    obs, _ = agent.to_tensor(raw)
    new_log_probs, entropy, new_values = agent.evaluate_actions(obs, torch.as_tensor(actions))
    assert new_log_probs.shape == entropy.shape == new_values.shape == (6,)
    assert np.allclose(new_log_probs.detach().numpy(), log_probs, atol=1e-5)
    assert np.allclose(new_values.detach().numpy(), values, atol=1e-5)
    assert new_log_probs.requires_grad and new_values.requires_grad


def test_policy_and_critic_do_not_share_parameters():
    """La pérdida de la política no debe mover el crítico, ni al revés."""
    agent = make(*CARTPOLE)
    obs, _ = agent.to_tensor(observations(CARTPOLE[0], batch=4))
    log_probs, _, values = agent.evaluate_actions(obs, torch.zeros(4, dtype=torch.long))
    log_probs.sum().backward()
    assert all(p.grad is None for p in agent.critic.parameters())
    assert any(p.grad is not None for p in agent.policy.parameters())
    values.sum().backward()
    assert any(p.grad is not None for p in agent.critic.parameters())


def test_value_matches_act():
    """value() coincide con el valor de act(); lo usa GAE para la última observación."""
    agent = make(*CARTPOLE)
    obs = observations(CARTPOLE[0])
    _, _, value = agent.act(obs)
    assert isinstance(agent.value(obs), float)
    assert agent.value(obs) == pytest.approx(value, abs=1e-6)
    assert agent.value(observations(CARTPOLE[0], batch=3)).shape == (3,)


def test_save_load_roundtrip(tmp_path):
    """Un checkpoint de save() trae las claves de evaluation.main y los mismos pesos."""
    agent = make(*CARTPOLE)
    path = tmp_path / "agent.pt"
    agent.save(path, step=123)
    state = torch.load(path, weights_only=True)
    assert {"config", "shape", "n_actions", "step"} <= set(state)
    other = make(*CARTPOLE)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(1.0)
    other.load(path)
    obs = observations(CARTPOLE[0], batch=4)
    assert np.allclose(agent.value(obs), other.value(obs))
    assert np.array_equal(agent.act(obs, deterministic=True)[0], other.act(obs, deterministic=True)[0])
