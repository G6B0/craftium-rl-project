"""Pruebas de las pérdidas de PPO con valores calculados a mano; no arrancan Craftium."""
import math

import pytest
import torch

from rl_navigation.actor_critic import ActorCriticAgent
from rl_navigation.config import Config
from rl_navigation.losses import normalize, policy_loss, ppo_loss, value_loss


def test_ratio_one_is_policy_gradient():
    """Si la política no cambió (ratio = 1) la pérdida es -mean(A) y no hay recorte."""
    log_prob = torch.log(torch.tensor([0.2, 0.5, 0.3]))
    advantages = torch.tensor([1.0, -2.0, 4.0])
    loss, stats = policy_loss(log_prob, log_prob, advantages, clip_epsilon=0.2)
    assert loss.item() == pytest.approx(-1.0)
    assert stats["clip_fraction"] == 0.0
    assert stats["approx_kl"] == pytest.approx(0.0, abs=1e-7)


def test_clipping_by_hand():
    """Ejemplo a mano con eps = 0.2 y ratios 1.5, 0.5 y 1.1."""
    old = torch.zeros(3)
    new = torch.log(torch.tensor([1.5, 0.5, 1.1]))
    advantages = torch.tensor([2.0, 2.0, -1.0])
    # min(1.5*2, 1.2*2) = 2.4 ; min(0.5*2, 0.8*2) = 1.0 ; min(1.1*-1, 1.1*-1) = -1.1
    loss, stats = policy_loss(new, old, advantages, clip_epsilon=0.2)
    assert loss.item() == pytest.approx(-(2.4 + 1.0 - 1.1) / 3)
    assert stats["clip_fraction"] == pytest.approx(2 / 3)
    expected_kl = sum((r - 1) - math.log(r) for r in (1.5, 0.5, 1.1)) / 3
    assert stats["approx_kl"] == pytest.approx(expected_kl, rel=1e-5)


def test_clipped_samples_have_no_gradient():
    """Con A > 0 y ratio > 1 + eps el término recortado no empuja más la política."""
    new = torch.log(torch.tensor([1.5, 1.0])).requires_grad_()
    loss, _ = policy_loss(new, torch.zeros(2), torch.tensor([1.0, 1.0]), clip_epsilon=0.2)
    loss.backward()
    assert new.grad[0].item() == 0.0
    assert new.grad[1].item() == pytest.approx(-0.5)


def test_rollout_tensors_get_no_gradient():
    """Las ventajas y log_prob viejos son constantes del rollout."""
    old = torch.zeros(2, requires_grad=True)
    advantages = torch.ones(2, requires_grad=True)
    new = torch.zeros(2, requires_grad=True)
    loss, _ = policy_loss(new, old, advantages, clip_epsilon=0.2)
    loss.backward()
    assert old.grad is None or torch.all(old.grad == 0)
    assert advantages.grad is None or torch.all(advantages.grad == 0)


def test_value_loss_mse():
    """Sin recorte es el error cuadrático medio."""
    loss = value_loss(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 4.0]))
    assert loss.item() == pytest.approx((1 + 4) / 2)


def test_value_loss_clipped_by_hand():
    """Con recorte toma el máximo entre el error sin recortar y el recortado."""
    new, old, returns = torch.tensor([2.0, 0.5]), torch.tensor([1.0, 0.0]), torch.tensor([3.0, 0.0])
    # V_clip = [1.2, 0.2] ; max(1, 3.24) = 3.24 ; max(0.25, 0.04) = 0.25
    loss = value_loss(new, returns, old_value=old, clip_epsilon=0.2)
    assert loss.item() == pytest.approx((3.24 + 0.25) / 2)


def test_normalize():
    """Media 0 y desviación 1 dentro del minibatch."""
    result = normalize(torch.tensor([1.0, 2.0, 3.0, 10.0]))
    assert result.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert result.std().item() == pytest.approx(1.0, abs=1e-4)


def test_ppo_loss_combines_terms():
    """total = L_pi + c_v * L_v - c_e * entropía, con las estadísticas para registrar."""
    torch.manual_seed(0)
    config = Config(hidden_size=16, device="cpu", value_coef=0.5, entropy_coef=0.01)
    agent = ActorCriticAgent((4,), 2, config)
    obs = torch.randn(8, 4)
    actions = torch.randint(0, 2, (8,))
    with torch.no_grad():
        log_probs, _, values = agent.evaluate_actions(obs, actions)
    batch = {"obs": obs, "actions": actions, "log_probs": log_probs, "values": values,
             "advantages": torch.randn(8), "returns": torch.randn(8)}
    total, stats = ppo_loss(agent, batch, config)
    assert {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"} <= set(stats)
    expected = stats["policy_loss"] + 0.5 * stats["value_loss"] - 0.01 * stats["entropy"]
    assert total.item() == pytest.approx(expected, rel=1e-5)
    assert stats["entropy"] == pytest.approx(math.log(2), abs=1e-2)
    total.backward()
    assert all(p.grad is not None for p in agent.parameters())
