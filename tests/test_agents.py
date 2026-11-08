"""Pruebas de make_agent y de la CLI rl-evaluate en CartPole; no arrancan Craftium."""
import json
import sys
from dataclasses import replace

import pytest
import torch

from rl_navigation import evaluation
from rl_navigation.actor_critic import ActorCriticAgent
from rl_navigation.agents import make_agent
from rl_navigation.config import Config

CARTPOLE = ((4,), 2)


def config(**kwargs):
    return Config(env_id="CartPole-v1", reward_mode="native", hidden_size=16, device="cpu", **kwargs)


def test_make_agent_ppo():
    """algorithm=ppo crea el actor-crítico propio."""
    agent = make_agent(*CARTPOLE, config(algorithm="ppo"))
    assert isinstance(agent, ActorCriticAgent)


def test_make_agent_ppg():
    """algorithm=ppg crea el agente adaptado de CleanRL (solo si ppg.py está en la rama)."""
    ppg = pytest.importorskip("rl_navigation.ppg")
    agent = make_agent(*CARTPOLE, config(algorithm="ppg"))
    assert isinstance(agent, ppg.PPGAgent)


def test_make_agent_rejects_unknown_algorithm():
    cfg = replace(config(), algorithm="a2c")  # replace no valida, a propósito
    with pytest.raises(ValueError, match="a2c"):
        make_agent(*CARTPOLE, cfg)


@pytest.mark.parametrize("algorithm", ["ppo", "ppg"])
def test_rl_evaluate_loads_checkpoint(tmp_path, monkeypatch, algorithm):
    """rl-evaluate reconstruye el agente desde save() y evalúa sin errores."""
    if algorithm == "ppg":
        pytest.importorskip("rl_navigation.ppg")
    torch.manual_seed(0)
    cfg = config(algorithm=algorithm, max_episode_steps=20)
    checkpoint = tmp_path / "checkpoint.pt"
    make_agent(*CARTPOLE, cfg).save(str(checkpoint), step=0)

    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(sys, "argv", ["rl-evaluate", str(checkpoint), "--episodes", "2",
                                      "--output", str(output), "--device", "cpu"])
    evaluation.main()

    result = json.loads(output.read_text(encoding="utf-8"))
    assert len(result["episodes"]) == 2
    assert 0.0 <= result["success_rate"] <= 1.0
