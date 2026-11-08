"""Pruebas de PPG. Sin Craftium: imágenes sintéticas (12, 64, 64) y CartPole."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from rl_navigation.config import Config
from rl_navigation.ppg import (
    AuxBuffer, PPGAgent, aux_buffer_mib, auxiliary_phase, check_aux_memory,
)
from rl_navigation.training import train

IMG = (12, 64, 64)


def cfg(tmp_path=None, **kw):
    base = dict(env_id="CartPole-v1", algorithm="ppg", seed=3, device="cpu", torch_threads=1,
                total_steps=160, rollout_steps=16, batch_size=16, epochs=1, aux_interval=2,
                aux_epochs=1, eval_interval=10_000, eval_episodes=2, final_eval_episodes=2,
                output_dir=str(tmp_path / "run") if tmp_path else "unused")
    base.update(kw)
    return Config(**base).validate()


def image_batch(n):
    return np.random.default_rng(0).integers(0, 256, size=(n, *IMG), dtype=np.uint8)


# --- Agente --------------------------------------------------------------- #
def test_agente_imagen_act_value_evaluate_actions():
    agent = PPGAgent(IMG, 4, cfg())
    obs = image_batch(3)

    a, lp, v = agent.act(obs)
    assert a.shape == lp.shape == v.shape == (3,) and a.dtype.kind == "i"
    assert agent.value(obs).shape == (3,)

    a1, lp1, v1 = agent.act(obs[0], deterministic=True)  # una sola observación
    assert isinstance(a1, int) and isinstance(lp1, float) and isinstance(v1, float)

    logp, ent, val = agent.evaluate_actions(torch.as_tensor(obs), torch.as_tensor(a))
    assert logp.shape == ent.shape == val.shape == (3,)
    # coherente con lo que devolvió act()
    np.testing.assert_allclose(logp.detach().numpy(), lp, atol=1e-5)
    np.testing.assert_allclose(val.detach().numpy(), v, atol=1e-5)


def test_agente_vector_para_cartpole():
    agent = PPGAgent((4,), 2, cfg())
    a, lp, v = agent.act(np.zeros((5, 4), dtype=np.float32))
    assert a.shape == (5,)


def test_policy_y_critic_son_nn_module_para_evaluate():
    agent = PPGAgent((4,), 2, cfg())
    assert isinstance(agent.policy, torch.nn.Module) and isinstance(agent.critic, torch.nn.Module)
    agent.policy.eval(); agent.critic.eval()
    assert agent.policy.training is False
    agent.policy.train(True); agent.critic.train(True)


def test_el_critico_no_manda_gradiente_al_encoder_pero_el_aux_si():
    agent = PPGAgent((4,), 2, cfg())
    x = torch.randn(8, 4)

    agent.net.zero_grad(set_to_none=True)
    _, _, value = agent.evaluate_actions(x, torch.zeros(8, dtype=torch.long))
    value.sum().backward()
    assert all(p.grad is None for p in agent.net.encoder.parameters())
    assert agent.net.critic.weight.grad is not None

    agent.net.zero_grad(set_to_none=True)
    agent.net.get_pi_value_and_aux_value(x)[2].sum().backward()
    assert any(p.grad is not None for p in agent.net.encoder.parameters())


def test_save_load_ida_y_vuelta(tmp_path):
    config = cfg()
    a = PPGAgent(IMG, 4, config)
    path = tmp_path / "ppg.pt"
    a.save(str(path), step=123)

    state = torch.load(path, weights_only=True)  # el mismo modo que usa rl-evaluate
    assert {"config", "shape", "n_actions"} <= set(state) and state["step"] == 123
    assert Config(**state["config"]).algorithm == "ppg"

    b = PPGAgent(tuple(state["shape"]), state["n_actions"], config)
    b.load(str(path))
    obs = image_batch(2)
    np.testing.assert_allclose(a.value(obs), b.value(obs), atol=1e-6)


# --- Fase auxiliar -------------------------------------------------------- #
def _aux_data(agent, n_steps=8, n_envs=2, n_iter=2):
    aux = AuxBuffer(n_steps, n_envs, n_iter, (4,), np.float32)
    rng = np.random.default_rng(1)
    for _ in range(n_iter):
        aux.add(rng.normal(size=(n_steps, n_envs, 4)).astype(np.float32),
                rng.normal(size=(n_steps, n_envs)).astype(np.float32))
    return aux


def test_aux_buffer_llena_y_se_reinicia():
    aux = AuxBuffer(4, 2, 3, (4,), np.float32)
    assert aux.obs.shape == (4, 6, 4) and not aux.full
    for _ in range(3):
        aux.add(np.ones((4, 2, 4), np.float32), np.ones((4, 2), np.float32))
    assert aux.full
    assert aux.obs[:, 4:].min() == 1  # el último iterador cayó en las columnas 4-5
    aux.reset()
    assert not aux.full


def test_fase_auxiliar_cambia_pesos_y_da_metricas_finitas():
    config = cfg(aux_epochs=2)
    agent = PPGAgent((4,), 2, config)
    aux = _aux_data(agent)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in agent.parameters()]

    stats = auxiliary_phase(agent, opt, aux, config, np.random.default_rng(0))

    assert all(np.isfinite(v) for v in stats.values())
    assert stats["aux_kl"] >= 0 and stats["aux_minibatches"] == 2 * 2  # 2 épocas × (4 rollouts / 2)
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.parameters()))


def test_fase_auxiliar_con_kl_enorme_casi_no_mueve_la_politica():
    config = cfg(aux_kl_coef=1e4)
    agent = PPGAgent((4,), 2, config)
    aux = _aux_data(agent)
    x = torch.as_tensor(aux.obs[:, :2].reshape(-1, 4))
    with torch.no_grad():
        antes = agent.net.get_pi(x).probs.clone()
    opt = torch.optim.SGD(agent.parameters(), lr=1e-3)
    auxiliary_phase(agent, opt, aux, config, np.random.default_rng(0))
    with torch.no_grad():
        despues = agent.net.get_pi(x).probs
    assert (antes - despues).abs().max() < 0.05


def test_memoria_del_buffer_auxiliar_coincide_con_el_documento():
    # 4 entornos, 256 pasos, 32 iteraciones, 12×64×64 uint8 ≈ 1,5 GiB
    assert aux_buffer_mib(256, 4, 32, IMG, np.uint8) / 1024 == pytest.approx(1.5, abs=0.01)
    with pytest.raises(ValueError, match="aux_memory_mib"):
        check_aux_memory(cfg(rollout_steps=256, aux_interval=32, aux_memory_mib=1024), 4, IMG, np.uint8)
    assert check_aux_memory(cfg(rollout_steps=256, aux_interval=8, aux_memory_mib=1024), 4, IMG, np.uint8) < 1024


# --- Entrenamiento completo ----------------------------------------------- #
def test_train_ppg_en_cartpole_registra_fases_auxiliares(tmp_path):
    config = cfg(tmp_path)  # 160 pasos / (16 × 2 entornos) = 5 actualizaciones → fases aux tras la 2.ª y la 4.ª
    train(config, n_envs=2)
    out = tmp_path / "run"
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    aux_rows = [r for r in rows if r["kind"] == "aux"]
    assert [r["update"] for r in aux_rows] == [2, 4]
    assert all(np.isfinite(r["aux_kl"]) for r in aux_rows)
    assert (out / "evaluation.json").exists() and (out / "checkpoint.pt").exists()
    state = torch.load(out / "checkpoint.pt", weights_only=True)
    assert state["algorithm"] == "ppg"
    assert all(r["aux_minibatches"] == 2 for r in aux_rows)  # 0 → 2 rollouts (n_envs) por minibatch


def test_train_usa_aux_rollouts_per_minibatch(tmp_path):
    config = cfg(tmp_path, aux_rollouts_per_minibatch=1)  # 4 rollouts por fase → 4 minibatches
    train(config, n_envs=2)
    rows = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [r["aux_minibatches"] for r in rows if r["kind"] == "aux"] == [4, 4]


def test_aux_rollouts_per_minibatch_negativo_falla():
    with pytest.raises(ValueError, match="aux_rollouts_per_minibatch"):
        cfg(aux_rollouts_per_minibatch=-1)