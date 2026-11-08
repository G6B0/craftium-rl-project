"""Pruebas del bucle de entrenamiento. Solo CartPole: no necesitan Craftium."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from rl_navigation.config import Config
from rl_navigation.training import RolloutBuffer, _builtin, train


def tiny_config(tmp_path, **overrides):
    config = Config(
        env_id="CartPole-v1", reward_mode="native", seed=7,
        total_steps=256, rollout_steps=32, batch_size=16, epochs=2,
        eval_interval=128, eval_episodes=2, final_eval_episodes=3,
        max_episode_steps=500, torch_threads=1, device="cpu",
        output_dir=str(tmp_path / "run"),
    ).validate()
    return replace(config, **overrides) if overrides else config


# --- Buffer provisorio ---------------------------------------------------- #
def test_minibatches_tienen_mismo_tamano_y_las_claves_de_ppo_loss():
    buf = RolloutBuffer(n_steps=5, n_envs=3, obs_shape=(4,), obs_dtype=np.float32)  # 15 pasos
    adv = np.arange(15, dtype=np.float32).reshape(5, 3)
    ret = adv + 1
    batches = list(buf.minibatches(adv, ret, 4, torch.device("cpu"), np.random.default_rng(0)))
    assert len(batches) == 3  # 15 // 4; el resto (3) se descarta
    for b in batches:
        assert set(b) == {"obs", "actions", "log_probs", "values", "advantages", "returns"}
        assert all(v.shape[0] == 4 for v in b.values())
        assert b["actions"].dtype == torch.long
        assert b["obs"].shape == (4, 4)


def test_minibatches_no_repiten_pasos_dentro_de_una_epoca():
    buf = RolloutBuffer(n_steps=4, n_envs=2, obs_shape=(1,), obs_dtype=np.float32)
    adv = np.arange(8, dtype=np.float32).reshape(4, 2)
    seen = []
    for b in buf.minibatches(adv, adv, 4, torch.device("cpu"), np.random.default_rng(1)):
        seen += b["advantages"].tolist()
    assert sorted(seen) == list(range(8))


def test_batch_mayor_que_el_rollout_usa_todo_el_rollout():
    buf = RolloutBuffer(n_steps=2, n_envs=2, obs_shape=(1,), obs_dtype=np.float32)
    adv = np.zeros((2, 2), dtype=np.float32)
    batches = list(buf.minibatches(adv, adv, 64, torch.device("cpu"), np.random.default_rng(0)))
    assert len(batches) == 1 and batches[0]["obs"].shape[0] == 4


def test_builtin_convierte_numpy_y_nan():
    out = _builtin({"a": np.float32(1.5), "b": np.int64(3), "c": float("nan"), "d": np.bool_(True)})
    assert out == {"a": 1.5, "b": 3, "c": None, "d": True}
    json.dumps(out, allow_nan=False)


# --- Entrenamiento completo en CartPole ----------------------------------- #
def test_train_cartpole_genera_todos_los_archivos(tmp_path):
    config = tiny_config(tmp_path)
    result = train(config, n_envs=2)
    out = tmp_path / "run"

    for name in ("config.yaml", "metrics.jsonl", "evaluation.json",
                 "checkpoint.pt", "train_state.pt", "run_info.json"):
        assert (out / name).exists(), name

    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    train_rows = [r for r in rows if r["kind"] == "train"]
    eval_rows = [r for r in rows if r["kind"] == "evaluation"]
    assert len(train_rows) == 4  # 256 pasos / (32 × 2 entornos)
    assert [r["step"] for r in train_rows] == [64, 128, 192, 256]
    assert len(eval_rows) == 2  # en 128 y en 256
    for r in eval_rows:  # formato que espera rl-analyze
        assert {"kind", "step", "seconds", "success_rate"} <= set(r)
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                "explained_variance", "steps_per_second"):
        assert key in train_rows[0]

    final = json.loads((out / "evaluation.json").read_text())
    assert len(final["episodes"]) == 3
    assert final["success_rate"] == result["success_rate"]


def test_train_con_truncamientos_no_falla(tmp_path):
    # Con 5 pasos por episodio, CartPole se corta por límite (truncated) siempre.
    # Ejercita la ruta de final_observation + V(estado final) + GAE.
    config = tiny_config(tmp_path, max_episode_steps=5)
    train(config, n_envs=2)
    rows = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    train_rows = [r for r in rows if r["kind"] == "train"]
    assert all(r["episodes"] > 0 for r in train_rows)
    assert all(np.isfinite(r["policy_loss"]) and np.isfinite(r["value_loss"]) for r in train_rows)


def test_resume_continua_desde_el_contador_guardado(tmp_path):
    train(tiny_config(tmp_path, total_steps=128), n_envs=2)
    state = torch.load(tmp_path / "run" / "train_state.pt", weights_only=True)
    assert state["step"] == 128

    train(tiny_config(tmp_path, total_steps=256), n_envs=2, resume=True)
    rows = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    steps = [r["step"] for r in rows if r["kind"] == "train"]
    assert steps == [64, 128, 192, 256]  # el segundo run no reinicia el contador


# --- reward_scale ---------------------------------------------------------- #
def test_reward_scale_escala_la_recompensa_de_entrenamiento():
    from rl_navigation.training import make_vector_env
    config = Config(env_id="CartPole-v1").validate()
    for scale, esperado in ((1.0, 1.0), (0.01, 0.01)):
        envs = make_vector_env(config, 2, scale)
        try:
            envs.reset(seed=[0, 1])
            _, rewards, *_ = envs.step(np.array([0, 1]))
            np.testing.assert_allclose(rewards, esperado)
        finally:
            envs.close()


def test_reward_scale_no_cambia_el_retorno_registrado(tmp_path):
    # El retorno de entrenamiento se registra en unidades originales (CartPole: ≥ ~8 por episodio).
    train(tiny_config(tmp_path), n_envs=2, reward_scale=0.01)
    rows = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    returns = [r["mean_train_return"] for r in rows if r["kind"] == "train" and r["mean_train_return"]]
    assert returns and min(returns) > 5
    info = json.loads((tmp_path / "run" / "run_info.json").read_text())
    assert info["reward_scale"] == 0.01