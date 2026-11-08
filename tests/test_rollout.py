import gymnasium as gym
import numpy as np
import pytest
import torch

from rl_navigation.rollout import EpisodeTracker, RolloutBuffer, collect_rollout


class StubAgent:
    """Agente de prueba con la misma interfaz que ActorCriticAgent."""

    def __init__(self, n_actions=2, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions

    def act(self, obs, deterministic=False):
        n = len(obs)
        actions = self.rng.integers(0, self.n_actions, size=n)
        log_probs = np.full(n, -np.log(self.n_actions), dtype=np.float32)
        return actions, log_probs, self.value(obs)

    def value(self, obs):
        # V(s) devuelve el primer elemento de obs para verificar alineación
        return np.asarray(obs, dtype=np.float32).reshape(len(obs), -1)[:, 0]


def make_vec(n_envs=2, max_steps=500):
    return gym.vector.SyncVectorEnv(
        [lambda: gym.make("CartPole-v1", max_episode_steps=max_steps) for _ in range(n_envs)]
    )


def test_forma_y_tipo_desde_observation_space():
    env = make_vec(3)
    buf = RolloutBuffer.from_env(env, 16)
    assert buf.obs.shape == (16, 3, 4)
    assert buf.obs.dtype == np.float32
    env.close()


def test_buffer_uint8_para_craftium():
    buf = RolloutBuffer(4, 2, (12, 64, 64), np.uint8)
    assert buf.obs.dtype == np.uint8
    assert buf.obs.shape == (4, 2, 12, 64, 64)


def test_alineacion_obs_accion_recompensa():
    env = make_vec(2)
    agent = StubAgent()
    buf = RolloutBuffer.from_env(env, 8)
    obs, _ = env.reset(seed=0)
    first_obs = obs.copy()

    # Replica el rollout con un entorno gemelo para verificar
    twin = make_vec(2)
    t_obs, _ = twin.reset(seed=0)
    next_obs, _ = collect_rollout(env, agent, buf, obs)
    assert np.allclose(buf.obs[0], first_obs)  # s_0 es la obs inicial, no la siguiente
    for t in range(8):
        assert np.allclose(buf.obs[t], t_obs)
        t_next, r, term, trunc, _ = twin.step(buf.actions[t])
        assert np.allclose(buf.rewards[t], r)
        assert np.array_equal(buf.terminated[t], term)
        assert np.allclose(buf.values[t], t_obs[:, 0])  # V(s_t) calculado con s_t
        t_obs = t_next
    assert np.allclose(next_obs, t_obs)
    env.close(), twin.close()


def test_reinicio_a_mitad_de_rollout_y_estadisticas():
    env = make_vec(2)
    agent = StubAgent()
    buf = RolloutBuffer.from_env(env, 64)
    obs, _ = env.reset(seed=1)
    _, stats = collect_rollout(env, agent, buf, obs)
    assert buf.terminated.any()  # CartPole cae antes de 64 pasos
    assert len(stats.returns) == len(stats.lengths) > 0
    assert all(r == l for r, l in zip(stats.returns, stats.lengths))  # +1 de reward por paso
    # después de terminar un episodio, la obs siguiente es la del reinicio (cerca de 0)
    t, e = np.argwhere(buf.terminated)[0]
    if t + 1 < buf.n_steps:
        assert np.abs(buf.obs[t + 1, e]).max() < 0.06
    env.close()


def test_truncated_guarda_valor_de_la_ultima_obs_real():
    env = make_vec(2, max_steps=3)
    agent = StubAgent()
    buf = RolloutBuffer.from_env(env, 6)
    obs, _ = env.reset(seed=0)
    collect_rollout(env, agent, buf, obs)
    assert buf.truncated[2].all() and not buf.terminated[:3].any()
    assert (buf.final_values[2] != 0).any()
    # solo hay final_values donde truncó
    assert (buf.final_values[~buf.truncated] == 0).all()
    # tiene que ser distinto de V(obs de reinicio)
    assert not np.allclose(buf.final_values[2], buf.values[3])
    env.close()


def test_terminated_no_hace_bootstrap():
    env = make_vec(2)
    buf = RolloutBuffer.from_env(env, 64)
    obs, _ = env.reset(seed=2)
    collect_rollout(env, StubAgent(), buf, obs)
    assert (buf.final_values[buf.terminated & ~buf.truncated] == 0).all()
    env.close()


def test_last_value():
    env = make_vec(2)
    buf = RolloutBuffer.from_env(env, 5)
    obs, _ = env.reset(seed=0)
    next_obs, _ = collect_rollout(env, StubAgent(), buf, obs)
    assert np.allclose(buf.last_value, next_obs[:, 0])
    env.close()


def _lleno(n_steps=8, n_envs=2):
    env = make_vec(n_envs)
    buf = RolloutBuffer.from_env(env, n_steps)
    obs, _ = env.reset(seed=0)
    collect_rollout(env, StubAgent(), buf, obs)
    env.close()
    return buf


def test_minibatches_cubren_todas_las_transiciones():
    buf = _lleno(8, 2)  # 16 transiciones
    adv = np.arange(16, dtype=np.float32).reshape(8, 2)
    ret = adv + 100
    batches = list(buf.minibatches(adv, ret, 4, np.random.default_rng(0)))
    assert len(batches) == 4
    seen = torch.cat([b["advantages"] for b in batches]).sort().values
    assert torch.equal(seen, torch.arange(16, dtype=torch.float32))
    for b in batches:
        assert set(b) == {"obs", "actions", "log_probs", "values", "advantages", "returns"}
        assert b["actions"].dtype == torch.long
        assert all(len(v) == 4 for v in b.values())
        assert torch.allclose(b["returns"], b["advantages"] + 100)  # mantiene la fila unida


def test_minibatches_mantienen_la_fila_unida():
    buf = _lleno(8, 2)
    adv = buf.values.copy()  # si advantages == values, tienen que coincidir después de barajar
    for b in buf.minibatches(adv, adv, 4, np.random.default_rng(3)):
        assert torch.allclose(b["advantages"], b["values"])
        assert torch.allclose(b["obs"][:, 0], b["values"])


def test_minibatches_tamano_uniforme_sin_tamano_1():
    buf = _lleno(8, 2)  # 16 transiciones, batch 5 -> 3 batches de 5, sobra 1
    adv = np.zeros((8, 2), np.float32)
    sizes = [len(b["actions"]) for b in buf.minibatches(adv, adv, 5)]
    assert sizes == [5, 5, 5]


def test_minibatches_uint8_se_queda_uint8():
    buf = RolloutBuffer(4, 2, (12, 8, 8), np.uint8)
    for _ in range(4):
        buf.add(np.ones((2, 12, 8, 8), np.uint8), [0, 1], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
                [False, False], [False, False])
    adv = np.zeros((4, 2), np.float32)
    b = next(iter(buf.minibatches(adv, adv, 4)))
    assert b["obs"].dtype == torch.uint8 and b["obs"].shape == (4, 12, 8, 8)


def test_buffer_lleno_y_batch_invalido():
    buf = _lleno(4, 1)
    with pytest.raises(RuntimeError):
        buf.add(np.zeros((1, 4)), [0], [0.0], [0.0], [0.0], [False], [False])
    with pytest.raises(ValueError):
        next(iter(buf.minibatches(np.zeros((4, 1)), np.zeros((4, 1)), 1)))


def test_episode_tracker_entre_rollouts():
    from rl_navigation.rollout import EpisodeStats

    tr = EpisodeTracker(1)
    st = EpisodeStats()
    tr.update(np.array([1.0]), np.array([False]), st)
    tr.update(np.array([1.0]), np.array([True]), st)
    assert st.returns == [2.0] and st.lengths == [2]


def test_make_vector_env_cartpole():
    from rl_navigation.config import Config
    from rl_navigation.rollout import make_vector_env

    env = make_vector_env(Config(max_episode_steps=50), 2)
    try:
        buf = RolloutBuffer.from_env(env, 8)
        obs, _ = env.reset(seed=0)
        _, stats = collect_rollout(env, StubAgent(), buf, obs)
        assert buf.obs.shape == (8, 2, 4)
    finally:
        env.close()


def test_con_el_agente_real_de_gabriel():
    """Se salta si feature/gabriel no está integrada todavía."""
    actor_critic = pytest.importorskip("rl_navigation.actor_critic")
    from rl_navigation.config import Config

    config = Config(batch_size=8, device="cpu")
    agent = actor_critic.ActorCriticAgent((4,), 2, config)
    env = make_vec(2)
    buf = RolloutBuffer.from_env(env, 8)
    obs, _ = env.reset(seed=0)
    collect_rollout(env, agent, buf, obs)
    zeros = np.zeros((8, 2), np.float32)
    batch = next(iter(buf.minibatches(zeros, zeros, 8)))
    losses = pytest.importorskip("rl_navigation.losses")
    total, stats = losses.ppo_loss(agent, batch, config)
    assert torch.isfinite(total)
    env.close()


class ImagenFalsa(gym.Env):
    """Entorno de prueba que simula Craftium: obs (12, 64, 64) uint8, trunca a los 5 pasos."""
    observation_space = gym.spaces.Box(0, 255, (12, 64, 64), np.uint8)
    action_space = gym.spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        self.t += 1
        return self.observation_space.sample(), -1.0, False, self.t >= 5, {}


def test_imagenes_uint8_con_la_cnn_real():
    """Pipeline completo: buffer uint8 -> CNN -> ppo_loss (simula Craftium sin usarlo)."""
    actor_critic = pytest.importorskip("rl_navigation.actor_critic")
    losses = pytest.importorskip("rl_navigation.losses")
    from rl_navigation.config import Config

    config = Config(device="cpu", hidden_size=32)
    env = gym.vector.SyncVectorEnv([ImagenFalsa for _ in range(2)])
    agent = actor_critic.ActorCriticAgent((12, 64, 64), 4, config)
    buf = RolloutBuffer.from_env(env, 8)
    assert buf.obs.dtype == np.uint8
    obs, _ = env.reset(seed=0)
    collect_rollout(env, agent, buf, obs)
    assert buf.truncated.any() and (buf.final_values[buf.truncated] != 0).any()
    zeros = np.zeros((8, 2), np.float32)
    batch = next(iter(buf.minibatches(zeros, zeros, 8)))
    assert batch["obs"].dtype == torch.uint8
    total, _ = losses.ppo_loss(agent, batch, config)
    total.backward()
    assert torch.isfinite(total)
    env.close()
