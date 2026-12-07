"""Pruebas unitarias con entorno sintético; no arrancan Craftium ni validan aprendizaje."""
import gymnasium as gym
import numpy as np
import pytest

from rl_navigation.environments import NavigationReward, RGBStack
from rl_navigation.config import Config
from rl_navigation.experiments import matrix


class NavigationFixture(gym.Env):
    """Simular una transición de distancia 10 a 5 y una imagen de ceros a unos."""
    observation_space = gym.spaces.Box(0, 255, (64, 64, 3), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, terminal=False, truncated=False):
        """Elegir los indicadores de fin que devolverá cada paso."""
        self.terminal, self.truncated = terminal, truncated

    def reset(self, *, seed=None, options=None):
        """Inicializar Gymnasium y devolver imagen negra y distancia diez."""
        super().reset(seed=seed)
        return np.zeros((64, 64, 3), np.uint8), {"goal_distance": 10., "is_success": False}

    def step(self, action):
        """Devolver una transición fija; action se ignora en esta fixture."""
        return np.ones((64, 64, 3), np.uint8), -1., self.terminal, self.truncated, {
            "goal_distance": 5., "is_success": self.terminal}


@pytest.mark.parametrize("terminal,truncated,expected", [
    (False, False, 0.55), (True, False, 2.0), (False, True, 0.55)])
def test_potential_reward(terminal, truncated, expected):
    """Comparar shaping con valores manuales para continuación, término y corte."""
    env = NavigationReward(NavigationFixture(terminal, truncated), "shaped", 0.9, 10)
    env.reset()
    _, reward, _, _, info = env.step(0)
    assert reward == pytest.approx(expected)
    assert info["reward_base"] == float(terminal)
    assert reward == pytest.approx(info["reward_base"] + info["reward_shaping"])


def test_sparse_has_no_bonus_and_only_rewards_success():
    """Verificar recompensa cero en un truncamiento sin éxito."""
    env = NavigationReward(NavigationFixture(False, True), "sparse", 0.9, 10)
    env.reset()
    _, reward, _, _, info = env.step(0)
    assert reward == 0
    assert info["reward_shaping"] == 0


def test_stack_resets_history_and_coordinates_never_enter_observation():
    """Verificar orden/historial de imágenes y que la distancia permanezca en info."""
    env = RGBStack(NavigationReward(NavigationFixture(), "shaped", 0.9, 10), 4)
    obs, info = env.reset()
    assert obs.shape == (12, 64, 64)
    assert "goal_distance" in info
    obs, *_ = env.step(0)
    assert np.all(obs[-3:] == 1) and np.all(obs[:-3] == 0)
    obs, _ = env.reset()
    assert np.all(obs == 0)


def test_factorial_matrix_and_seed_separation():
    """Verificar las 9 corridas de Room por algoritmo, su orden y rutas únicas."""
    base = Config(algorithm="ppg", env_id="Craftium/Room-v0", reward_mode="sparse")
    configs = list(matrix(base, "results/test"))
    assert len(configs) == 9
    assert len({c.output_dir for c in configs}) == 9
    assert all(c.algorithm == "ppg" and c.max_episode_steps == 1000 for c in configs)
    assert [c.seed for c in configs[:3]] == [100, 100, 100]
    assert {c.reward_mode for c in configs[:3]} == {"native", "sparse", "shaped"}
    assert all(c.reward_mode != "native" for c in configs[3:7])
    assert all(c.reward_mode == "native" for c in configs[7:])
    for config in configs:
        config.validate()
        assert config.seed < config.eval_seed < config.final_eval_seed


def test_bad_config_rejected():
    """Rechazar gamma fuera de rango y seed de entrenamiento en rango reservado."""
    with pytest.raises(ValueError):
        Config(gamma=1.1).validate()
    with pytest.raises(ValueError):
        Config(seed=1_000_000).validate()
