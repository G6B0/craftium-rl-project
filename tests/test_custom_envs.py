"""Entornos propios (custom_envs.py): registro, configuración y archivos Lua.

Las pruebas rápidas no lanzan Craftium. La prueba lenta lanza los dos entornos
(~1 min) y solo corre con RL_NAV_SLOW=1:
    RL_NAV_SLOW=1 PYTHONPATH=src python -m pytest tests/test_custom_envs.py -v
"""
import os

import numpy as np
import pytest

from rl_navigation.config import Config
from rl_navigation.custom_envs import CUSTOM_ENVS, OVERLAY_ROOT, build_env_dir
from rl_navigation.environments import DISTANCE_SCALE

slow = pytest.mark.skipif(os.environ.get("RL_NAV_SLOW") != "1", reason="lanza Craftium; usar RL_NAV_SLOW=1")


@pytest.mark.parametrize("env_id", sorted(CUSTOM_ENVS))
def test_config_accepts_custom_envs_with_room_scale(env_id):
    Config(env_id=env_id, reward_mode="shaped", max_episode_steps=1000).validate()
    assert DISTANCE_SCALE[env_id] == DISTANCE_SCALE["Craftium/Room-v0"]


@pytest.mark.parametrize("env", ["RoomObstaculos", "RoomDistractor"])
def test_experiments_matrix_runs_custom_envs(env):
    from rl_navigation.experiments import matrix

    base = Config(algorithm="ppo", env_id="Craftium/Room-v0", reward_mode="sparse")
    configs = list(matrix(base, "results/test", env, ("sparse", "shaped")))
    assert len(configs) == 6 and len({c.output_dir for c in configs}) == 6
    assert all(c.env_id == f"Craftium/{env}-v0" and c.max_episode_steps == 1000 for c in configs)
    assert [c.seed for c in configs[:2]] == [100, 100]
    for config in configs:
        config.validate()


def test_config_rejects_unknown_env():
    with pytest.raises(ValueError, match="Entorno no soportado"):
        Config(env_id="Craftium/RoomInventado-v0", reward_mode="sparse").validate()


@pytest.mark.parametrize("name", sorted(CUSTOM_ENVS.values()))
def test_lua_keeps_what_goalinfo_and_reward_need(name):
    """GoalInfo exige target_pos y reset_environment; la recompensa nativa y el éxito, el resto."""
    text = (OVERLAY_ROOT / name / "mods" / "craftium_env" / "init.lua").read_text(encoding="utf-8")
    for needed in ("target_pos", "reset_environment = function", "set_reward(-1.0)",
                   "if distance < 5.0 then", "set_termination()", "fixed_map_seed", "reset_termination()"):
        assert needed in text, f"{name}: falta {needed!r}"


def test_build_env_dir_overlays_and_rebuilds_on_change(tmp_path):
    base = tmp_path / "room"
    (base / "mods" / "craftium_env").mkdir(parents=True)
    (base / "mods" / "craftium_env" / "init.lua").write_text("-- room")
    (base / "worlds" / "world").mkdir(parents=True)
    (base / "worlds" / "world" / "world.mt").write_text("gameid = minetest")
    overlay = tmp_path / "overlay" / "mi-entorno" / "mods" / "craftium_env"
    overlay.mkdir(parents=True)
    (overlay / "init.lua").write_text("-- propio v1")

    first = build_env_dir("mi-entorno", base, tmp_path / "overlay", tmp_path / "cache")
    assert (first / "mods" / "craftium_env" / "init.lua").read_text() == "-- propio v1"
    assert (first / "worlds" / "world" / "world.mt").read_text() == "gameid = minetest"
    assert build_env_dir("mi-entorno", base, tmp_path / "overlay", tmp_path / "cache") == first

    (overlay / "init.lua").write_text("-- propio v2")
    second = build_env_dir("mi-entorno", base, tmp_path / "overlay", tmp_path / "cache")
    assert second != first
    assert (second / "mods" / "craftium_env" / "init.lua").read_text() == "-- propio v2"
    assert (base / "mods" / "craftium_env" / "init.lua").read_text() == "-- room"
    assert not [p for p in (tmp_path / "cache").iterdir() if p.name.startswith(".")]

    with pytest.raises(FileNotFoundError):
        build_env_dir("no-existe", base, tmp_path / "overlay", tmp_path / "cache")


@slow
@pytest.mark.parametrize("env_id", sorted(CUSTOM_ENVS))
def test_custom_env_reset_and_random_steps(env_id):
    """reset y 50 pasos al azar; en RoomObstaculos, avanzar recto no cruza el muro."""
    from rl_navigation.environments import make_env

    env = make_env(Config(env_id=env_id, reward_mode="shaped", max_episode_steps=1000))
    try:
        obs, info = env.reset(seed=100)
        assert obs.shape == (12, 64, 64)
        assert "goal_distance" in info
        rng = np.random.default_rng(0)
        for _ in range(50):
            obs, reward, terminated, truncated, info = env.step(int(rng.integers(env.action_space.n)))
            assert np.isfinite(reward) and "goal_distance" in info
            if terminated or truncated:
                env.reset()
        if env_id == "Craftium/RoomObstaculos-v0":
            # Acción 1 = avanzar; al reset el agente mira hacia +z (hacia el objetivo).
            # Tras un soft reset, info["player_pos"] aún es del episodio anterior: la x
            # se toma después de avanzar (avanzar recto no la cambia).
            checked = False
            for _ in range(4):
                env.reset()
                max_z = -np.inf
                for _ in range(150):
                    _, _, terminated, _, info = env.step(1)
                    max_z = max(max_z, info["player_pos"][2])
                    assert not terminated
                x = info["player_pos"][0]
                if -11.2 < x < 2.2:  # frente al muro, lejos de las aberturas
                    assert -11.0 < max_z < -10.4, f"x={x:.1f}: z máx={max_z:.2f} (muro en z -10.5)"
                    checked = True
                    break
            assert checked, "ningún episodio empezó frente al muro"
    finally:
        env.close()
