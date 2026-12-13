"""Crear entornos y adaptar imágenes, recompensas e información de navegación.

Cadena de wrappers: Craftium -> GoalInfo -> NavigationReward -> RGBStack.
Las coordenadas se utilizan para instrumentación y shaping en ``info``;
las observaciones del agente contienen únicamente imágenes. El acceso a
atributos internos de Craftium depende de la revisión fijada en config.py.
Consultar docs/CODIGO.md para contratos, ejemplos y limitaciones.
"""
from collections import deque
import json
from pathlib import Path
import socket
import struct
import subprocess
import warnings

import gymnasium as gym
import numpy as np

from .custom_envs import CUSTOM_ENVS, register_custom_envs
from .simulator_process import prepare_simulator_process


# Escala del potencial de shaping por entorno: diagonal horizontal de referencia, fija
# (no se estima por episodio). Sus claves son los entornos de Craftium que acepta Config.
# Los entornos propios (custom_envs.py) son Room modificado y usan la escala de Room.
ROOM_SCALE = float(np.hypot(18, 24))
DISTANCE_SCALE = {
    "Craftium/SmallRoom-v0": float(np.hypot(10, 10)),
    "Craftium/Room-v0": ROOM_SCALE,
    **{env_id: ROOM_SCALE for env_id in CUSTOM_ENVS},
}


# Se agrega SOLO a la copia privada que Craftium crea para una ejecución.
# target_pos pertenece al mod oficial de las dos habitaciones de la revisión fijada.
GOAL_INSTRUMENTATION = r'''
-- rl-navigation: instrumentacion de reset; no modifica el motor de Craftium.
local rl_original_reset = reset_environment
reset_environment = function(...)
    rl_original_reset(...)
    local player = minetest.get_connected_players()[1]
    player:set_look_horizontal(0)
    player:set_look_vertical(0)
    local velocity = player:get_velocity()
    player:add_velocity({x=-velocity.x, y=-velocity.y, z=-velocity.z})
    assert(target_pos ~= nil, "rl-navigation: target_pos ausente")
    local data = minetest.write_json({x=target_pos.x, z=target_pos.z})
    assert(minetest.safe_file_write(minetest.get_worldpath() .. "/rl_goal.json", data))
end
'''


class GoalInfo(gym.Wrapper):
    """Añadir distancia horizontal y éxito a las habitaciones SmallRoom y Room.

Instrumenta el mod Lua de la copia privada de cada ejecución. No modifica
el repositorio original de Craftium ni los archivos sincronizados sources/.
También limita esperas de comunicación y cierre del proceso del simulador.
"""

    def __init__(self, env):
        """Preparar el canal, el cierre y el archivo Lua antes del primer reset.

        Args:
            env: Entorno Craftium con mt, mt_chann y mod de habitación compatibles.
        Raises:
            RuntimeError: El mod no contiene las referencias esperadas.
        """
        super().__init__(env)
        raw = env.unwrapped
        original_receive = raw.mt_chann.receive

        def receive_with_deadline():
            """Aplicar un plazo de recepción de 30 s sin cerrar el socket original.

            SO_RCVTIMEO limita cada recepción del sistema operativo; no es un
            plazo total de 30 s para toda una llamada compleja a env.step().
            El empaquetado del timeval está pensado para Linux de 64 bits.
            """
            # El módulo C upstream hace recv bloqueante sin plazo por defecto.
            # SO_RCVTIMEO también cubre paquetes incompletos, no solo el primer byte.
            channel_socket = socket.socket(fileno=raw.mt_chann.connfd)
            try:
                channel_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("ll", 30, 0))
            finally:
                channel_socket.detach()
            return original_receive()

        raw.mt_chann.receive = receive_with_deadline

        def bounded_wait_close():
            """Esperar 5 s; después intentar terminate y finalmente kill.

            Cada nueva espera tiene su propio plazo de 5 s. Solo se actúa
            sobre el proceso de esta instancia de Craftium.
            """
            if raw.mt.proc is not None:
                try:
                    raw.mt.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    raw.mt.proc.terminate()
                    try:
                        raw.mt.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        raw.mt.proc.kill()
                        raw.mt.proc.wait(timeout=5)

        raw.mt.wait_close = bounded_wait_close
        run_dir = Path(raw.mt.run_dir)
        mod = run_dir / "mods/craftium_env/init.lua"
        text = mod.read_text(encoding="utf-8")
        if "target_pos" not in text or "reset_environment" not in text:
            raise RuntimeError("Mod incompatible; comprobar la revisión de Craftium")
        mod.write_text(text + GOAL_INSTRUMENTATION, encoding="utf-8")
        self.goal_path = run_dir / "worlds" / raw.mt.config.get("world_name", "world") / "rl_goal.json"

    def annotate(self, info, success=False):
        """Copiar info y añadir goal_distance (plano x/z) e is_success.

        Requiere player_pos con tres coordenadas y un reset previo que haya
        cargado self.goal. La distancia euclídea no considera obstáculos.
        """
        position = np.asarray(info["player_pos"], dtype=float)
        distance = float(np.linalg.norm(position[[0, 2]] - self.goal))
        return {**info, "goal_distance": distance, "is_success": bool(success)}

    def reset(self, *, seed=None, options=None):
        """Reiniciar, leer rl_goal.json y devolver (observación, info ampliado).

        Una seed explícita fuerza un reinicio completo del proceso porque
        el soft reset de la revisión instalada no reaplica esa semilla.
        Sin seed se conserva el mecanismo de soft reset del entorno.
        """
        raw = self.env.unwrapped
        # Craftium ignora seed al hacer soft reset: un seed explícito requiere
        # reiniciar el proceso. Sin seed mantenemos la secuencia Lua del episodio.
        soft = raw.soft_reset
        try:
            if seed is not None:
                raw.soft_reset = False
            obs, info = self.env.reset(seed=seed, options=options)
        finally:
            raw.soft_reset = soft
        goal = json.loads(self.goal_path.read_text(encoding="utf-8"))
        self.goal = np.array([goal["x"], goal["z"]], dtype=float)
        return obs, self.annotate(info)

    def step(self, action):
        """Ejecutar una acción y conservar la tupla de cinco valores de Gymnasium.

        Se interpreta terminated como éxito solo en estas habitaciones;
        esa equivalencia no es válida automáticamente para otros entornos.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self.annotate(info, terminated)

    def close(self):
        """Cerrar el simulador; limpiar el proceso si el canal ya se desconectó.

        Solo intercepta ConnectionError. Otros errores de limpieza todavía
        pueden propagarse. Los registros de la ejecución se conservan.
        """
        try:
            self.env.close()
        except ConnectionError as exc:
            # Un simulador caído no debe ocultar el error original al limpiar.
            mt = self.env.unwrapped.mt
            if mt.proc is not None and mt.proc.poll() is None:
                mt.proc.terminate()
                try:
                    mt.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    mt.proc.kill()
                    mt.proc.wait(timeout=5)
            mt.close_pipes()
            warnings.warn(f"Craftium ya desconectado; conservar registros en {mt.run_dir}: {exc}")


class NavigationReward(gym.Wrapper):
    """Elegir recompensa nativa, escasa o basada en potencial de distancia.

    Phi = -distancia/escala; shaping = gamma * Phi(siguiente) - Phi(actual).
    El potencial siguiente es cero al terminar, pero se conserva al truncar.
    No agrega bonificaciones independientes por mirar o moverse.
    """

    def __init__(self, env, mode, gamma, distance_scale):
        """Guardar modo, descuento y escala fija positiva del potencial.

        env debe aportar goal_distance e is_success. La configuración debe
        asegurar que gamma coincide con el descuento del futuro algoritmo.
        """
        super().__init__(env)
        if mode not in {"native", "sparse", "shaped"} or distance_scale <= 0:
            raise ValueError("Configuración de recompensa inválida")
        self.mode, self.gamma, self.scale = mode, gamma, distance_scale
        self.previous_potential = None

    def potential(self, info):
        """Devolver el potencial normalizado; rechazar distancias no finitas."""
        value = -float(info["goal_distance"]) / self.scale
        if not np.isfinite(value):
            raise ValueError("Distancia no finita")
        return value

    def reset(self, **kwargs):
        """Inicializar el potencial del nuevo episodio sin alterar la observación."""
        obs, info = self.env.reset(**kwargs)
        self.previous_potential = self.potential(info)
        return obs, info

    def step(self, action):
        """Calcular recompensa y registrar sus tres componentes en info.

        reward_native conserva la recompensa original; reward_base es 1 por
        éxito y 0 en otro caso; reward_shaping es el bonus del modo shaped.
        En modo native se devuelve reward_native, no reward_base.
        Raises:
            RuntimeError: Se llamó step antes del primer reset.
        """
        if self.previous_potential is None:
            raise RuntimeError("Llamar reset antes de step")
        obs, native, terminated, truncated, info = self.env.step(action)
        base = float(info["is_success"])
        # Truncar NO equivale a llegar a un estado terminal absorbente.
        next_phi = 0.0 if terminated else self.potential(info)
        bonus = self.gamma * next_phi - self.previous_potential if self.mode == "shaped" else 0.0
        reward = float(native) if self.mode == "native" else base + bonus
        self.previous_potential = next_phi
        info = {**info, "reward_native": float(native), "reward_base": base,
                "reward_shaping": bonus}
        return obs, reward, terminated, truncated, info


class RGBStack(gym.Wrapper):
    """Apilar imágenes uint8 y convertir HWC a canales/alto/ancho (CHW).

    Con cuatro imágenes RGB de 64x64, la salida tiene forma (12, 64, 64).
    No normaliza a [0, 1]; esa decisión corresponde al futuro agente.
    """

    def __init__(self, env, frames):
        """Crear historial de longitud frames y describir el nuevo observation_space."""
        super().__init__(env)
        self.frames = deque(maxlen=frames)
        h, w, channels = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (channels * frames, h, w), np.uint8)

    def observation(self):
        """Concatenar del frame más antiguo al nuevo y devolver una copia en CHW."""
        return np.concatenate(tuple(self.frames), axis=2).transpose(2, 0, 1).copy()

    def reset(self, **kwargs):
        """Borrar el historial y repetir la primera imagen en todas las posiciones."""
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.frames.maxlen):
            self.frames.append(obs.copy())
        return self.observation(), info

    def step(self, action):
        """Añadir la imagen siguiente y conservar recompensa, finales e info."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs.copy())
        return self.observation(), reward, terminated, truncated, info


class HighResRender(gym.ObservationWrapper):
    """Renderizar en alta resolución para videos sin cambiar lo que ve el agente.

    Luanti dibuja a render_size x render_size; la observación se reduce a
    obs_size x obs_size tomando un píxel de cada bloque (muestreo puntual, como
    al dibujar a obs_size). El desplazamiento factor // 2 - 1 (3 en bloques de
    8) fue el más parecido al render nativo de 64x64 en suelo y muro (error
    medio 2.6/255 en el primer cuadro, frente a 3.6 con el centro y >6 con
    promedios). render() devuelve el cuadro completo. Solo para visualización:
    el entrenamiento usa el tamaño nativo, y el agente no ve exactamente lo
    mismo ni avanza exactamente igual (dtime de Luanti) que a 64x64.
    """

    def __init__(self, env, obs_size):
        """Guardar el factor de reducción; render_size debe ser múltiplo de obs_size."""
        super().__init__(env)
        h, w, channels = env.observation_space.shape
        if h != w or h % obs_size:
            raise ValueError(f"Render {w}x{h} no es múltiplo de {obs_size}")
        self.factor = h // obs_size
        self.observation_space = gym.spaces.Box(0, 255, (obs_size, obs_size, channels), np.uint8)
        self.full_frame = None

    def observation(self, obs):
        """Guardar el cuadro completo y devolver la versión reducida."""
        self.full_frame = obs
        offset = max(self.factor // 2 - 1, 0)
        return np.ascontiguousarray(obs[offset::self.factor, offset::self.factor])

    def render(self):
        """Cuadro completo del último paso (render_mode='rgb_array')."""
        return self.full_frame


def make_env(config, render_mode=None, render_size=None):
    """Construir CartPole o una habitación instrumentada de Craftium.

    Args:
        config: Config con entorno, recompensa, horizonte, descuento y frames.
        render_mode: None, 'human' o 'rgb_array', según soporte del entorno.
        render_size: solo para videos. Si se da (p. ej. 512), Luanti dibuja a
            ese tamaño y el agente sigue recibiendo la imagen del tamaño nativo
            (64x64); el giro por acción se compensa para que sea el mismo ángulo.
    Returns:
        Entorno Gymnasium. Quien lo crea debe llamar close() en un finally.
    Notes:
        CartPole se devuelve sin wrappers visuales ni shaping. Craftium usa
        frameskip=1 y modo síncrono. El puerto UDP se obtiene del sistema y
        se libera antes de arrancar Luanti: reduce colisiones, pero queda
        una ventana de carrera entre reserva y uso. No garantiza exclusión.
        En Linux, Luanti arranca con el parche de reloj (pausas largas entre
        steps) y, en WSL2, con render por GPU; ver simulator_process.py.
    """
    if config.env_id == "CartPole-v1":
        return gym.make(config.env_id, render_mode=render_mode, max_episode_steps=config.max_episode_steps)
    import craftium  # noqa: F401; registra los entornos únicamente cuando se necesitan.
    register_custom_envs()  # RoomObstaculos y RoomDistractor, copiando el registro de Room
    # El puerto no debe depender de la semilla experimental: dos ejecuciones
    # con el mismo seed no pueden compartir el puerto UDP de Luanti.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        mt_port = reservation.getsockname()[1]
    native = gym.spec(config.env_id).kwargs["obs_width"]
    size = dict(obs_width=render_size, obs_height=render_size) if render_size else {}
    env = gym.make(config.env_id, render_mode=render_mode, frameskip=1,
                   max_timesteps=config.max_episode_steps, sync_mode=True,
                   offscreen_sdl=config.offscreen, minetest_conf={}, mt_port=mt_port, **size)
    try:
        # Antes del primer reset: el proceso Luanti se lanza al reiniciar.
        prepare_simulator_process(env)
        if render_size:
            # Craftium pasa el giro a píxeles con el ancho de la imagen (int(mouse * ancho // 2))
            # y Luanti gira un ángulo fijo por píxel: se reduce mouse_mov en la misma proporción.
            actions = env
            while not hasattr(actions, "mouse_mov"):
                actions = actions.env
            actions.mouse_mov *= native / render_size
            env = HighResRender(env, native)
        env = GoalInfo(env)
        env = NavigationReward(env, config.reward_mode, config.gamma, DISTANCE_SCALE[config.env_id])
        return RGBStack(env, config.stack_frames)
    except Exception:
        env.close()
        raise
