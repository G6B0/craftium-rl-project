"""Visor y controles de terminal sin bloquear el simulador; no hay aprendizaje.

Por defecto se ejecuta 0 entre comandos; --step-mode espera una acción explícita.
El motor pertenece a un proceso separado de la ventana gráfica.
"""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty, Full
import select
import signal
import sys
import time
import traceback

from .config import Config
from .environments import make_env


def _environment_worker(config, commands, frames, events, stop, fps, step_mode=False):
    """Avanzar continuamente, aplicar cada comando una vez y publicar frames.

    Los frames se descartan si el consumidor es lento; los eventos de control
    no se descartan. El entorno pertenece exclusivamente a este proceso.
    En step_mode no se envían acciones automáticas mientras se espera un comando.
    """
    env = None
    try:
        env = make_env(config, render_mode="rgb_array")
        mt = env.unwrapped.mt
        original_start = mt.start_process

        def start_and_report():
            """Registrar el motor exacto para una eventual limpieza forzada."""
            original_start()
            events.put({"kind": "engine", "pid": mt.proc.pid,
                        "run_dir": str(Path(mt.run_dir).resolve())})

        mt.start_process = start_and_report
        env.reset(seed=123)
        frames.put_nowait(env.render())
        events.put({"kind": "ready", "actions": env.action_space.n})
        while not stop.is_set():
            started = time.monotonic()
            try:
                command = commands.get(timeout=0.05) if step_mode else commands.get_nowait()
            except Empty:
                if step_mode:
                    continue
                command = None
            if command == "r":
                env.reset()
                events.put({"kind": "reset"})
            else:
                action = 0 if command is None else int(command)
                _, reward, terminated, truncated, info = env.step(action)
                if command is not None:
                    events.put({"kind": "action", "action": action, "reward": reward,
                                "info": {k: info[k] for k in (
                                    "goal_distance", "reward_base", "reward_shaping", "is_success") if k in info}})
                if terminated or truncated:
                    events.put({"kind": "episode_end", "terminated": bool(terminated),
                                "truncated": bool(truncated)})
                    env.reset()
            try:
                frames.put_nowait(env.render())
            except Full:
                pass
            stop.wait(max(0.0, 1.0 / fps - (time.monotonic() - started)))
    except Exception:
        events.put({"kind": "error", "traceback": traceback.format_exc()})
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                events.put({"kind": "error", "traceback": traceback.format_exc()})
        frames.cancel_join_thread()  # Un frame pendiente no debe impedir el cierre.


def _read_terminal():
    """Leer una línea disponible sin bloquear en Linux; EOF equivale a q."""
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        return line.strip() if line else "q"
    return None


def _stop_engine(pid, run_dir):
    """Cerrar solo el PID que todavía coincide con la carpeta del motor registrado."""
    if pid is None or run_dir is None:
        return
    proc = Path("/proc") / str(pid)
    try:
        if os.readlink(proc / "cwd") != run_dir:
            return
        if Path(os.readlink(proc / "exe")).name != "luanti":
            return
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            if not proc.exists():
                return
            time.sleep(0.1)
        if os.readlink(proc / "cwd") == run_dir:
            os.kill(pid, signal.SIGKILL)
    except (FileNotFoundError, ProcessLookupError):
        pass


def main():
    """Atender ventana/terminal y comunicar controles mediante colas.

    Requiere Linux/WSLg. La cadencia --fps es solicitada, no tiempo real exacto.
    q, EOF y cerrar la ventana solicitan un cierre limpio del worker.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Craftium/SmallRoom-v0")
    parser.add_argument("--onscreen", action="store_true")
    parser.add_argument("--step-mode", action="store_true",
                        help="Avanzar solo al introducir una acción; sin acciones de espera automáticas")
    parser.add_argument("--fps", type=int, default=30,
                        help="Pasos por segundo solicitados (por defecto 30)")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps debe ser positivo")
    config = Config(env_id=args.env, reward_mode="shaped", offscreen=not args.onscreen)
    context = mp.get_context("spawn")
    commands, frames, events = context.Queue(), context.Queue(maxsize=2), context.Queue()
    stop = context.Event()
    worker = context.Process(target=_environment_worker,
                             args=(config, commands, frames, events, stop, args.fps, args.step_mode))
    engine_pid = engine_dir = None
    screen = None
    n_actions = 0
    failed = False
    import pygame
    worker.start()
    print("Iniciando entorno. Espera a que aparezca la imagen.", flush=True)
    try:
        while True:
            while True:
                try:
                    event = events.get_nowait()
                except Empty:
                    break
                kind = event["kind"]
                if kind == "engine":
                    engine_pid, engine_dir = event["pid"], event["run_dir"]
                elif kind == "ready":
                    n_actions = event["actions"]
                    print("0: quieto; 1: avanzar; 2/3: girar; r: reiniciar; q: salir.", flush=True)
                    if args.step_mode:
                        print("Modo por pasos: escribe una acción y Enter; no hay pasos automáticos.", flush=True)
                        print("Esperar no consume pasos; con el parche de reloj las pausas largas son seguras.", flush=True)
                    else:
                        print("Escribe una acción y Enter. El entorno avanza entre comandos.", flush=True)
                elif kind == "error":
                    print(event["traceback"], file=sys.stderr, flush=True)
                    failed = True
                    stop.set()
                else:
                    print(event, flush=True)
            if stop.is_set():
                break
            frame = None
            while True:
                try:
                    frame = frames.get_nowait()
                except Empty:
                    break
            if frame is not None:
                if screen is None:
                    pygame.init()
                    screen = pygame.display.set_mode((768, 768))
                    pygame.display.set_caption("Craftium — exploración manual")
                height, width = frame.shape[:2]
                surface = pygame.image.frombuffer(frame.tobytes(), (width, height), "RGB")
                screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
                pygame.display.flip()
            if screen is not None:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        stop.set()
            command = _read_terminal()
            if command == "q":
                stop.set()
            elif command == "r" and n_actions:
                commands.put("r")
            elif command is not None and n_actions:
                try:
                    action = int(command)
                except ValueError:
                    action = -1
                if 0 <= action < n_actions:
                    commands.put(action)
                else:
                    print(f"Acción inválida: usa 0–{n_actions - 1}, r o q.", flush=True)
            if not worker.is_alive():
                failed = failed or worker.exitcode != 0
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        stop.set()
    finally:
        pygame.quit()
        stop.set()
        worker.join(timeout=45)
        # El usuario pudo salir mientras el motor todavía estaba arrancando.
        # Recuperar su identidad antes de un cierre forzado.
        while True:
            try:
                event = events.get_nowait()
            except Empty:
                break
            if event["kind"] == "engine":
                engine_pid, engine_dir = event["pid"], event["run_dir"]
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
        _stop_engine(engine_pid, engine_dir)
        for channel in (commands, frames, events):
            channel.close()
    if failed:
        raise SystemExit("El simulador falló; el visor se cerró sin quedar congelado.")


if __name__ == "__main__":
    main()
