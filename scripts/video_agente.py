"""Video MP4 con varios agentes lado a lado en el mismo episodio (antes/después, progresión).

Uso (desde la carpeta del proyecto, con el venv y PYTHONPATH="$PWD/src"):
  python scripts/video_agente.py RUN_DIR SALIDA.mp4 --pasos 0 final                # antes / después
  python scripts/video_agente.py RUN_DIR SALIDA.mp4 --pasos 0 12000 16000 final    # progresión

RUN_DIR es el output_dir de una corrida de rl_navigation.training. En --pasos:
  "0"      = la misma red con pesos al azar (sin entrenar),
  "final"  = RUN_DIR/checkpoint.pt,
  un número = el snapshot más cercano a ese paso en RUN_DIR/snapshots/*.pt
             (training.py no los guarda: ver scripts/guardar_snapshots.sh).

--semillas 0 1 2 ...  prueba esas semillas y usa la primera en que el último panel tenga éxito.
--progresion          exige además que cada panel aguante más que el anterior.
--antes-falla         exige que el primer panel (sin entrenar) no tenga éxito.
Esos filtros eligen el episodio a mostrar: decirlo en la presentación (no es el promedio).

Los primeros 20 pasos van en cámara lenta ×3. También guarda SALIDA.png con el último cuadro.
--render 512 (por defecto) dibuja Craftium a 512x512 para el video; el agente sigue viendo
64x64 y gira el mismo ángulo por acción. --render 0 usa la imagen de 64x64 ampliada.
Craftium no repite exactamente el mismo episodio con la misma semilla.
"""
import argparse
import glob
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from rl_navigation.agents import make_agent
from rl_navigation.config import Config
from rl_navigation.environments import make_env

BG, DARK, NAVY, ORANGE, MUTED, GREEN, RED = "#F4F3EE", "#13231B", "#1F4E79", "#E8A33D", "#5B6660", "#2E7D4F", "#B03A2E"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SLOW_STEPS, SLOW_FACTOR = 20, 3


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def load_agents(run, targets):
    final = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    cfg = Config(**final["config"]); cfg.device = "cpu"
    snaps = []
    for f in sorted(glob.glob(str(run / "snapshots" / "*.pt"))):
        try:
            snaps.append((int(torch.load(f, map_location="cpu", weights_only=True).get("step", -1)), f))
        except Exception:
            pass  # copia a medio escribir
    out = []
    for t in targets:
        agent = make_agent(final["shape"], final["n_actions"], cfg)
        if t == "0":
            torch.manual_seed(cfg.seed)
            agent = make_agent(final["shape"], final["n_actions"], cfg)
            out.append((agent, 0)); continue
        if t == "final":
            agent.load(str(run / "checkpoint.pt")); out.append((agent, int(final.get("step", 0)))); continue
        step, f = min(snaps, key=lambda s: abs(s[0] - int(t)))
        agent.load(f); out.append((agent, step))
    return cfg, out


def fmt_steps(n):
    return "0 pasos (pesos al azar)" if n == 0 else (f"{n/1e6:.1f}M pasos" if n >= 1e6 else f"{n // 1000}k pasos")


def run_episode(cfg, agents, seed, render_size=None):
    """Corre todos los agentes en paralelo (un entorno cada uno). Devuelve frames y estados por paso.

    render_size (p. ej. 512) dibuja los cuadros del video en alta resolución; el agente
    sigue viendo 64x64 (ver environments.HighResRender). No aplica a CartPole.
    """
    size = None if cfg.env_id == "CartPole-v1" else render_size
    envs = [make_env(cfg, render_mode="rgb_array", render_size=size) for _ in agents]
    try:
        obs = [e.reset(seed=seed)[0] for e in envs]
        done = [False] * len(agents)
        state = [dict(step=0, ret=0.0, success=False, fell=False, dist=None) for _ in agents]
        frames = [e.render() for e in envs]
        history = [([f.copy() for f in frames], [dict(s) for s in state])]
        while not all(done):
            for i, (agent, _) in enumerate(agents):
                if done[i]:
                    continue
                a, _, _ = agent.act(obs[i], deterministic=True)
                obs[i], r, term, trunc, info = envs[i].step(a)
                s = state[i]; s["step"] += 1; s["ret"] += float(info.get("reward_base", r))
                if "goal_distance" in info:
                    s["dist"] = float(info["goal_distance"]); s["success"] = bool(info.get("is_success", False))
                else:
                    s["fell"] = bool(term); s["success"] = bool(trunc and not term)
                frames[i] = envs[i].render()
                done[i] = term or trunc
            history.append(([f.copy() for f in frames], [dict(s) for s in state]))
        return history
    finally:
        for e in envs:
            e.close()


def panel(frame, label, sub, st, is_cartpole, max_steps, w, h):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 64], fill=DARK)
    d.text((16, 10), label, font=font(24, True), fill="white")
    d.text((16, 40), sub, font=font(16), fill="#C9D3CC")
    fh = h - 64 - 56
    fr = Image.fromarray(frame)
    scale = min(w / fr.width, fh / fr.height)
    size = (int(fr.width * scale), int(fr.height * scale))
    if size != fr.size:
        fr = fr.resize(size, Image.NEAREST if fr.width <= 128 else Image.LANCZOS)
    img.paste(fr, ((w - fr.width) // 2, 64 + (fh - fr.height) // 2))
    y = h - 52
    if is_cartpole:
        if st["fell"]:
            text, col = f"SE CAYÓ en el paso {st['step']}", RED
        elif st["success"]:
            text, col = f"AGUANTÓ los {st['step']} pasos", GREEN
        else:
            text, col = f"paso {st['step']} / {max_steps}", DARK
    else:
        dist = "" if st["dist"] is None else f" · a {st['dist']:.1f} bloques"
        if st["success"]:
            text, col = f"LLEGÓ AL OBJETIVO en {st['step']} pasos", GREEN
        elif st["step"] >= max_steps:
            text, col = f"NO LLEGÓ en {st['step']} pasos", RED
        else:
            text, col = f"paso {st['step']}{dist}", DARK
    d.text((16, y + 12), text, font=font(22, True), fill=col)
    return img


def compose(history, agents, cfg, title, cols):
    is_cp = cfg.env_id == "CartPole-v1"
    n = len(agents); rows = math.ceil(n / cols)
    side = max(480, history[0][0][0].shape[1])  # paneles de 512 px si el render es de 512
    pw, ph = (560, 480) if is_cp else (side, side + 120)
    W = pw * cols + 16 * (cols + 1); H = 80 + rows * ph + 16 * rows
    W += (-W) % 16; H += (-H) % 16
    alg = cfg.algorithm.upper()
    labels = ["Antes" if s == 0 else ("Después" if k == n - 1 else "Durante") for k, (_, s) in enumerate(agents)]
    out = []
    for t, (frames, states) in enumerate(history):
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        d.text((16, 14), title, font=font(30, True), fill=DARK)
        if 0 < t <= SLOW_STEPS:
            d.rounded_rectangle([W - 250, 18, W - 16, 58], 8, fill=ORANGE)
            d.text((W - 236, 26), f"cámara lenta ×{SLOW_FACTOR}", font=font(20, True), fill=DARK)
        for k, ((agent, steps), fr, st) in enumerate(zip(agents, frames, states)):
            r, c = divmod(k, cols)
            p = panel(fr, f"{labels[k]} · {alg}" if steps else labels[k], fmt_steps(steps), st, is_cp,
                      cfg.max_episode_steps, pw, ph)
            canvas.paste(p, (16 + c * (pw + 16), 80 + r * (ph + 16)))
        reps = SLOW_FACTOR if 0 < t <= SLOW_STEPS else 1
        out.extend([np.asarray(canvas)] * reps)
    out.extend([out[-1]] * 60)  # pausa final
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run"); p.add_argument("out")
    p.add_argument("--pasos", nargs="+", default=["0", "final"])
    p.add_argument("--semillas", nargs="+", type=int, default=[0])
    p.add_argument("--titulo", default=None)
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--fps", type=int, default=None)
    p.add_argument("--render", type=int, default=512, help="lado del render de Craftium (0 = 64 ampliado)")
    p.add_argument("--progresion", action="store_true",
                   help="exigir además que cada panel dure más que el anterior")
    p.add_argument("--antes-falla", action="store_true",
                   help="exigir que el primer panel (sin entrenar) no tenga éxito")
    a = p.parse_args()
    run = Path(a.run)
    cfg, agents = load_agents(run, a.pasos)
    is_cp = cfg.env_id == "CartPole-v1"
    for seed in a.semillas:
        history = run_episode(cfg, agents, 3_000_000 + seed, a.render or None)
        last = history[-1][1]
        print(f"semilla {seed}: " + " | ".join(f"{s['step']} pasos, éxito={s['success']}" for s in last))
        steps = [s["step"] for s in last]
        creciente = all(a < b for a, b in zip(steps, steps[1:]))
        if last[-1]["success"] and (not a.progresion or creciente) and not (a.antes_falla and last[0]["success"]):
            break
    env_name = "CartPole" if is_cp else cfg.env_id.split("/")[1].replace("-v0", "")
    title = a.titulo or f"{env_name} · {cfg.algorithm.upper()}" + ("" if is_cp else f" · recompensa {cfg.reward_mode}")
    frames = compose(history, agents, cfg, title, a.cols or (2 if len(agents) != 3 else 3))
    fps = a.fps or (50 if is_cp else 20)
    imageio.mimwrite(a.out, frames, fps=fps, codec="libx264", quality=8, macro_block_size=16)
    Image.fromarray(frames[-1]).save(str(Path(a.out).with_suffix(".png")))
    print(f"guardado {a.out}: {len(frames)} cuadros, {len(frames)/fps:.1f} s, semilla {seed}")


if __name__ == "__main__":
    main()
