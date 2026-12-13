"""Video con agentes de corridas distintas en el mismo episodio: sin entrenar | PPO | PPG.

Uso (desde la carpeta del proyecto, con el venv y PYTHONPATH="$PWD/src:$PWD/scripts"):
  python scripts/video_comparar.py SALIDA.mp4 --titulo "..." --runs PPO_DIR PPG_DIR --semillas 0 1 2 ...
Elige la primera semilla de episodio en que el PPO entrenado llega y el agente sin entrenar no
llega antes que él (y, con --ppg-llega / --ppg-falla, la condición pedida para PPG).
El video se corta 40 pasos después de que terminan los agentes entrenados que llegan.
--render 512 (por defecto) dibuja Craftium a 512x512; los agentes siguen viendo 64x64.
Además de SALIDA.mp4 guarda SALIDA.png (último cuadro), SALIDA_inicio.png (fin de la cámara
lenta) y SALIDA_cuadro0_k.png: la vista limpia del panel k en el primer paso, sin rótulos.
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from video_agente import (BG, DARK, GREEN, ORANGE, SLOW_FACTOR, SLOW_STEPS, font, load_agents, panel,
                          run_episode)

TAIL = 40


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--titulo", required=True)
    p.add_argument("--runs", nargs=2, required=True)
    p.add_argument("--semillas", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--ppg-llega", action="store_true")
    p.add_argument("--ppg-falla", action="store_true")
    p.add_argument("--render", type=int, default=512, help="lado del render de Craftium (0 = 64 ampliado)")
    a = p.parse_args()
    cfg, (before, ppo) = load_agents(Path(a.runs[0]), ["0", "final"])
    _, (ppg,) = load_agents(Path(a.runs[1]), ["final"])
    agents = [before, ppo, ppg]
    labels = [("Sin entrenar", "pesos al azar"), ("PPO propio", "1M pasos · semilla 200"),
              ("PPG (CleanRL adaptado)", "1M pasos · semilla 200")]
    for seed in a.semillas:
        history = run_episode(cfg, agents, 3_000_000 + seed, a.render or None)
        last = history[-1][1]
        print(f"semilla {seed}: " + " | ".join(f"{s['step']} pasos, éxito={s['success']}" for s in last), flush=True)
        ok = last[1]["success"] and not (last[0]["success"] and last[0]["step"] <= last[1]["step"])
        ok = ok and (not a.ppg_llega or last[2]["success"]) and (not a.ppg_falla or not last[2]["success"])
        if ok:
            break
    ends = [s["step"] for s in last[1:] if s["success"]]
    cut = min(len(history) - 1, max(ends) + TAIL)
    history = history[:cut + 1]
    pw = max(480, history[0][0][0].shape[1])  # paneles de 512 px si el render es de 512
    ph = pw + 120
    W = pw * 3 + 16 * 4
    H = 80 + ph + 16
    W += (-W) % 16
    H += (-H) % 16
    frames = []
    for t, (fr, states) in enumerate(history):
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        d.text((16, 14), a.titulo, font=font(30, True), fill=DARK)
        if 0 < t <= SLOW_STEPS:
            d.rounded_rectangle([W - 250, 18, W - 16, 58], 8, fill=ORANGE)
            d.text((W - 236, 26), f"cámara lenta ×{SLOW_FACTOR}", font=font(20, True), fill=DARK)
        for k, (f, st) in enumerate(zip(fr, states)):
            pn = panel(f, labels[k][0], labels[k][1], st, False, cfg.max_episode_steps, pw, ph)
            if t == len(history) - 1 and not st["success"]:  # corte del video, no fin del episodio
                dd = ImageDraw.Draw(pn)
                dd.rectangle([0, ph - 52, pw, ph], fill=BG)
                dd.text((16, ph - 40), f"paso {st['step']} · aún no llega", font=font(22, True), fill=DARK)
            canvas.paste(pn, (16 + k * (pw + 16), 80))
        frames.extend([np.asarray(canvas)] * (SLOW_FACTOR if 0 < t <= SLOW_STEPS else 1))
    frames.extend([frames[-1]] * 60)
    imageio.mimwrite(a.out, frames, fps=20, codec="libx264", quality=8, macro_block_size=16)
    Image.fromarray(frames[-1]).save(str(Path(a.out).with_suffix(".png")))
    Image.fromarray(frames[SLOW_STEPS * SLOW_FACTOR]).save(str(Path(a.out).with_suffix("")) + "_inicio.png")
    for k, f in enumerate(history[0][0]):
        Image.fromarray(f).save(str(Path(a.out).with_suffix("")) + f"_cuadro0_{k}.png")
    print(f"guardado {a.out}: {len(frames)} cuadros, {len(frames) / 20:.1f} s, semilla {seed}", flush=True)


if __name__ == "__main__":
    main()
