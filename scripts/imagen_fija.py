"""Imagen fija (PNG) de un video antes/después de Craftium, con el objetivo a la vista.

El último cuadro de video_agente.py muestra el resultado final ("NO LLEGÓ" / "LLEGÓ"), pero
al llegar Craftium cambia la vista y el objetivo (bloque naranja) ya no aparece. Este script
toma el último cuadro y reemplaza la imagen del panel derecho por el cuadro del video en que
más píxeles naranjos se ven. Sirve como portada en Canva, donde luego se arrastra el MP4.

Uso:
  python scripts/imagen_fija.py VIDEO.mp4 SALIDA.png

Supone el diseño de 2 paneles de video_agente.py para Craftium (480 px de ancho cada uno).
"""
import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image

PANEL_TOP, PANEL_BOTTOM = 144, 624   # zona de la imagen del entorno en cada panel


def orange_pixels(frame, box):
    x0, x1, y0, y1 = box
    p = frame[y0:y1, x0:x1].astype(int)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    return int(((r > 170) & (g < 130) & (b < 90)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("salida")
    args = parser.parse_args()

    frames = imageio.mimread(args.video, memtest=False)
    last = frames[-1]
    width = last.shape[1]
    box = (width // 2, width - 16, PANEL_TOP, PANEL_BOTTOM)
    scores = [orange_pixels(f, box) for f in frames]
    best = int(np.argmax(scores))
    print(f"cuadro elegido {best} de {len(frames)} ({scores[best]} píxeles naranjos; último: {scores[-1]})")

    x0, x1, y0, y1 = box
    image = Image.fromarray(last)
    image.paste(Image.fromarray(frames[best][y0:y1, x0:x1]), (x0, y0))
    image.save(args.salida)


if __name__ == "__main__":
    main()
