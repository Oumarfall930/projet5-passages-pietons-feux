"""Dessin des détections sur l'image (boîtes + étiquettes en français)."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

FONT_PATH = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf"
LABELS = {"red": "Feu rouge", "orange": "Feu orange", "green": "Feu vert"}
BOX_BGR = {"red": (40, 40, 255), "orange": (0, 150, 255), "green": (60, 200, 60), "crosswalk": (255, 120, 0)}
DISCLAIMER = "Prototype pédagogique : ne pas utiliser pour traverser"


def draw_detections(bgr, dets, disclaimer=True):
    img = bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
        key = d["color"] if d["type"] == "light" else "crosswalk"
        cv2.rectangle(img, (x1, y1), (x2, y2), BOX_BGR[key], 2)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    size = max(12, int(bgr.shape[1] / 48))
    font = ImageFont.truetype(FONT_PATH, size)
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
        key = d["color"] if d["type"] == "light" else "crosswalk"
        text = LABELS[d["color"]] if d["type"] == "light" else f"Passage piéton ({d['n_bands']} bandes)"
        b = BOX_BGR[key]
        col = (b[2], b[1], b[0])
        tw = dr.textlength(text, font=font)
        ty = max(0, y1 - size - 4)
        dr.rectangle([x1, ty, x1 + tw + 6, ty + size + 4], fill=(255, 255, 255))
        dr.text((x1 + 3, ty), text, font=font, fill=col)
    if disclaimer:
        f2 = ImageFont.truetype(FONT_PATH, max(11, int(bgr.shape[1] / 56)))
        h = pil.height
        tw = dr.textlength(DISCLAIMER, font=f2)
        dr.rectangle([0, h - f2.size - 8, tw + 10, h], fill=(0, 0, 0))
        dr.text((5, h - f2.size - 5), DISCLAIMER, font=f2, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
