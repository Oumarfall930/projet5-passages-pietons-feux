"""Générateur de scènes urbaines synthétiques avec vérité terrain.

Sert à tester et évaluer la chaîne de traitement de manière reproductible
(positions exactes des objets connues). Ne remplace PAS un jeu d'images réelles :
il faut aussi évaluer sur de vraies photos (voir README).

Usage : python src/generate_synthetic.py --n 160 --out data/synthetic --seed 7
"""
import argparse
import json
import os

import cv2
import numpy as np

W, H = 640, 480
S = 2  # sur-échantillonnage pour l'anti-aliasing

COLORS_BGR = {
    "red": (40, 40, 255),
    "orange": (0, 150, 255),
    "green": (90, 230, 60),
}
DIM_BGR = {
    "red": (15, 15, 70),
    "orange": (8, 38, 68),
    "green": (25, 70, 20),
}
CONDITIONS = ["day", "shadow", "dusk", "night", "rain", "faded"]
COND_P = [0.35, 0.15, 0.15, 0.12, 0.13, 0.10]


def poly(img, pts, color):
    cv2.fillPoly(img, [np.array(pts, np.int32)], color, lineType=cv2.LINE_AA)


def rect(img, x1, y1, x2, y2, color):
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, -1, cv2.LINE_AA)


def circle(img, cx, cy, r, color):
    cv2.circle(img, (int(cx), int(cy)), max(1, int(r)), color, -1, cv2.LINE_AA)


def render(rng, cond, want_cw, want_light, want_fence):
    w, h = W * S, H * S
    hy = int(rng.uniform(0.34, 0.45) * h)
    vx = int(rng.uniform(0.38, 0.62) * w)
    img = np.zeros((h, w, 3), np.uint8)

    # ciel
    top = np.array([235, 200, 150]) * rng.uniform(0.85, 1.0)
    bot = np.array([235, 232, 225])
    grad = np.linspace(top, bot, hy)[:, None, :]
    img[:hy] = np.repeat(grad, w, axis=1).astype(np.uint8)

    # bâtiments
    x = 0
    while x < w:
        bw = int(rng.uniform(80, 200) * S)
        bh = int(rng.uniform(0.10, 0.32) * h)
        base = rng.integers(70, 170)
        col = (int(base + rng.integers(-15, 15)), int(base + rng.integers(-15, 15)),
               int(base + rng.integers(-15, 15)))
        rect(img, x, hy - bh, x + bw, hy, col)
        for wy in range(hy - bh + 12 * S, hy - 10 * S, 22 * S):
            for wx in range(x + 10 * S, x + bw - 14 * S, 22 * S):
                if rng.random() < 0.7:
                    wc = (215, 220, 225) if rng.random() < 0.8 else (140, 220, 250)
                    rect(img, wx, wy, wx + 9 * S, wy + 12 * S, wc)
        x += bw
        # enseigne rouge / orange / verte rectangulaire
        if rng.random() < 0.15:
            c = [(30, 30, 200), (20, 120, 230), (60, 170, 60)][rng.integers(3)]
            sy = hy - int(rng.uniform(0.02, 0.1) * h)
            rect(img, x - bw + 10 * S, sy, x - bw + (50 + rng.integers(40)) * S, sy + 12 * S, c)

    # sol : trottoir + route
    sidewalk = int(rng.uniform(150, 185))
    img[hy:] = (sidewalk, sidewalk, sidewalk - 5)
    asph = int(rng.uniform(70, 110))
    hb = 0.75 * w
    hf = 0.02 * w

    def half(y):
        return hb * (y - hy) / (h - hy) + hf

    road = [(vx - half(hy), hy), (vx + half(hy), hy), (vx + half(h), h), (vx - half(h), h)]
    poly(img, road, (asph, asph, asph))

    def to_xy(u, z):
        y = hy + (h - hy) / z
        return vx + u * half(y), y

    bands, gt_cw = [], None
    # ligne médiane pointillée (distracteur)
    if rng.random() < 0.7:
        for z in np.arange(1.2, 8, 0.6):
            a = to_xy(-0.02, z)
            b = to_xy(0.02, z)
            c = to_xy(0.02, z + 0.25)
            d = to_xy(-0.02, z + 0.25)
            poly(img, [a, b, c, d], (225, 225, 225))
    # ligne d'arrêt (une seule bande, distracteur)
    if rng.random() < 0.25:
        z = rng.uniform(1.5, 2.5)
        poly(img, [to_xy(-0.9, z), to_xy(0.9, z), to_xy(0.9, z + 0.06), to_xy(-0.9, z + 0.06)],
             (230, 230, 230))

    paint = 235 if cond != "faded" else int(rng.uniform(140, 175))
    if want_cw:
        view = rng.choice(["H", "V"], p=[0.65, 0.35])
        n = int(rng.integers(4, 8))
        quads = []
        if view == "H":
            sd = rng.uniform(0.15, 0.25)
            z0 = rng.uniform(1.25, 2.6)
            ub = rng.uniform(0.5, 0.95)
            uc = rng.uniform(-0.1, 0.1)
            for i in range(n):
                za = z0 + 2 * sd * i
                zb = za + sd
                quads.append([to_xy(uc - ub, za), to_xy(uc + ub, za),
                              to_xy(uc + ub, zb), to_xy(uc - ub, zb)])
        else:
            pu = rng.uniform(0.17, 0.26)
            wu = pu * 0.5
            za = rng.uniform(1.25, 2.0)
            zb = za + rng.uniform(1.2, 2.6)
            u0 = rng.uniform(-0.6, -0.3)
            for i in range(n):
                u = u0 + i * pu
                if abs(u) > 0.92:
                    continue
                quads.append([to_xy(u - wu / 2, za), to_xy(u + wu / 2, za),
                              to_xy(u + wu / 2, zb), to_xy(u - wu / 2, zb)])
        for q in quads:
            poly(img, q, (paint, paint, paint))
            xs = [p[0] for p in q]
            ys = [p[1] for p in q]
            bw_, bh_ = (max(xs) - min(xs)) / S, (max(ys) - min(ys)) / S
            if bw_ >= 14 and bh_ >= 5 and max(ys) / S < H - 1:
                bands.append([min(xs) / S, min(ys) / S, max(xs) / S, max(ys) / S])
        if cond == "faded":  # écailles de peinture
            for _ in range(int(rng.integers(20, 45))):
                cx_, cy_ = rng.uniform(0, w), rng.uniform(hy, h)
                circle(img, cx_, cy_, rng.uniform(2, 7) * S, (asph, asph, asph))
        if len(bands) >= 3:
            b = np.array(bands)
            gt_cw = [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())]

    # clôture blanche (faux positifs potentiels : barreaux verticaux alignés)
    if want_fence:
        fy = hy + int(rng.uniform(0.04, 0.10) * h)
        for fx in np.arange(rng.uniform(0, 80), 640, rng.uniform(14, 22)):
            rect(img, fx * S, fy - 28 * S, (fx + 6) * S, fy, (235, 235, 235))

    # voitures avec feux arrière (distracteur)
    cars = []
    for _ in range(int(rng.choice([0, 1, 2], p=[0.55, 0.3, 0.15]))):
        cy = int(rng.uniform(hy + 0.04 * h, 0.78 * h))
        scale = (cy - hy) / (h - hy) * 0.8 + 0.25
        cw, ch = int(rng.uniform(90, 140) * S * scale), int(rng.uniform(45, 65) * S * scale)
        cx = int(rng.uniform(0.2, 0.8) * w)
        body = [(40, 40, 40), (230, 230, 230), (160, 160, 160), (150, 60, 40), (40, 40, 160)][rng.integers(5)]
        rect(img, cx - cw // 2, cy - ch, cx + cw // 2, cy, body)
        rect(img, cx - cw // 3, cy - ch - ch // 3, cx + cw // 3, cy - ch, tuple(int(c * 0.7) for c in body))
        r = max(2 * S, int(5 * S * scale))
        for sx in (-1, 1):
            circle(img, cx + sx * (cw // 2 - 2 * r), cy - ch // 2, r, (30, 30, 235))
        cars.append((cx, cy, cw, ch))

    # panneaux rouges (sens interdit) et cônes orange
    if rng.random() < 0.3:
        sx = int(rng.uniform(0.05, 0.95) * w)
        sy = int(rng.uniform(0.22, 0.42) * h)
        r = int(rng.uniform(8, 16) * S)
        rect(img, sx - 2 * S, sy, sx + 2 * S, hy + 20 * S, (130, 130, 130))
        circle(img, sx, sy, r, (40, 40, 220))
        rect(img, sx - r * 0.7, sy - r * 0.15, sx + r * 0.7, sy + r * 0.15, (240, 240, 240))
    if rng.random() < 0.25:
        sx = int(rng.uniform(0.1, 0.9) * w)
        sy = int(rng.uniform(hy + 0.05 * h, 0.8 * h))
        s_ = int(rng.uniform(6, 14) * S)
        poly(img, [(sx, sy - 2 * s_), (sx - s_, sy), (sx + s_, sy)], (0, 120, 250))
    # arbres / buissons verts
    for _ in range(int(rng.choice([0, 1, 2, 3], p=[0.3, 0.3, 0.25, 0.15]))):
        tx = int(rng.uniform(0, w))
        ty = hy - int(rng.uniform(0, 0.05) * h)
        r = int(rng.uniform(20, 45) * S)
        circle(img, tx, ty - r, r, (40, int(rng.integers(90, 150)), 40))
        rect(img, tx - 3 * S, ty - r, tx + 3 * S, ty + 10 * S, (40, 60, 80))

    # feux tricolores : poteau + boîtier (+ lampes éteintes)
    lights = []
    if want_light:
        for k in range(int(rng.choice([1, 2], p=[0.75, 0.25]))):
            d = rng.uniform(7, 20) * S
            hx = int(rng.uniform(0.08, 0.92) * w)
            top_y = int(rng.uniform(0.07, 0.36) * h)
            pad = d * 0.45
            hw = d + 2 * pad
            hh = 3 * 2 * d + 4 * pad
            rect(img, hx - 2 * S, top_y + hh, hx + 2 * S, hy + 25 * S, (110, 110, 110))
            rect(img, hx - hw / 2, top_y, hx + hw / 2, top_y + hh, (28, 28, 28))
            col_lit = ["red", "orange", "green"][rng.choice(3, p=[0.4, 0.15, 0.45])]
            ys = [top_y + pad + d * (1 + 2 * i) + pad * i for i in range(3)]
            for i, name in enumerate(["red", "orange", "green"]):
                if name != col_lit:
                    circle(img, hx, ys[i], d, DIM_BGR[name])
            i_lit = ["red", "orange", "green"].index(col_lit)
            lights.append(dict(cx=hx, cy=ys[i_lit], r=d, color=col_lit))

    # --- conditions d'éclairage
    img = img.astype(np.float32)
    if cond == "shadow":
        shp = [(rng.uniform(0, 0.4) * w, hy), (rng.uniform(0.5, 1) * w, hy),
               (rng.uniform(0.6, 1.1) * w, h), (rng.uniform(-0.1, 0.4) * w, h)]
        m = np.zeros((h, w), np.float32)
        cv2.fillPoly(m, [np.array(shp, np.int32)], 1.0)
        m = cv2.GaussianBlur(m, (0, 0), 6 * S)
        img *= (1 - 0.5 * m)[..., None]
    elif cond == "dusk":
        img *= np.array([0.55, 0.65, 0.75])
    elif cond == "night":
        img *= np.array([0.3, 0.27, 0.25])
    glow = np.zeros_like(img)
    if cond == "night":  # lampadaires : faux positifs potentiels (blanc/jaune)
        for _ in range(int(rng.integers(3, 9))):
            cx_, cy_ = rng.uniform(0, w), rng.uniform(0.1 * h, 0.6 * h)
            r = rng.uniform(3, 9) * S
            col = (200, 235, 255) if rng.random() < 0.6 else (60, 190, 255)
            circle(img, cx_, cy_, r, col)
            circle(glow, cx_, cy_, r * 2.2, col)
    # lampes allumées (non assombries)
    for L in lights:
        base = np.array(COLORS_BGR[L["color"]], np.float32)
        circle(glow, L["cx"], L["cy"], L["r"] * 1.5, tuple(float(c) for c in base * 0.8))
        circle(img, L["cx"], L["cy"], L["r"], tuple(float(c) for c in base))
        core = tuple(float(c) for c in (0.6 * base + 0.4 * 255))
        circle(img, L["cx"], L["cy"], L["r"] * 0.5, core)
    glow = cv2.GaussianBlur(glow, (0, 0), 3 * S)
    gain = {'day': 0.15, 'shadow': 0.15, 'faded': 0.15, 'rain': 0.3, 'dusk': 0.35, 'night': 0.45}[cond]
    img = np.clip(img + gain * glow, 0, 255).astype(np.uint8)

    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    if cond == "rain":
        img = cv2.GaussianBlur(img, (0, 0), 1.3)
        img = cv2.addWeighted(img, 0.78, np.full_like(img, 150), 0.22, 0)
        streak = np.zeros((H, W), np.uint8)
        for _ in range(250):
            x0, y0 = int(rng.integers(0, W)), int(rng.integers(0, H))
            cv2.line(streak, (x0, y0), (x0 - 4, y0 + 14), 255, 1)
        img = cv2.addWeighted(img, 1, cv2.merge([streak] * 3), 0.25, 0)
    noise = rng.normal(0, rng.uniform(2, 6), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    objs = []
    if gt_cw is not None:
        objs.append({"type": "crosswalk", "box": [round(v, 1) for v in gt_cw]})
    for L in lights:
        r = L["r"] / S
        box = [L["cx"] / S - r, L["cy"] / S - r, L["cx"] / S + r, L["cy"] / S + r]
        objs.append({"type": "light", "color": L["color"], "box": [round(v, 1) for v in box]})
    return img, objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    ann = {}
    for i in range(a.n):
        cond = str(rng.choice(CONDITIONS, p=COND_P))
        want_cw = rng.random() < 0.55
        want_light = rng.random() < 0.6
        want_fence = rng.random() < 0.12
        img, objs = render(rng, cond, want_cw, want_light, want_fence)
        name = f"scene_{i:03d}.jpg"
        cv2.imwrite(os.path.join(a.out, "images", name), img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 96))])
        ann[name] = {"condition": cond, "objects": objs}
    with open(os.path.join(a.out, "annotations.json"), "w") as f:
        json.dump(ann, f, indent=1)
    # séparation apprentissage/test : 70 % / 30 %, tirage reproductible
    names = sorted(ann)
    idx = rng.permutation(len(names))
    cut = int(0.7 * len(names))
    split = {"train": sorted(names[j] for j in idx[:cut]), "test": sorted(names[j] for j in idx[cut:])}
    with open(os.path.join(a.out, "split.json"), "w") as f:
        json.dump(split, f, indent=1)
    n_cw = sum(any(o["type"] == "crosswalk" for o in v["objects"]) for v in ann.values())
    n_l = sum(sum(o["type"] == "light" for o in v["objects"]) for v in ann.values())
    print(f"{a.n} images, {n_cw} avec passage piéton, {n_l} feux. Train={cut}, test={a.n - cut}")


if __name__ == "__main__":
    main()
