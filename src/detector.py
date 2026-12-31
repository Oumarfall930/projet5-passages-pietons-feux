"""Détection des feux tricolores et des passages piétons (méthodes classiques).

Chaîne : prétraitement -> segmentation couleur HSV (feux) / blanc + top-hat (passages)
-> morphologie -> contours -> filtres géométriques -> regroupement -> boîtes.

Les boîtes sont renvoyées dans le repère de l'image d'origine : (x1, y1, x2, y2).
"""
from dataclasses import dataclass, field, replace

import cv2
import imutils
import numpy as np


@dataclass
class Params:
    # --- prétraitement
    width: int = 640
    blur: str = "gaussian"        # 'gaussian' | 'median' | 'none'
    use_clahe: bool = True
    # --- feux
    light_min_area: int = 14
    light_max_area: int = 1800
    light_min_circ: float = 0.7
    light_aspect: tuple = (0.75, 1.35)
    light_min_fill: float = 0.6
    light_max_fill: float = 0.86   # un rectangle (fenêtre allumée) remplit ~1.0 de sa boîte
    light_max_y: float = 0.62      # un feu est dans la partie haute de l'image
    check_housing: bool = True     # boîtier sombre autour de la lampe
    housing_dark_v: float = 75.0     # V (25e centile de la couronne) maximal
    # --- passages piétons
    roi_top: float = 0.40          # on ignore le haut (ciel, immeubles)
    use_tophat: bool = True
    tophat_k: int = 61
    white_s_max: int = 70
    min_band_area: int = 60
    min_elong: float = 2.0
    min_solidity: float = 0.82
    min_bands: int = 3
    max_gap_ratio: float = 4.5
    min_contrast: float = 1.45     # luminosité bandes / interstices (la peinture est bien plus claire que le bitume)


# ----------------------------------------------------------------- prétraitement
def preprocess(bgr, p: Params):
    """Redimensionne, débruite, et produit une version à contraste égalisé (CLAHE)."""
    small = imutils.resize(bgr, width=p.width) if bgr.shape[1] != p.width else bgr.copy()
    if p.blur == "gaussian":
        den = cv2.GaussianBlur(small, (5, 5), 0)
    elif p.blur == "median":
        den = cv2.medianBlur(small, 5)
    else:
        den = small
    gray = cv2.cvtColor(den, cv2.COLOR_BGR2GRAY)
    if p.use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return small, den, gray


# ----------------------------------------------------------------- feux
HSV_RANGES = {
    "red": [((0, 90, 190), (10, 255, 255)), ((165, 90, 190), (180, 255, 255))],
    "orange": [((11, 90, 190), (24, 255, 255))],
    "green": [((40, 60, 170), (90, 255, 255))],
}


def color_masks(den):
    hsv = cv2.cvtColor(den, cv2.COLOR_BGR2HSV)
    out = {}
    for name, rngs in HSV_RANGES.items():
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in rngs:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        out[name] = m
    return out


def _fill(mask, cnt):
    f = np.zeros_like(mask)
    cv2.drawContours(f, [cnt], -1, 255, -1)
    return f


def _housing_ok(vchan, lit_mask_full, box, v_max):
    """Vrai si la lampe est entourée d'un boîtier sombre.

    On examine une couronne située entre 0,08 et 0,25 fois la taille de la tache
    (le halo lumineux immédiat est ignoré)."""
    H, W = vchan.shape
    x, y, w, h = box
    s = max(w, h)
    o_in, o_out = max(1, int(0.08 * s)), max(3, int(0.25 * s))
    x1, y1, x2, y2 = max(0, x - o_out), max(0, y - o_out), min(W, x + w + o_out), min(H, y + h + o_out)
    ring = np.ones((y2 - y1, x2 - x1), bool)
    ix1, iy1 = max(0, x - o_in) - x1, max(0, y - o_in) - y1
    ix2, iy2 = min(W, x + w + o_in) - x1, min(H, y + h + o_in) - y1
    ring[iy1:iy2, ix1:ix2] = False
    if ring.sum() < 8:
        return False
    # 25e centile de la luminosité de la couronne : robuste au halo qui n'en couvre qu'une partie
    return float(np.percentile(vchan[y1:y2, x1:x2][ring], 25)) <= v_max


def detect_lights(den, p: Params):
    H, W = den.shape[:2]
    vchan = cv2.cvtColor(den, cv2.COLOR_BGR2HSV)[:, :, 2]
    cands = []
    for name, m in color_masks(den).items():
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if not (p.light_min_area <= area <= p.light_max_area):
                continue
            x, y, w, h = cv2.boundingRect(c)
            per = cv2.arcLength(c, True)
            circ = 4 * np.pi * area / (per * per + 1e-6)
            fill = area / (w * h)
            if not (p.light_aspect[0] <= w / h <= p.light_aspect[1]):
                continue
            if circ < p.light_min_circ or not (p.light_min_fill <= fill <= p.light_max_fill):
                continue
            if (y + h / 2) > p.light_max_y * H:
                continue
            if p.check_housing and not _housing_ok(vchan, _fill(m, c), (x, y, w, h), p.housing_dark_v):
                continue
            cands.append(dict(type="light", color=name, box=[x, y, x + w, y + h], score=float(circ), area=area))
    # suppression des doublons (même zone détectée dans deux couleurs)
    cands.sort(key=lambda d: -d["area"])
    keep = []
    for d in cands:
        if all(iou(d["box"], k["box"]) < 0.3 for k in keep):
            keep.append(d)
    return keep


# ----------------------------------------------------------------- passages piétons
def white_mask(den, gray, p: Params):
    H, W = gray.shape
    hsv = cv2.cvtColor(den, cv2.COLOR_BGR2HSV)
    low_sat = hsv[:, :, 1] < p.white_s_max
    if p.use_tophat:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.tophat_k, p.tophat_k))
        th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
        roi = th[int(p.roi_top * H):]
        t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = max(t, 25)
        m = (th > t) & low_sat
    else:
        roi = gray[int(p.roi_top * H):]
        t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = max(t, 150)
        m = (gray > t) & low_sat
    m = (m * 255).astype(np.uint8)
    m[: int(p.roi_top * H)] = 0
    return m


def split_masks(m):
    """Deux masques nettoyés : l'ouverture 1D supprime les traits fins perpendiculaires
    (ligne médiane pointillée, tiges) qui relient les bandes entre elles."""
    mh = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))   # supprime ce qui est étroit en x
    mh = cv2.morphologyEx(mh, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mv = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))   # supprime ce qui est mince en y
    mv = cv2.morphologyEx(mv, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mh, mv


def extract_bands(mask, p: Params):
    """Contours -> bandes candidates (forme allongée, convexe, quasi quadrilatère).

    Chaque bande est décrite par son rectangle orienté minimal : centre, longueur,
    épaisseur et vecteur directeur de l'axe long."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bands = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < p.min_band_area:
            continue
        hull = cv2.convexHull(c)
        solidity = area / (cv2.contourArea(hull) + 1e-6)
        rect = cv2.minAreaRect(c)
        (cx, cy), (rw, rh), _ = rect
        if min(rw, rh) < 2:
            continue
        elong = max(rw, rh) / min(rw, rh)
        # tolérance proportionnelle à l'épaisseur (et non au périmètre) pour les bandes très allongées
        nv = len(cv2.approxPolyDP(hull, max(1.5, 0.2 * min(rw, rh)), True))
        if solidity < p.min_solidity or elong < p.min_elong or not (3 <= nv <= 6):
            continue
        pts = cv2.boxPoints(rect)
        e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
        ax = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        u = ax / (np.linalg.norm(ax) + 1e-9)
        x, y, w, h = cv2.boundingRect(c)
        bands.append(dict(box=(x, y, x + w, y + h), c=np.array([cx, cy]), long=max(rw, rh),
                          short=min(rw, rh), u=u))
    return bands


def _neighbors(a, b):
    """Deux bandes consécutives d'un passage : parallèles, alignées côte à côte, espacées."""
    if abs(float(a["u"] @ b["u"])) < 0.82:                      # écart d'orientation < ~35°
        return False
    if not (0.4 <= a["long"] / b["long"] <= 2.5):
        return False
    d = b["c"] - a["c"]
    along = abs(float(d @ a["u"]))
    across = abs(float(d @ np.array([-a["u"][1], a["u"][0]])))
    sa, sb = a["short"], b["short"]
    return along <= 0.5 * min(a["long"], b["long"]) and 0.4 * (sa + sb) <= across <= 5 * max(sa, sb) + 6


def group_bands(bands, p: Params):
    """Regroupe les bandes voisines (union-find) puis valide chaque groupe."""
    n = len(bands)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _neighbors(bands[i], bands[j]):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(bands[i])
    out = []
    for g in groups.values():
        if len(g) < p.min_bands:
            continue
        C = np.array([b["c"] for b in g])
        # les centres doivent être alignés (droite ajustée par ACP)
        ctr = C - C.mean(0)
        _, _, vt = np.linalg.svd(ctr, full_matrices=False)
        axis = vt[0]
        resid = np.abs(ctr @ np.array([-axis[1], axis[0]]))
        if resid.max() > 0.3 * np.median([b["long"] for b in g]):
            continue
        t = np.sort(ctr @ axis)
        gaps = np.diff(t)
        if gaps.min() <= 1 or gaps.max() / gaps.min() > p.max_gap_ratio:
            continue
        x1, y1 = min(b["box"][0] for b in g), min(b["box"][1] for b in g)
        x2, y2 = max(b["box"][2] for b in g), max(b["box"][3] for b in g)
        out.append(dict(type="crosswalk", box=[x1, y1, x2, y2], n_bands=len(g), score=min(1.0, len(g) / 5)))
    return out


def detect_crosswalks(den, gray, p: Params):
    m = white_mask(den, gray, p)
    mh, mv = split_masks(m)
    bands_h, bands_v = extract_bands(mh, p), extract_bands(mv, p)
    bands = bands_h + bands_v
    groups = group_bands(bands_h, p) + group_bands(bands_v, p)
    g0 = cv2.cvtColor(den, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kept = []
    for gr in groups:                       # contraste peinture / fond : écarte clôtures, rambardes...
        x1, y1, x2, y2 = gr["box"]
        sub, sm = g0[y1:y2, x1:x2], m[y1:y2, x1:x2] > 0
        if sm.sum() == 0 or (~sm).sum() == 0 or sub[sm].mean() / max(1.0, sub[~sm].mean()) >= p.min_contrast:
            kept.append(gr)
    groups = kept
    groups.sort(key=lambda d: -d["n_bands"])
    keep = []
    for d in groups:
        if all(iou(d["box"], k["box"]) < 0.3 for k in keep):
            keep.append(d)
    return keep, m, [b["box"] for b in bands]


# ----------------------------------------------------------------- utilitaires
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detect(bgr, p: Params = None, debug=False):
    """Point d'entrée. Retourne la liste des détections dans le repère de l'image d'origine."""
    p = p or Params()
    small, den, gray = preprocess(bgr, p)
    lights = detect_lights(den, p)
    cws, wmask, bands = detect_crosswalks(den, gray, p)
    dets = lights + cws
    s = bgr.shape[1] / small.shape[1]
    for d in dets:
        d["box"] = [float(v * s) for v in d["box"]]
    if debug:
        return dets, dict(small=small, den=den, gray=gray, white=wmask, bands=bands,
                          color_masks=color_masks(den), scale=s)
    return dets
