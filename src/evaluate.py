"""Évaluation : précision, rappel, F1 (IoU >= 0,5) et matrice de confusion des couleurs.

Usage : python src/evaluate.py --images data/synthetic/images --gt data/synthetic/annotations.json \
            --split data/synthetic/split.json --subset test
"""
import argparse
import json
import os

import cv2
import numpy as np

from detector import Params, detect, iou

COLORS = ["red", "orange", "green"]


def match(gts, preds, thr=0.5):
    """Appariement glouton GT <-> prédictions (même type), triées par score."""
    preds = sorted(preds, key=lambda d: -d.get("score", 0))
    used, pairs = set(), []
    for pi, pr in enumerate(preds):
        best, bj = 0, None
        for gj, g in enumerate(gts):
            if gj in used or g["type"] != pr["type"]:
                continue
            v = iou(g["box"], pr["box"])
            if v > best:
                best, bj = v, gj
        if bj is not None and best >= thr:
            used.add(bj)
            pairs.append((bj, pi, best))
    return pairs, preds, used


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def run_eval(images_dir, gt, names, params=None, thr=0.5, keep_preds=False):
    params = params or Params()
    cnt = {t: dict(tp=0, fp=0, fn=0) for t in ["crosswalk", "light"]}
    conf = np.zeros((3, 3), int)
    per_cond = {}
    ious = {"crosswalk": [], "light": []}
    img_cw = dict(tp=0, fp=0, fn=0, tn=0)
    all_preds = {}
    for n in names:
        img = cv2.imread(os.path.join(images_dir, n))
        dets = detect(img, params)
        all_preds[n] = dets
        g = gt[n]["objects"]
        cond = gt[n].get("condition", "unknown")
        pc = per_cond.setdefault(cond, {t: dict(tp=0, fp=0, fn=0) for t in ["crosswalk", "light"]})
        for t in ["crosswalk", "light"]:
            gts = [o for o in g if o["type"] == t]
            prs = [d for d in dets if d["type"] == t]
            pairs, prs_sorted, used = match(gts, prs, thr)
            tp = len(pairs)
            for c in (cnt[t], pc[t]):
                c["tp"] += tp
                c["fp"] += len(prs) - tp
                c["fn"] += len(gts) - tp
            ious[t] += [v for _, _, v in pairs]
            if t == "light":
                for gj, pi, _ in pairs:
                    conf[COLORS.index(gts[gj]["color"]), COLORS.index(prs_sorted[pi]["color"])] += 1
            else:
                has_gt, has_pr = len(gts) > 0, len(prs) > 0
                img_cw["tp"] += has_gt and has_pr
                img_cw["fn"] += has_gt and not has_pr
                img_cw["fp"] += has_pr and not has_gt
                img_cw["tn"] += (not has_gt) and (not has_pr)
    res = {}
    for t in cnt:
        p, r, f = prf(**cnt[t])
        res[t] = dict(**cnt[t], precision=p, recall=r, f1=f, mean_iou=float(np.mean(ious[t])) if ious[t] else 0.0)
    res["color_confusion"] = conf.tolist()
    res["color_accuracy"] = float(np.trace(conf) / conf.sum()) if conf.sum() else 0.0
    res["image_level_crosswalk"] = {k: int(v) for k, v in img_cw.items()}
    res["per_condition"] = {c: {t: dict(zip(["precision", "recall", "f1"], prf(**v[t]))) | v[t] for t in v}
                            for c, v in per_cond.items()}
    if keep_preds:
        res["_preds"] = all_preds
    return res


def print_report(res):
    for t in ["crosswalk", "light"]:
        r = res[t]
        print(f"{t:10s} TP={r['tp']:3d} FP={r['fp']:3d} FN={r['fn']:3d}  "
              f"P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1']:.2f} IoU moyen={r['mean_iou']:.2f}")
    print("Précision de la couleur (feux bien localisés) :", f"{res['color_accuracy']:.2f}")
    print("Matrice de confusion (lignes=vrai, colonnes=prédit ; rouge/orange/vert) :")
    for row in res["color_confusion"]:
        print("  ", row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--subset", default="test", choices=["train", "test", "all"])
    ap.add_argument("--out", default=None, help="fichier JSON de sortie")
    a = ap.parse_args()
    gt = json.load(open(a.gt))
    if a.split and a.subset != "all":
        names = json.load(open(a.split))[a.subset]
    else:
        names = sorted(gt)
    res = run_eval(a.images, gt, names)
    print(f"{len(names)} images ({a.subset})")
    print_report(res)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
