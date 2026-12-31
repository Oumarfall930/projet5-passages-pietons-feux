"""Produit les figures et tableaux du rapport (ablation, conditions, matrice de confusion,
chaîne de traitement, histogrammes HSV, exemples de réussites et d'échecs).

Usage : python src/make_figures.py   (depuis la racine du projet)
"""
import json
import os
from dataclasses import replace

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from annotate import draw_detections
from detector import Params, detect, preprocess, color_masks, white_mask, split_masks, extract_bands
from evaluate import run_eval, match

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "data/synthetic/images")
GT = json.load(open(os.path.join(ROOT, "data/synthetic/annotations.json")))
SPLIT = json.load(open(os.path.join(ROOT, "data/synthetic/split.json")))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def rgb(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ 1. ablation
def ablation():
    full = Params()
    cfgs = {
        "A. Référence\n(sans prétraitement)": replace(full, blur="none", use_clahe=False, use_tophat=False,
                                                    check_housing=False, min_contrast=0.0),
        "B. + filtre\ngaussien + CLAHE": replace(full, use_tophat=False, check_housing=False, min_contrast=0.0),
        "C. + top-hat": replace(full, check_housing=False, min_contrast=0.0),
        "D. + contrôles de\ncontexte (complet)": full,
    }
    res = {}
    for k, p in cfgs.items():
        res[k] = run_eval(IMG, GT, SPLIT["test"], p)
    json.dump({k.replace("\n", " "): {t: res[k][t] for t in ("crosswalk", "light")} for k in res},
              open(os.path.join(OUT, "ablation.json"), "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for a, t, title in zip(ax, ["light", "crosswalk"], ["Feux tricolores", "Passages piétons"]):
        x = np.arange(len(cfgs))
        w = 0.27
        for i, (m, c) in enumerate([("precision", "#4C78A8"), ("recall", "#F58518"), ("f1", "#54A24B")]):
            vals = [res[k][t][m] for k in cfgs]
            a.bar(x + (i - 1) * w, vals, w, label={"precision": "Précision", "recall": "Rappel", "f1": "F1"}[m], color=c)
        a.set_xticks(x)
        a.set_xticklabels([k.split("\n")[0].split(".")[0] for k in cfgs])
        a.set_title(title)
        a.set_ylim(0, 1.05)
    ax[0].set_ylabel("Score (jeu de test)")
    ax[1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_ablation.png"), dpi=170)
    plt.close(fig)
    return res


# ------------------------------------------------------------------ 2. conditions + confusion
def conditions_and_confusion():
    res = run_eval(IMG, GT, SPLIT["test"], Params(), keep_preds=True)
    preds = res.pop("_preds")
    json.dump(res, open(os.path.join(OUT, "metrics_test.json"), "w"), indent=1)
    res_tr = run_eval(IMG, GT, SPLIT["train"], Params())
    json.dump(res_tr, open(os.path.join(OUT, "metrics_train.json"), "w"), indent=1)
    # conditions : on cumule apprentissage + test pour avoir des effectifs lisibles (voir rapport)
    allres = run_eval(IMG, GT, sorted(GT), Params())
    json.dump(allres, open(os.path.join(OUT, "metrics_all.json"), "w"), indent=1)
    pc = allres["per_condition"]
    conds = ["day", "shadow", "dusk", "night", "rain", "faded"]
    names = {"day": "Jour", "shadow": "Ombre", "dusk": "Crépuscule", "night": "Nuit", "rain": "Pluie", "faded": "Peinture\nusée"}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(conds))
    ax.bar(x - 0.2, [pc[c]["light"]["f1"] for c in conds], 0.4, label="Feux", color="#E45756")
    ax.bar(x + 0.2, [pc[c]["crosswalk"]["f1"] for c in conds], 0.4, label="Passages piétons", color="#4C78A8")
    ax.set_xticks(x)
    ax.set_xticklabels([names[c] for c in conds])
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_conditions.png"), dpi=170)
    plt.close(fig)
    # matrice de confusion des couleurs (apprentissage + test)
    conf = np.array(allres["color_confusion"])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(conf, cmap="Blues")
    lab = ["Rouge", "Orange", "Vert"]
    ax.set_xticks(range(3))
    ax.set_xticklabels(lab)
    ax.set_yticks(range(3))
    ax.set_yticklabels(lab)
    ax.set_xlabel("Couleur prédite")
    ax.set_ylabel("Couleur réelle")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, conf[i, j], ha="center", va="center", color="white" if conf[i, j] > conf.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_confusion.png"), dpi=170)
    plt.close(fig)
    return res, preds, allres


# ------------------------------------------------------------------ 3. chaîne de traitement
def pipeline_figure(preds):
    p = Params()
    pick = None
    for n in SPLIT["test"]:
        g = GT[n]["objects"]
        if any(o["type"] == "crosswalk" for o in g) and any(o["type"] == "light" for o in g):
            d = preds[n]
            if (match([o for o in g if o["type"] == "crosswalk"], [x for x in d if x["type"] == "crosswalk"])[0]
                    and match([o for o in g if o["type"] == "light"], [x for x in d if x["type"] == "light"])[0]):
                pick = n
                break
    pick = pick or SPLIT["test"][0]
    img = cv2.imread(os.path.join(IMG, pick))
    small, den, gray = preprocess(img, p)
    cm = color_masks(den)
    comb = np.zeros((*small.shape[:2], 3), np.uint8)
    comb[cm["red"] > 0] = (40, 40, 255)
    comb[cm["orange"] > 0] = (0, 150, 255)
    comb[cm["green"] > 0] = (60, 200, 60)
    wm = white_mask(den, gray, p)
    mh, mv = split_masks(wm)
    bands = cv2.cvtColor(mh | mv, cv2.COLOR_GRAY2BGR)
    for b in extract_bands(mh, p) + extract_bands(mv, p):
        x1, y1, x2, y2 = b["box"]
        cv2.rectangle(bands, (x1, y1), (x2, y2), (0, 0, 255), 1)
    result = draw_detections(img, preds[pick])
    tiles = [("1. Image d'origine", img), ("2. Filtre gaussien", den),
             ("3. Segmentation HSV (feux)", comb), ("4. Blanc + top-hat", cv2.cvtColor(wm, cv2.COLOR_GRAY2BGR)),
             ("5. Bandes retenues (contours)", bands), ("6. Résultat annoté", result)]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6))
    for a, (t, im) in zip(axs.ravel(), tiles):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        a.set_title(t, fontsize=10)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_pipeline.png"), dpi=170)
    plt.close(fig)
    return pick


# ------------------------------------------------------------------ 4. histogrammes HSV des lampes
def hue_histograms():
    hues = {"red": [], "orange": [], "green": []}
    for n in SPLIT["train"]:
        hsv = None
        for o in GT[n]["objects"]:
            if o["type"] != "light":
                continue
            if hsv is None:
                hsv = cv2.cvtColor(cv2.imread(os.path.join(IMG, n)), cv2.COLOR_BGR2HSV)
            x1, y1, x2, y2 = [int(v) for v in o["box"]]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            r = max(2, (x2 - x1) // 4)
            patch = hsv[cy - r:cy + r, cx - r:cx + r].reshape(-1, 3)
            patch = patch[(patch[:, 1] > 60) & (patch[:, 2] > 150)]
            hues[o["color"]] += patch[:, 0].tolist()
    fig, ax = plt.subplots(figsize=(7.5, 3))
    for k, c, lab in [("red", "#E45756", "Rouge"), ("orange", "#F58518", "Orange"), ("green", "#54A24B", "Vert")]:
        ax.hist(hues[k], bins=np.arange(0, 181, 2), color=c, alpha=0.85, label=lab)
    ax.set_xlabel("Teinte H (OpenCV, 0-179)")
    ax.set_ylabel("Pixels")
    ax.set_title("Teinte des lampes allumées : le rouge occupe les deux extrémités")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_hue_hist.png"), dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 5. galeries
def galleries(preds):
    ok, bad = [], []
    for n in SPLIT["test"]:
        g, d = GT[n]["objects"], preds[n]
        if not g and not d:
            continue
        perfect = True
        for t in ("crosswalk", "light"):
            gs = [o for o in g if o["type"] == t]
            ps = [x for x in d if x["type"] == t]
            pairs, _, _ = match(gs, ps)
            if len(pairs) != len(gs) or len(pairs) != len(ps):
                perfect = False
        (ok if perfect else bad).append(n)

    def grid(names, fname, title_fn):
        names = names[:6]
        fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.8))
        for a in axs.ravel():
            a.axis("off")
        for a, n in zip(axs.ravel(), names):
            img = cv2.imread(os.path.join(IMG, n))
            out = draw_detections(img, preds[n], disclaimer=False)
            for o in GT[n]["objects"]:
                x1, y1, x2, y2 = [int(v) for v in o["box"]]
                cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
            a.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            a.set_title(title_fn(n), fontsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname), dpi=160)
        plt.close(fig)

    cn = {"day": "jour", "shadow": "ombre", "dusk": "crépuscule", "night": "nuit", "rain": "pluie", "faded": "peinture usée"}
    grid(ok, "fig_success.png", lambda n: f"{n} ({cn[GT[n]['condition']]}) : détection correcte")

    def why(n):
        g, d = GT[n]["objects"], preds[n]
        msgs = []
        for t, nm in (("crosswalk", "passage"), ("light", "feu")):
            gs = [o for o in g if o["type"] == t]
            ps = [x for x in d if x["type"] == t]
            pairs, _, _ = match(gs, ps)
            if len(gs) - len(pairs) > 0:
                msgs.append(f"{nm} manqué")
            if len(ps) - len(pairs) > 0:
                msgs.append(f"faux {nm}")
        return f"{n} ({cn[GT[n]['condition']]}) : " + ", ".join(msgs)

    grid(bad, "fig_failures.png", why)
    return ok, bad


def main():
    abl = ablation()
    res, preds, allres = conditions_and_confusion()
    pick = pipeline_figure(preds)
    hue_histograms()
    ok, bad = galleries(preds)
    print("Figure pipeline :", pick, "| réussites test :", len(ok), "| échecs test :", len(bad))
    for k, v in abl.items():
        print(k.replace("\n", " "), "| feux F1=%.2f | passages F1=%.2f" % (v["light"]["f1"], v["crosswalk"]["f1"]))


if __name__ == "__main__":
    main()
