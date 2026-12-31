"""Outil d'annotation manuelle (vérité terrain) pour vos PROPRES images réelles.

Usage : python src/annotate_tool.py --images data/real/images --out data/real/annotations.json

Pour chaque image : on enchaîne des boîtes à la souris (ENTRÉE valide, ÉCHAP termine l'image),
puis on choisit la classe au clavier :
    c = passage piéton   r = feu rouge   o = feu orange   g = feu vert   x = annuler la boîte
Un fichier JSON est (ré)écrit après chaque image, et les images déjà faites sont ignorées.
La condition (day/night/rain...) est demandée une fois par image.
"""
import argparse
import json
import os

import cv2

KEYS = {ord("c"): ("crosswalk", None), ord("r"): ("light", "red"),
        ord("o"): ("light", "orange"), ord("g"): ("light", "green")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ann = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for f in sorted(os.listdir(a.images)):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")) or f in ann:
            continue
        img = cv2.imread(os.path.join(a.images, f))
        H, W = img.shape[:2]
        sc = 1000 / W if W > 1000 else 1.0
        view = cv2.resize(img, None, fx=sc, fy=sc)
        objs = []
        print(f"\n== {f} == (ÉCHAP sans boîte = image suivante)")
        while True:
            r = cv2.selectROI("Annotation", view, showCrosshair=False)
            if r[2] == 0 or r[3] == 0:
                break
            print("classe ? c/r/o/g (x = annuler)")
            k = cv2.waitKey(0)
            if k not in KEYS:
                continue
            t, col = KEYS[k]
            x, y, w, h = [v / sc for v in r]
            o = {"type": t, "box": [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)]}
            if col:
                o["color"] = col
            objs.append(o)
            cv2.rectangle(view, (r[0], r[1]), (r[0] + r[2], r[1] + r[3]), (0, 255, 0), 2)
        cond = input("condition (day/shadow/dusk/night/rain/faded) [day] : ").strip() or "day"
        ann[f] = {"condition": cond, "objects": objs}
        json.dump(ann, open(a.out, "w"), indent=1)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
