"""Application : détecte et annote passages piétons et feux tricolores.

Exemples :
    python src/app.py --input photo.jpg --output results/annotated
    python src/app.py --input data/synthetic/images --output results/annotated
    python src/app.py --input photo.jpg --show           # affichage à l'écran

Rappel : prototype pédagogique, NE PAS utiliser pour autoriser une traversée réelle.
"""
import argparse
import json
import os

import cv2

from annotate import draw_detections
from detector import Params, detect

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="image ou dossier d'images")
    ap.add_argument("--output", default="results/annotated")
    ap.add_argument("--show", action="store_true", help="afficher chaque résultat")
    a = ap.parse_args()

    files = ([os.path.join(a.input, f) for f in sorted(os.listdir(a.input)) if f.lower().endswith(EXT)]
             if os.path.isdir(a.input) else [a.input])
    os.makedirs(a.output, exist_ok=True)
    summary = {}
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print("Illisible :", f)
            continue
        dets = detect(img, Params())
        out = draw_detections(img, dets)
        name = os.path.basename(f)
        cv2.imwrite(os.path.join(a.output, name), out)
        summary[name] = [{k: (v if k != "box" else [round(x, 1) for x in v]) for k, v in d.items()
                          if k in ("type", "color", "box", "n_bands")} for d in dets]
        n_cw = sum(d["type"] == "crosswalk" for d in dets)
        lights = [d["color"] for d in dets if d["type"] == "light"]
        print(f"{name}: {n_cw} passage(s) piéton(s), feux : {lights if lights else 'aucun'}")
        if a.show:
            cv2.imshow("Resultat (touche pour continuer, q pour quitter)", out)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    with open(os.path.join(a.output, "detections.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
