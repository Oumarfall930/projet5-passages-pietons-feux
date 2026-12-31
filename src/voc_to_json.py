"""Convertit des annotations Pascal VOC (export Roboflow) vers le format JSON du projet.

Usage : python src/voc_to_json.py --xml-dir data/roboflow/train --out data/real/annotations.json

Adaptez le dictionnaire MAPPING aux noms de classes du jeu de données téléchargé
(ils varient d'un jeu à l'autre : "crosswalk", "red", "green", "traffic light red"...).
Les classes absentes du dictionnaire sont ignorées (voitures, piétons, etc.).
"""
import argparse
import glob
import json
import os
import xml.etree.ElementTree as ET

MAPPING = {
    "crosswalk": ("crosswalk", None),
    "zebra": ("crosswalk", None),
    "red": ("light", "red"),
    "red_light": ("light", "red"),
    "green": ("light", "green"),
    "green_light": ("light", "green"),
    "yellow": ("light", "orange"),
    "orange": ("light", "orange"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ann, unknown = {}, set()
    for xml in sorted(glob.glob(os.path.join(a.xml_dir, "*.xml"))):
        root = ET.parse(xml).getroot()
        fname = root.findtext("filename")
        objs = []
        for o in root.iter("object"):
            name = o.findtext("name").strip().lower()
            if name not in MAPPING:
                unknown.add(name)
                continue
            t, col = MAPPING[name]
            bb = o.find("bndbox")
            box = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            d = {"type": t, "box": box}
            if col:
                d["color"] = col
            objs.append(d)
        ann[fname] = {"condition": "unknown", "objects": objs}
    json.dump(ann, open(a.out, "w"), indent=1)
    print(f"{len(ann)} images converties. Classes ignorées : {sorted(unknown)}")


if __name__ == "__main__":
    main()
