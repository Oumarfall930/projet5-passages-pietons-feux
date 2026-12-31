"""Interface web : téléverser une image, lancer la détection, voir et télécharger le résultat.

Lancement (depuis la racine du projet) :  streamlit run src/interface.py
Prototype pédagogique : ne jamais l'utiliser pour autoriser une traversée réelle.
"""
import os
import sys
from dataclasses import replace

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from annotate import draw_detections
from detector import Params, detect

st.set_page_config(page_title="Passages piétons et feux", layout="wide")
st.title("Détection des passages piétons et des feux de signalisation")
st.warning("Prototype pédagogique. Il ne doit pas être utilisé pour décider de traverser : "
           "il peut manquer un feu ou en inventer un.")

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Paramètres")
    blur = st.selectbox("Débruitage", ["gaussian", "median", "none"], index=0,
                        format_func=lambda k: {"gaussian": "Filtre gaussien", "median": "Filtre médian", "none": "Aucun"}[k])
    clahe = st.checkbox("Égalisation CLAHE (passages)", value=True)
    housing = st.checkbox("Contrôle du boîtier sombre (feux)", value=True)
    hv = st.slider("Seuil de luminosité du boîtier", 40, 130, 75)
    min_bands = st.slider("Nombre minimal de bandes d'un passage", 2, 6, 3)
    show_steps = st.checkbox("Afficher les étapes intermédiaires", value=True)
    st.caption("Valeurs par défaut = celles du rapport.")

params = replace(Params(), blur=blur, use_clahe=clahe, check_housing=housing,
                 housing_dark_v=float(hv), min_bands=min_bands)

# ---------------------------------------------------------------- choix de l'image
col_up, col_demo = st.columns([2, 1])
with col_up:
    up = st.file_uploader("Téléversez une image (JPG, PNG)", type=["jpg", "jpeg", "png", "bmp", "webp"])
demo_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic", "images")
demo = None
with col_demo:
    if os.path.isdir(demo_dir):
        names = sorted(f for f in os.listdir(demo_dir) if f.endswith(".jpg"))
        demo = st.selectbox("…ou une image de démonstration", ["(aucune)"] + names)

img = None
label = ""
if up is not None:
    img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    label = up.name
    if img is None:
        st.error("Image illisible. Essayez un autre fichier.")
elif demo and demo != "(aucune)":
    img = cv2.imread(os.path.join(demo_dir, demo))
    label = demo

if img is None:
    st.info("Téléversez une image pour lancer la détection.")
    st.stop()

# ---------------------------------------------------------------- traitement
dets, dbg = detect(img, params, debug=True)
out = draw_detections(img, dets)
rgb = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2RGB)

c1, c2 = st.columns(2)
c1.subheader("Image d'origine")
c1.image(rgb(img))
c2.subheader("Résultat annoté")
c2.image(rgb(out))

n_cw = [d for d in dets if d["type"] == "crosswalk"]
lights = [d for d in dets if d["type"] == "light"]
m1, m2 = st.columns(2)
m1.metric("Passages piétons détectés", len(n_cw))
m2.metric("Feux détectés", len(lights))

names_fr = {"red": "rouge", "orange": "orange", "green": "vert"}
rows = [{"Objet": "Passage piéton", "Détail": f"{d['n_bands']} bandes",
         "Boîte (x1, y1, x2, y2)": [int(v) for v in d["box"]]} for d in n_cw]
rows += [{"Objet": "Feu", "Détail": names_fr[d["color"]],
          "Boîte (x1, y1, x2, y2)": [int(v) for v in d["box"]]} for d in lights]
if rows:
    st.dataframe(rows, hide_index=True)
else:
    st.write("Aucun objet détecté.")

ok, buf = cv2.imencode(".png", out)
if ok:
    st.download_button("Télécharger l'image annotée", buf.tobytes(),
                       file_name=f"annote_{os.path.splitext(label)[0]}.png", mime="image/png")

# ---------------------------------------------------------------- étapes intermédiaires
if show_steps:
    st.subheader("Étapes de la chaîne de traitement")
    cm = dbg["color_masks"]
    comb = np.zeros((*dbg["small"].shape[:2], 3), np.uint8)
    comb[cm["red"] > 0] = (40, 40, 255)
    comb[cm["orange"] > 0] = (0, 150, 255)
    comb[cm["green"] > 0] = (60, 200, 60)
    s1, s2, s3 = st.columns(3)
    s1.image(rgb(dbg["den"]), caption="1. Image débruitée")
    s2.image(comb[:, :, ::-1], caption="2. Segmentation HSV (rouge, orange, vert)")
    s3.image(dbg["white"], caption="3. Blanc + top-hat (passages)")
