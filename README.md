# Projet 5 — Détection des passages piétons et des feux de signalisation

Traitement d'image et inclusion sociétale. Méthodes classiques (OpenCV, NumPy, imutils), sans apprentissage profond.

> **Prototype pédagogique : il ne doit jamais être utilisé comme système de sécurité pour autoriser une traversée réelle.**
> L'application n'affiche jamais « vous pouvez traverser » : elle localise et annote seulement.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation rapide
```bash
# Annoter une image ou un dossier
python src/app.py --input data/synthetic/images --output results/annotated
python src/app.py --input ma_photo.jpg --show

# Évaluer (précision, rappel, F1 à IoU >= 0,5, matrice de confusion des couleurs)
python src/evaluate.py --images data/synthetic/images --gt data/synthetic/annotations.json \
       --split data/synthetic/split.json --subset test

# Régénérer toutes les figures du rapport (ablation, conditions, exemples...)
python src/make_figures.py
```

## Contenu
| Fichier | Rôle |
|---|---|
| `src/detector.py` | Chaîne de détection (prétraitement, HSV, top-hat, contours, regroupement) et paramètres (`Params`) |
| `src/annotate.py` | Dessin des boîtes et étiquettes, avertissement de sécurité |
| `src/app.py` | Application en ligne de commande |
| `src/evaluate.py` | Appariement par IoU, P/R/F1, confusion des couleurs, résultats par condition |
| `src/generate_synthetic.py` | Génère 160 scènes synthétiques avec vérité terrain (graine fixée) |
| `src/annotate_tool.py` | Outil d'annotation manuelle de **vos images réelles** |
| `src/voc_to_json.py` | Conversion d'annotations Pascal VOC (Roboflow) vers notre format JSON |
| `src/make_figures.py` | Produit les figures et métriques du rapport dans `results/` |
| `data/synthetic/` | Images, `annotations.json`, `split.json` (70 % apprentissage / 30 % test) |
| `results/` | Images annotées, métriques JSON, figures |

## Évaluer sur des images réelles (à faire avant le rendu)
Les résultats fournis ont été obtenus sur des **scènes synthétiques**. Pour des chiffres représentatifs :
1. Placez vos photos dans `data/real/images/` (ou téléchargez un jeu public : ImVisible, Mendeley, Roboflow Universe ; notez la licence).
2. Annotez-les : `python src/annotate_tool.py --images data/real/images --out data/real/annotations.json`
   (ou convertissez un export VOC avec `voc_to_json.py`).
3. Évaluez : `python src/evaluate.py --images data/real/images --gt data/real/annotations.json --subset all`
4. Gardez ~30 % des images uniquement pour le test ; réglez les seuils de `Params` sur le reste.

## Format des annotations
```json
{"image.jpg": {"condition": "day",
  "objects": [{"type": "crosswalk", "box": [x1, y1, x2, y2]},
              {"type": "light", "color": "red", "box": [x1, y1, x2, y2]}]}}
```
Un feu est annoté par la boîte de la **lampe allumée** ; un passage par la boîte englobant ses bandes visibles.

## Limites connues
Voir le rapport : manque de robustesse sous la pluie pour les feux, passages partiellement masqués par des véhicules,
bandes lointaines trop fines, peinture très usée. Seuils réglés sur le jeu d'apprentissage uniquement.

## Interface web de test
```bash
streamlit run src/interface.py
```
Permet de téléverser une image, de régler les paramètres, de voir les étapes intermédiaires et de télécharger le résultat annoté.

## Interface web de test
```bash
streamlit run src/interface.py
```
Permet de téléverser une image, de régler les paramètres, de voir les étapes intermédiaires et de télécharger le résultat annoté.
