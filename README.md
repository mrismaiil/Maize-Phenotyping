# Maize Phenotyping AI

Automated grading of two maize seedling DUS characteristics from RGB images:

- first-leaf **tip shape** (5 notes)
- first-leaf **sheath anthocyanin coloration** (9 notes)

Three models are run for each characteristic: **RF-Enhanced** (Random Forest), **XGB-SMOTE** (XGBoost) and
**LGB-SMOTE** (LightGBM). The tool returns the predicted note and a confidence score (the probability of the
predicted note) for each model, in an editable table that can be exported as CSV or Excel.

Live application: https://maize-phenotyping-mrismail.streamlit.app
(Streamlit Community Cloud apps go to sleep after a period of inactivity; click the button on the page to restart it.)

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit application (pre-processing and feature extraction identical to the training script) |
| `maize_dus_repeated_cv.py` | Training and evaluation script (10 repeated stratified splits, tuning, statistics, final models) |
| `requirements.txt` | Library versions |
| `tipshape_rf_new.pkl`, `Tip_Shape_XGB_SMOTE_v3.joblib`, `Tip_Shape_LGB_SMOTE_v3.joblib` | Tip-shape models |
| `anthocyanin_rf_new.pkl`, `Anthocyanin_XGB_SMOTE_v3.joblib`, `Anthocyanin_LGB_SMOTE_v3.joblib` | Anthocyanin models |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The models were trained with Python 3.13, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0,
imbalanced-learn 0.14.2 and OpenCV 4.14.0. Use the same scikit-learn version to load them.

## Image requirements

The tool is optimised for standardised DUS trial images: one seedling per image on a neutral grey background,
with even lighting. Tip-shape output is experimental (moderate agreement with examiners).

## Reproducing the results

Run `maize_dus_repeated_cv.py` in Google Colab with the image folders `TipShape_Grades` and
`Anthocyanin_Grades` (one sub-folder per note: `1`, `2`, ...). The script caches the extracted features, runs the
10 repeated splits and writes the tables, figures and final models.

## Citation

Yao, Z., Qiao, J., Li, J., Teng, C., Yang, X., Mao, J., Ismail, M.R., Liu, Y. Automated grading of maize seedling
DUS characteristics from RGB images: a Random Forest and gradient-boosting pipeline, class-imbalance analysis and
an open cloud-based tool. (manuscript submitted)

## Licence

MIT (add a LICENSE file).
