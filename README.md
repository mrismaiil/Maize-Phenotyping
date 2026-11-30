# 🌽 Maize Phenotyping AI

An automated image-based tool for grading two key DUS (Distinctness, Uniformity, Stability) descriptors in maize seedlings:

- **First leaf tip shape** (Grades 1–5)
- **Anthocyanin coloration of the first leaf sheath** (Grades 1–9)

## 🚀 Live Tool

Access the web app here: [maize-phenotyping-mrismail.streamlit.app](https://maize-phenotyping-mrismail.streamlit.app)

## 📖 Overview

This tool uses **three independent machine learning models** for each trait, providing examiners with a consensus-based decision support system:

1. **Random Forest (RF)** – Trained on 50 engineered features (shape, color, texture).
2. **XGBoost with SMOTE (XGB-SMOTE)** – Gradient boosting with SMOTE oversampling for class imbalance.
3. **LightGBM with SMOTE (LGB-SMOTE)** – Fast gradient boosting with SMOTE oversampling.

The web app displays all three predictions side-by-side, allowing users to compare the models and make informed decisions.

## 📊 Model Performance

Performance is evaluated using two metrics:

- **AI1**: Exact match between model prediction and manual grade.
- **AI2**: Prediction within ±1 grade of the manual grade (the standard "1-code difference" acceptance criterion for DUS).

### Final manuscript results (held-out test set, 20% stratified split)

| Trait | Model | AI1 (Exact) | AI2 (Within 1) | Quadratic κ |
|-------|-------|-------------|----------------|-------------|
| First leaf tip shape (1–5) | RF-Enhanced | 53.17% | 94.40% | 0.469 |
| First leaf tip shape (1–5) | XGB-SMOTE | 49.63% | 94.85% | 0.469 |
| First leaf tip shape (1–5) | LGB-SMOTE | 48.01% | 93.96% | 0.445 |
| Anthocyanin coloration (1–9) | RF-Enhanced | 33.85% | 72.15% | 0.558 |
| Anthocyanin coloration (1–9) | XGB-SMOTE | 34.62% | 71.85% | 0.612 |
| Anthocyanin coloration (1–9) | LGB-SMOTE | 35.38% | 72.62% | 0.629 |

*These values reflect the final models after the addition of rare-grade images (grades 1, 4, and 5 for tip shape; grades 1, 2, 4, and 9 for anthocyanin) to address class imbalance.*

## 📁 Dataset

- **3,395** maize seedling images for tip shape and **3,249** for anthocyanin coloration, collected from DUS trials (2024–2025).
- Graded by expert testers following **GB/T 19557.24-2018** guidelines.
- One representative seedling per variety (no repeated varieties across the dataset).

## 🛠️ How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
