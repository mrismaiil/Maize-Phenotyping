# 🌽 Maize Phenotyping AI

## 📊 Model Performance

Performance is evaluated using two metrics:

- **AI1**: Exact match between model prediction and manual grade
- **AI2**: Prediction within ±1 grade of the manual grade (the standard "1-code difference" acceptance criterion for DUS)

### Final manuscript results (held-out test set, 20% stratified split)

| Trait | Model | AI1 (Exact) | AI2 (Within 1) | Quadratic κ |
|-------|-------|-------------|----------------|-------------|
| First leaf tip shape (1–5) | RF-Enhanced | 52.55% | 93.76% | 0.010 |
| First leaf tip shape (1–5) | RF-SMOTE | 43.02% | 85.71% | 0.170 |
| Anthocyanin coloration (1–9) | RF-Enhanced | 35.90% | 75.08% | 0.644 |
| Anthocyanin coloration (1–9) | RF-SMOTE | 30.82% | 69.84% | 0.645 |

*These are the values reported in the manuscript. Earlier preliminary figures (AI1 78.75% / AI2 95.05% for tip shape and 62.46% / 81.95% for anthocyanin) were obtained on a non-recalibrated dataset and are superseded by the final values above.*

## 📁 Dataset

- **3,045** maize seedling images for tip shape and **3,047** for anthocyanin coloration, collected from DUS trials (2024–2025)
- Graded by expert testers following **GB/T 19557.24-2018** guidelines
- One representative seedling per variety (no repeated varieties across the dataset)
