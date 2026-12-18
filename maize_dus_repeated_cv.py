# ============================================================
# MAIZE DUS: REPEATED STRATIFIED SPLITS + NESTED TUNING (FINAL)
# Traits : Tip shape (grades 1-5), Anthocyanin (grades 1-9)
# Models : RF-Enhanced, XGB-SMOTE, LGB-SMOTE
# Design :
#   - REPEATS independent stratified 80/20 splits (one image = one variety)
#   - hyper-parameters tuned ONLY inside each training set (inner CV,
#     SMOTE applied inside the inner folds); the test part is never used
#   - metrics: AI1, AI2, quadratic-weighted kappa, balanced accuracy,
#     macro-F1, per-grade recall -> mean +/- SD over repeats
#   - two decodings: argmax (standard) and ordinal-median (extra)
#   - pooled confusion matrices -> Figs. 6 and 7
#   - final models trained on all varieties -> saved for the web tool
#   - CHECKPOINTS: progress is saved to Drive after every repeat; if Colab
#     disconnects, run the cell again and it resumes where it stopped
# Paste into a Google Colab cell and run.
# ============================================================

from google.colab import drive, files

drive.mount('/content/drive', force_remount=True)

!pip install opencv-python scikit-learn imbalanced-learn xgboost lightgbm pandas numpy matplotlib seaborn tqdm Pillow openpyxl scipy joblib -q

import os, time, warnings
import cv2
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from scipy.stats import wilcoxon

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RandomizedSearchCV)
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, make_scorer)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
REPEATS = 10          # number of independent 80/20 splits (use 2 for a quick test)
N_ITER = 6            # random-search candidates per model per split
INNER_CV = 3          # inner folds used for tuning
BASE_SEED = 100
# Names shown in the figure titles only (the internal trait names must stay
# unchanged, otherwise the saved checkpoints would be ignored and everything re-run)
DISPLAY_NAMES = {'Tip Shape': 'First-Leaf Apex (Tip) Shape',
                 'Anthocyanin': 'First-Leaf Sheath Anthocyanin Coloration'}
MODELS = ['RF-Enhanced', 'XGB-SMOTE', 'LGB-SMOTE']

SAVE_DIR = '/content/drive/MyDrive/Article_Update_2026/RepeatedCV'
TIP_PATH = '/content/drive/MyDrive/TipShape_Grades'
ANTHO_PATH = '/content/drive/MyDrive/Anthocyanin_Grades'

# Red-sheath HSV thresholds for the anthocyanin crop.
# These are the thresholds of the final training script.
# The web app must use EXACTLY the same values.
RED_LO1, RED_HI1 = (0, 50, 50), (10, 255, 255)
RED_LO2, RED_HI2 = (160, 50, 50), (180, 255, 255)

# ------------------------------------------------------------
# 1. FEATURE EXTRACTION (same 50-value pipeline as before)
# ------------------------------------------------------------
def _shape_colour_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(50)
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = w / h if h != 0 else 0
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    solidity = area / hull_area if hull_area != 0 else 0
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [largest], -1, 255, -1)
    leaf_rgb = cv2.mean(img, mask=mask)[:3]
    hsv_leaf = cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), mask=mask)[:3]
    lab_leaf = cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), mask=mask)[:3]
    f = [area, perimeter, circularity, aspect_ratio, solidity, len(contours)]
    f.extend(leaf_rgb); f.extend(hsv_leaf); f.extend(lab_leaf)
    for i in range(3):
        px = img[:, :, i][mask == 255]
        if len(px) > 0:
            f.extend([np.percentile(px, 25), np.percentile(px, 50), np.percentile(px, 75)])
        else:
            f.extend([0, 0, 0])
    for i in range(3):
        hist = cv2.calcHist([img], [i], mask, [8], [0, 256]).flatten()
        tot = np.sum(hist)
        f.extend(hist / tot if tot > 0 else hist)
    f.append(lab_leaf[1])
    f = np.pad(f, (0, max(0, 50 - len(f))), 'constant', constant_values=0)
    return f[:50]


def extract_features_original(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    return _shape_colour_features(cv2.resize(img, (256, 256)))


def extract_features_red_crop(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (256, 256))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array(RED_LO1), np.array(RED_HI1))
    m2 = cv2.inRange(hsv, np.array(RED_LO2), np.array(RED_HI2))
    contours, _ = cv2.findContours(m1 + m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        pad = 10
        img = img[max(0, y - pad):min(img.shape[0], y + h + pad),
                  max(0, x - pad):min(img.shape[1], x + w + pad)]
    return _shape_colour_features(cv2.resize(img, (256, 256)))


def _wrap(args):
    p, g, fn = args
    return fn(p), g


def load_and_extract(folder, fn, cache_name):
    """Deterministic order; features cached on Drive."""
    cache = os.path.join(SAVE_DIR, cache_name)
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"Loaded cached features: {cache}")
        return d['X'], d['y']
    tasks = []
    for gf in sorted(os.listdir(folder)):
        gd = os.path.join(folder, gf)
        if os.path.isdir(gd) and gf.isdigit():
            for n in sorted(os.listdir(gd)):
                if n.lower().endswith(('.jpg', '.jpeg', '.png')):
                    tasks.append((os.path.join(gd, n), int(gf), fn))
    X, y = [], []
    with Pool(cpu_count()) as pool:
        for f, g in tqdm(pool.imap(_wrap, tasks, chunksize=16),
                         total=len(tasks), desc="Extracting"):
            if f is not None:
                X.append(f); y.append(g)
    X, y = np.array(X), np.array(y)
    os.makedirs(SAVE_DIR, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y)
    return X, y


# ------------------------------------------------------------
# 2. MODELS, TUNING, METRICS
# ------------------------------------------------------------
PARAM_SPACES = {
    'RF-Enhanced': {'clf__n_estimators': [200, 300, 500],
                    'clf__max_depth': [8, 12, 16, None],
                    'clf__min_samples_leaf': [1, 2, 4],
                    'clf__max_features': ['sqrt', 'log2']},
    'XGB-SMOTE': {'clf__n_estimators': [200, 300],
                  'clf__max_depth': [4, 6, 8],
                  'clf__learning_rate': [0.05, 0.1],
                  'clf__subsample': [0.8, 1.0],
                  'clf__colsample_bytree': [0.8, 1.0]},
    'LGB-SMOTE': {'clf__n_estimators': [200, 300],
                  'clf__max_depth': [4, 6, 8],
                  'clf__learning_rate': [0.05, 0.1],
                  'clf__num_leaves': [15, 31, 63],
                  'clf__colsample_bytree': [0.8, 1.0]},
}


def build(model, seed, k_neighbors):
    if model == 'RF-Enhanced':
        return ImbPipeline([('clf', RandomForestClassifier(random_state=seed, n_jobs=-1))])
    sm = ('smote', SMOTE(k_neighbors=k_neighbors, random_state=seed))
    if model == 'XGB-SMOTE':
        return ImbPipeline([sm, ('clf', xgb.XGBClassifier(
            random_state=seed, n_jobs=-1, eval_metric='mlogloss'))])
    return ImbPipeline([sm, ('clf', lgb.LGBMClassifier(
        random_state=seed, n_jobs=-1, verbose=-1))])


KAPPA = make_scorer(cohen_kappa_score, weights='quadratic')


def tune(model, X, y_fit, seed, k_neighbors):
    cv = StratifiedKFold(INNER_CV, shuffle=True, random_state=seed)
    rs = RandomizedSearchCV(build(model, seed, k_neighbors), PARAM_SPACES[model],
                            n_iter=N_ITER, cv=cv, scoring=KAPPA,
                            random_state=seed, n_jobs=1, refit=True)
    rs.fit(X, y_fit)
    return rs


def decode(proba, labels):
    labels = np.asarray(labels)
    arg = labels[proba.argmax(1)]
    med = labels[(proba.cumsum(1) >= 0.5).argmax(1)]     # ordinal median
    return {'argmax': arg, 'ordinal': med}


def compute_metrics(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tot = cm.sum(1)
    rec = np.divide(np.diag(cm), tot, out=np.zeros(len(labels)), where=tot != 0) * 100
    return {
        'AI1 (%)': accuracy_score(y_true, y_pred) * 100,
        'AI2 (%)': np.mean(np.abs(y_true - y_pred) <= 1) * 100,
        'Kappa': cohen_kappa_score(y_true, y_pred, weights='quadratic'),
        'Balanced accuracy (%)': rec.mean(),
        'Macro-F1': f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0),
    }, rec, cm


METRIC_COLS = ['AI1 (%)', 'AI2 (%)', 'Kappa', 'Balanced accuracy (%)', 'Macro-F1']


# ------------------------------------------------------------
# 3. ONE TRAIT: REPEATED SPLITS
# ------------------------------------------------------------
def run_trait(X, y, trait, is_antho, fig_tag):
    labels = list(range(1, 10)) if is_antho else [1, 2, 3, 4, 5]
    k_nn = 5 if is_antho else 3
    runs, recalls, pooled, params_log = [], [], {}, []
    t0 = time.time()

    # ---- checkpoint / resume ----
    os.makedirs(SAVE_DIR, exist_ok=True)
    ck = os.path.join(SAVE_DIR, f'checkpoint_{fig_tag}.pkl')
    sig = {'trait': trait, 'N_ITER': N_ITER, 'INNER_CV': INNER_CV, 'BASE_SEED': BASE_SEED,
           'MODELS': MODELS, 'RED': (RED_LO1, RED_HI1, RED_LO2, RED_HI2), 'n': len(y)}
    start = 0
    if os.path.exists(ck):
        try:
            st = joblib.load(ck)
            if st['sig'] == sig and st['done'] <= REPEATS:
                runs, recalls, pooled = st['runs'], st['recalls'], st['pooled']
                params_log, start = st['params_log'], st['done']
                print(f"[{trait}] resuming: {start} of {REPEATS} repeats already done")
            else:
                print(f"[{trait}] checkpoint found but settings differ -> starting fresh")
        except Exception as e:
            print(f"[{trait}] could not read checkpoint ({e}) -> starting fresh")

    for rep in range(start, REPEATS):
        seed = BASE_SEED + rep
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y)
        for m in MODELS:
            off = 1 if m == 'XGB-SMOTE' else 0          # XGB needs 0-based labels
            rs = tune(m, X_tr, y_tr - off, seed, k_nn)
            proba = rs.best_estimator_.predict_proba(X_te)
            for dec, yp in decode(proba, labels).items():
                met, rec, cm = compute_metrics(y_te, yp, labels)
                runs.append({'Trait': trait, 'Repeat': rep + 1, 'Model': m,
                             'Decoding': dec, **met})
                for g, r in zip(labels, rec):
                    recalls.append({'Trait': trait, 'Repeat': rep + 1, 'Model': m,
                                    'Decoding': dec, 'Grade': g, 'Recall (%)': r})
                key = (m, dec)
                pooled[key] = pooled.get(key, 0) + cm
            params_log.append({'Trait': trait, 'Repeat': rep + 1, 'Model': m,
                               'Best params': str(rs.best_params_),
                               'Inner CV kappa': round(rs.best_score_, 3)})
        tmp = ck + '.tmp'
        joblib.dump({'sig': sig, 'done': rep + 1, 'runs': runs, 'recalls': recalls,
                     'pooled': pooled, 'params_log': params_log}, tmp)
        os.replace(tmp, ck)                                   # atomic save
        print(f"[{trait}] repeat {rep + 1}/{REPEATS} done and saved "
              f"({(time.time() - t0) / 60:.1f} min elapsed in this session)")

    df_runs = pd.DataFrame(runs)
    df_rec = pd.DataFrame(recalls)

    # mean +/- SD summary
    rows = []
    for (m, dec), g in df_runs.groupby(['Model', 'Decoding']):
        r = {'Trait': trait, 'Model': m, 'Decoding': dec}
        for c in METRIC_COLS:
            nd = 3 if c in ('Kappa', 'Macro-F1') else 2
            r[c] = f"{g[c].mean():.{nd}f} ± {g[c].std(ddof=1):.{nd}f}"
        rows.append(r)
    df_sum = pd.DataFrame(rows)

    # per-grade recall (argmax): mean and SD
    a = df_rec[df_rec.Decoding == 'argmax']
    df_t4 = a.groupby(['Grade', 'Model'])['Recall (%)'].agg(['mean', 'std']).reset_index()
    t4 = df_t4.pivot(index='Grade', columns='Model', values='mean').round(1)[MODELS]
    t4sd = df_t4.pivot(index='Grade', columns='Model', values='std').round(1)[MODELS]
    t4.columns = [f"{c} mean" for c in t4.columns]
    t4sd.columns = [f"{c} SD" for c in t4sd.columns]
    df_table4 = pd.concat([t4, t4sd], axis=1).reset_index()

    # paired Wilcoxon across repeats (argmax)
    wr = []
    base = df_runs[df_runs.Decoding == 'argmax']
    for metric in ['AI1 (%)', 'AI2 (%)', 'Kappa', 'Macro-F1']:
        piv = base.pivot(index='Repeat', columns='Model', values=metric)
        for i in range(len(MODELS)):
            for j in range(i + 1, len(MODELS)):
                d = piv[MODELS[i]] - piv[MODELS[j]]
                try:
                    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                except Exception:
                    p = np.nan
                wr.append({'Trait': trait, 'Metric': metric,
                           'Comparison': f"{MODELS[i]} vs {MODELS[j]}",
                           'Mean difference': round(d.mean(), 3), 'Wilcoxon p': round(p, 4)})
    df_wil = pd.DataFrame(wr)

    # pooled counts (+ sheet) and figure
    count_rows = []
    for (m, dec), cm in pooled.items():
        for i, tg in enumerate(labels):
            for j, pg in enumerate(labels):
                count_rows.append({'Trait': trait, 'Model': m, 'Decoding': dec,
                                   'True grade': tg, 'Predicted grade': pg,
                                   'Count (pooled)': int(cm[i, j])})
    df_counts = pd.DataFrame(count_rows)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, m in enumerate(MODELS):
        cm = pooled[(m, 'argmax')]
        tot = cm.sum(1)
        cmn = np.divide(cm.astype(float), tot[:, None],
                        out=np.zeros(cm.shape), where=tot[:, None] != 0) * 100
        sns.heatmap(cmn, annot=True, fmt='.1f', cmap='Blues', ax=axes[i],
                    xticklabels=labels, yticklabels=labels, cbar=False)
        axes[i].set_title(m, fontsize=14, fontweight='bold')
        axes[i].set_xlabel('Predicted Grade'); axes[i].set_ylabel('True Grade')
    plt.suptitle(f'Confusion Matrices: {DISPLAY_NAMES.get(trait, trait)} (pooled over {REPEATS} test splits)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs(SAVE_DIR, exist_ok=True)
    png = os.path.join(SAVE_DIR, f'Fig_{fig_tag}_RepeatedCV_300DPI.png')
    tif = png.replace('.png', '.tiff')
    plt.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
    Image.open(png).convert('RGB').save(tif, dpi=(300, 300), compression='tiff_lzw')
    plt.show()

    print(f"\n=== {trait}: mean ± SD over {REPEATS} splits ===")
    print(df_sum.to_string(index=False))
    print(f"\n=== {trait}: per-grade recall (argmax), mean over splits ===")
    print(df_table4.to_string(index=False))
    print(f"\n=== {trait}: paired Wilcoxon (argmax) ===")
    print(df_wil.to_string(index=False))

    return {'runs': df_runs, 'summary': df_sum, 'recall_per_repeat': df_rec,
            'table4': df_table4, 'wilcoxon': df_wil, 'counts': df_counts,
            'params': pd.DataFrame(params_log), 'tif': tif}


# ------------------------------------------------------------
# 4. FINAL MODELS FOR THE WEB TOOL (all varieties)
# ------------------------------------------------------------
def train_final_models(X, y, is_antho, prefix_files):
    k_nn = 5 if is_antho else 3
    out = {}
    for m in MODELS:
        off = 1 if m == 'XGB-SMOTE' else 0
        path = os.path.join(SAVE_DIR, 'models_for_app', prefix_files[m])
        if os.path.exists(path):
            out[m] = {'file': prefix_files[m], 'params': 'existing file kept',
                      'inner CV kappa': None}
            print(f"Already saved, skipping: {prefix_files[m]}")
            continue
        rs = tune(m, X, y - off, BASE_SEED, k_nn)
        clf = rs.best_estimator_.named_steps['clf']      # classifier only (app-compatible)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(clf, path)
        out[m] = {'file': prefix_files[m], 'params': rs.best_params_,
                  'inner CV kappa': round(rs.best_score_, 3)}
        print(f"Saved {prefix_files[m]}  params={rs.best_params_}")
    return out


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("Tip shape features...")
    X_tip, y_tip = load_and_extract(TIP_PATH, extract_features_original, 'features_tip.npz')
    print("Tip shape n =", len(y_tip), "(expected 3395)")
    tip = run_trait(X_tip, y_tip, 'Tip Shape', False, '6_Tip')

    print("Anthocyanin features...")
    X_ant, y_ant = load_and_extract(ANTHO_PATH, extract_features_red_crop, 'features_antho.npz')
    print("Anthocyanin n =", len(y_ant), "(expected 3249)")
    ant = run_trait(X_ant, y_ant, 'Anthocyanin', True, '7_Antho')

    print("\nTraining final models for the web tool...")
    tip_files = {'RF-Enhanced': 'tipshape_rf_new.pkl',
                 'XGB-SMOTE': 'Tip_Shape_XGB_SMOTE_v3.joblib',
                 'LGB-SMOTE': 'Tip_Shape_LGB_SMOTE_v3.joblib'}
    ant_files = {'RF-Enhanced': 'anthocyanin_rf_new.pkl',
                 'XGB-SMOTE': 'Anthocyanin_XGB_SMOTE_v3.joblib',
                 'LGB-SMOTE': 'Anthocyanin_LGB_SMOTE_v3.joblib'}
    fin_tip = train_final_models(X_tip, y_tip, False, tip_files)
    fin_ant = train_final_models(X_ant, y_ant, True, ant_files)

    xlsx = os.path.join(SAVE_DIR, 'RepeatedCV_Results.xlsx')
    with pd.ExcelWriter(xlsx) as w:
        for tag, r in (('Tip', tip), ('Antho', ant)):
            r['summary'].to_excel(w, sheet_name=f'{tag} Summary', index=False)
            r['table4'].to_excel(w, sheet_name=f'{tag} Table4', index=False)
            r['runs'].to_excel(w, sheet_name=f'{tag} PerRepeat', index=False)
            r['wilcoxon'].to_excel(w, sheet_name=f'{tag} Wilcoxon', index=False)
            r['counts'].to_excel(w, sheet_name=f'{tag} PooledCM', index=False)
            r['params'].to_excel(w, sheet_name=f'{tag} BestParams', index=False)
        pd.DataFrame([{'Trait': 'Tip Shape', 'Model': k, **v} for k, v in fin_tip.items()] +
                     [{'Trait': 'Anthocyanin', 'Model': k, **v} for k, v in fin_ant.items()]
                     ).to_excel(w, sheet_name='FinalModels', index=False)

    print("\nDownloading results and figures...")
    files.download(xlsx)
    files.download(tip['tif'])
    files.download(ant['tif'])
    print("\nDONE. Results folder:", SAVE_DIR)
    print("Final models for the app are in:", os.path.join(SAVE_DIR, 'models_for_app'))
