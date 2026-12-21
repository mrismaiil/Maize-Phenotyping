"""Maize seedling DUS grading tool (Streamlit).

Grades two seedling characteristics from RGB images:
  - first-leaf tip shape (5 notes)
  - first-leaf sheath anthocyanin coloration (9 notes)
with three models per characteristic (RF-Enhanced, XGB-SMOTE, LGB-SMOTE).

The pre-processing and feature extraction are identical to the training script
(maize_dus_repeated_cv.py), including the red-region crop thresholds.
"""
import io
import time
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Maize Phenotyping AI", page_icon="🌽", layout="wide")

APP_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# Models: file names are the ones saved by the training script
# ----------------------------------------------------------------------------
MODEL_FILES = {
    "Tip shape": {
        "RF-Enhanced": "tipshape_rf_new.pkl",
        "XGB-SMOTE": "Tip_Shape_XGB_SMOTE_v3.joblib",
        "LGB-SMOTE": "Tip_Shape_LGB_SMOTE_v3.joblib",
    },
    "Anthocyanin": {
        "RF-Enhanced": "anthocyanin_rf_new.pkl",
        "XGB-SMOTE": "Anthocyanin_XGB_SMOTE_v3.joblib",
        "LGB-SMOTE": "Anthocyanin_LGB_SMOTE_v3.joblib",
    },
}
N_NOTES = {"Tip shape": 5, "Anthocyanin": 9}

# Red-sheath HSV thresholds used for the anthocyanin crop (same as the paper, Section 2.4)
RED_LO1, RED_HI1 = (0, 50, 50), (10, 255, 255)
RED_LO2, RED_HI2 = (160, 50, 50), (180, 255, 255)


def find_model_path(fname):
    return next((p for p in (APP_DIR / fname, APP_DIR / "models" / fname) if p.exists()), None)


@st.cache_resource(show_spinner="Loading models (first upload only, this can take a minute)...")
def load_models():
    """Load all six models once. Returns (models, problems)."""
    models, problems = {}, []
    for trait, files in MODEL_FILES.items():
        for name, fname in files.items():
            path = find_model_path(fname)
            if path is None:
                problems.append(f"Missing model file: {fname}")
                continue
            try:
                t0 = time.time()
                model = joblib.load(path)
                if hasattr(model, "n_jobs"):
                    model.n_jobs = 1  # avoid thread start-up overhead on small servers
                print(f"[models] loaded {fname} in {time.time() - t0:.1f}s", flush=True)
            except Exception as exc:  # version mismatch, corrupt file, ...
                problems.append(f"Could not load {fname}: {type(exc).__name__}: {exc}")
                print(f"[models] FAILED {fname}: {exc}", flush=True)
                continue
            n_classes = len(getattr(model, "classes_", []))
            if n_classes != N_NOTES[trait]:
                problems.append(f"{fname} has {n_classes} classes; {N_NOTES[trait]} expected for {trait}")
                continue
            models[(trait, name)] = model
    return models, problems


# ----------------------------------------------------------------------------
# Feature extraction (identical to the training script)
# ----------------------------------------------------------------------------
def _shape_colour_features(img):
    """50-value feature vector from a 256 x 256 BGR image."""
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
    f.extend(leaf_rgb)
    f.extend(hsv_leaf)
    f.extend(lab_leaf)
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
    f = np.pad(f, (0, max(0, 50 - len(f))), "constant", constant_values=0)
    return f[:50]


def extract_features_tip(img_bgr):
    return _shape_colour_features(cv2.resize(img_bgr, (256, 256)))


def extract_features_anthocyanin(img_bgr):
    img = cv2.resize(img_bgr, (256, 256))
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


def predict_note(model, features):
    """Return (note, confidence %) where confidence is the probability of the predicted note."""
    proba = model.predict_proba(features)[0]
    classes = np.asarray(getattr(model, "classes_", np.arange(len(proba)))).astype(int)
    idx = int(np.argmax(proba))
    note = int(classes[idx])
    if classes.min() == 0:  # XGBoost models were trained on notes 0..K-1
        note += 1
    return note, float(proba[idx] * 100)


@st.cache_data(show_spinner=False)
def grade_image(file_bytes: bytes):
    """Grade one image with all six models. Returns a dict, or None if the file is not an image."""
    img = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    models, problems = load_models()
    if problems:
        raise RuntimeError("; ".join(problems))
    feats = {
        "Tip shape": extract_features_tip(img).reshape(1, -1),
        "Anthocyanin": extract_features_anthocyanin(img).reshape(1, -1),
    }
    out = {}
    for (trait, name), model in models.items():
        note, conf = predict_note(model, feats[trait])
        out[f"{trait} ({name})"] = note
        out[f"{trait} {name} confidence (%)"] = round(conf, 2)
    return out


# ----------------------------------------------------------------------------
# User interface
# ----------------------------------------------------------------------------
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

st.title("🌽 Maize Phenotyping AI")
st.info(
    "💡 **Note:** This tool is optimised for standardised, high-quality DUS trial images. "
    "For best results, use images with clear lighting and a neutral grey background."
)
st.write("Upload maize seedling images to get first-leaf tip shape (notes 1–5) and "
         "first-leaf sheath anthocyanin coloration (notes 1–9).")

with st.expander("About the models"):
    st.markdown(
        "- Three models are run for each characteristic: **RF-Enhanced** (Random Forest), "
        "**XGB-SMOTE** (XGBoost) and **LGB-SMOTE** (LightGBM).\n"
        "- The **confidence** is the probability that the model assigns to its predicted note. It is not a "
        "calibrated probability, and values from different models are not directly comparable "
        "(the boosting models are typically more confident than the Random Forest).\n"
        "- Anthocyanin grading reached very high weighted agreement with examiners in our evaluation; "
        "**tip-shape output is experimental** (moderate agreement).\n"
        "- The tool supports the examiner's decision and does not replace it. "
        "Predicted notes can be corrected in the table before export."
    )

missing = [fname for files in MODEL_FILES.values() for fname in files.values() if find_model_path(fname) is None]
if missing:
    st.error("Model files are missing from the repository:\n\n" + "\n".join(f"- {m}" for m in missing))
    st.stop()

col_a, col_b = st.columns([6, 1])
with col_b:
    if st.button("🔄 Clear / Start Over"):
        st.session_state.uploader_key += 1
        st.rerun()

uploaded_files = st.file_uploader(
    "Upload images (you can select multiple files)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}",
)

if uploaded_files:
    st.write(f"**{len(uploaded_files)} image(s) uploaded**")
    results, skipped, valid_files = [], [], []
    progress_bar = st.progress(0)
    status_text = st.empty()
    for i, uf in enumerate(uploaded_files):
        status_text.write(f"Processing {uf.name} ({i + 1}/{len(uploaded_files)})...")
        try:
            graded = grade_image(uf.getvalue())
        except Exception as exc:
            st.error(f"Could not grade the images: {exc}")
            st.stop()
        if graded is None:
            skipped.append(uf.name)
        else:
            results.append({"Image name": uf.name, **graded})
            valid_files.append(uf)
        progress_bar.progress((i + 1) / len(uploaded_files))
    status_text.write("✅ All images processed!")
    progress_bar.empty()
    if skipped:
        st.warning("These files could not be read as images and were skipped: " + ", ".join(skipped))

    if results:
        st.subheader("📊 Results")
        st.caption("Two tables (tip shape and anthocyanin) so that every column fits on the page. "
                   "Notes can be corrected by the examiner; image names and confidence values are read-only.")
        df = pd.DataFrame(results)
        tip_cols = ["Image name"] + [c for c in df.columns if c.startswith("Tip")]
        ant_cols = ["Image name"] + [c for c in df.columns if c.startswith("Anthocyanin")]
        sig = hash(tuple(df["Image name"]))

        def show_editor(frame, max_note, key):
            note_cols = [c for c in frame.columns if c != "Image name" and "confidence" not in c]
            conf_cols = [c for c in frame.columns if "confidence" in c]

            def make_config(px):
                """Short on-screen headings; the exported files keep the full column names."""
                def w(pixels, name):
                    return pixels if px else name
                cfg = {"Image name": st.column_config.TextColumn(label="Image", width=w(180, "medium"))}
                for c in note_cols:
                    short = c.split("(")[-1].rstrip(")")  # e.g. RF-Enhanced
                    cfg[c] = st.column_config.NumberColumn(label=short, min_value=1, max_value=max_note,
                                                           step=1, format="%d", width=w(130, "small"))
                for c in conf_cols:
                    cfg[c] = st.column_config.NumberColumn(label="Conf. (%)", format="%.1f", width=w(95, "small"))
                return cfg

            base = dict(num_rows="fixed", hide_index=True, disabled=["Image name"] + conf_cols, key=key)
            attempts = [
                dict(column_config=make_config(True), width="content"),    # newer Streamlit
                dict(column_config=make_config(False)),                    # older Streamlit
            ]
            for extra in attempts:
                try:
                    return st.data_editor(frame, **base, **extra)
                except Exception:
                    continue
            return st.data_editor(frame, **base)

        st.markdown("**First-leaf tip shape (notes 1–5; experimental)**")
        edited_tip = show_editor(df[tip_cols], 5, f"edit_tip_{sig}")
        st.markdown("**First-leaf sheath anthocyanin coloration (notes 1–9)**")
        edited_ant = show_editor(df[ant_cols], 9, f"edit_ant_{sig}")
        edited_df = pd.concat([edited_tip.reset_index(drop=True),
                               edited_ant.reset_index(drop=True).drop(columns="Image name")], axis=1)

        st.subheader("💾 Export Results")
        stamp = datetime.now().strftime("%Y%m%d")
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("📥 Download as CSV", data=edited_df.to_csv(index=False).encode("utf-8"),
                               file_name=f"results_{stamp}.csv", mime="text/csv")
        with c2:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                edited_df.to_excel(writer, index=False, sheet_name="Results")
                pd.DataFrame({"Note": [
                    "Notes: tip shape 1-5, anthocyanin 1-9. Models: RF-Enhanced, XGB-SMOTE, LGB-SMOTE.",
                    "Confidence = probability of the predicted note (%).",
                    f"Exported {datetime.now().strftime('%Y-%m-%d %H:%M')}; values may have been edited by the examiner."]}
                ).to_excel(writer, index=False, sheet_name="Info")
            st.download_button("📥 Download as Excel", data=buf.getvalue(), file_name=f"results_{stamp}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        with st.expander("🖼️ View Uploaded Images"):
            cols = st.columns(3)
            for i, uf in enumerate(valid_files):
                with cols[i % 3]:
                    try:
                        st.image(uf.getvalue(), caption=uf.name)
                    except Exception:
                        st.caption(f"Preview not available for {uf.name}")
