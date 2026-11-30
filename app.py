import streamlit as st
import joblib
import cv2
import numpy as np
import pandas as pd
import io
from datetime import datetime
import xgboost as xgb
import lightgbm as lgb

# --- Load Models ---
tip_rf = joblib.load('tipshape_rf_new.pkl')
antho_rf = joblib.load('anthocyanin_rf_new.pkl')
tip_xgb = joblib.load('Tip_Shape_XGB_SMOTE_v3.joblib')
antho_xgb = joblib.load('Anthocyanin_XGB_SMOTE_v3.joblib')
tip_lgb = joblib.load('Tip_Shape_LGB_SMOTE_v3.joblib')
antho_lgb = joblib.load('Anthocyanin_LGB_SMOTE_v3.joblib')


def extract_features_original(img_array):
    # For Tip Shape
    img = cv2.resize(img_array, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return np.zeros(50)
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = w / h if h != 0 else 0
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area != 0 else 0
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [largest], -1, 255, -1)
    leaf_rgb = cv2.mean(img, mask=mask)[:3]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv_leaf = cv2.mean(hsv, mask=mask)[:3]
    lab_leaf = cv2.mean(lab, mask=mask)[:3]
    features = []
    features.extend([area, perimeter, circularity, aspect_ratio, solidity, len(contours)])
    features.extend(leaf_rgb)
    features.extend(hsv_leaf)
    features.extend(lab_leaf)
    for i in range(3):
        channel_pixels = img[:, :, i][mask == 255]
        if len(channel_pixels) > 0:
            features.extend([np.percentile(channel_pixels, 25), np.percentile(channel_pixels, 50), np.percentile(channel_pixels, 75)])
        else:
            features.extend([0, 0, 0])
    for i in range(3):
        hist = cv2.calcHist([img], [i], mask, [8], [0, 256]).flatten()
        total = np.sum(hist)
        features.extend(hist / total if total > 0 else hist)
    features.append(lab_leaf[1])
    features = np.pad(features, (0, max(0, 50 - len(features))), 'constant', constant_values=0)
    return features[:50]

def extract_features_red_crop(img_array):
    # For Anthocyanin
    img = cv2.resize(img_array, (256, 256))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([155, 30, 30])
    upper_red2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2
    
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_red = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_red)
        pad = 10
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
        img = img[y1:y2, x1:x2]
    
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return np.zeros(50)
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = w / h if h != 0 else 0
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area != 0 else 0
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [largest], -1, 255, -1)
    leaf_rgb = cv2.mean(img, mask=mask)[:3]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv_leaf = cv2.mean(hsv, mask=mask)[:3]
    lab_leaf = cv2.mean(lab, mask=mask)[:3]
    features = []
    features.extend([area, perimeter, circularity, aspect_ratio, solidity, len(contours)])
    features.extend(leaf_rgb)
    features.extend(hsv_leaf)
    features.extend(lab_leaf)
    for i in range(3):
        channel_pixels = img[:, :, i][mask == 255]
        if len(channel_pixels) > 0:
            features.extend([np.percentile(channel_pixels, 25), np.percentile(channel_pixels, 50), np.percentile(channel_pixels, 75)])
        else:
            features.extend([0, 0, 0])
    for i in range(3):
        hist = cv2.calcHist([img], [i], mask, [8], [0, 256]).flatten()
        total = np.sum(hist)
        features.extend(hist / total if total > 0 else hist)
    features.append(lab_leaf[1])
    features = np.pad(features, (0, max(0, 50 - len(features))), 'constant', constant_values=0)
    return features[:50]


def check_image_quality(img_array):
    """Checks if the image has enough red/purple pigmentation to be reliable."""
    img = cv2.resize(img_array, (256, 256))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([155, 30, 30])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2
    
    red_pixels = np.sum(red_mask > 0)
    total_pixels = red_mask.shape[0] * red_mask.shape[1]
    red_ratio = red_pixels / total_pixels
    
    # Lowered threshold to 0.5% to avoid false warnings on dark Grade 9
    if red_ratio < 0.005:
        return False, "⚠️ Warning: Very low red pigmentation detected. The model may struggle to grade this image accurately."
    
    return True, ""


if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

st.set_page_config(page_title="Maize Phenotyping AI", page_icon="🌽", layout="wide")
st.title("🌽 Maize Phenotyping AI")
st.write("Upload multiple maize seedling images to get Tip Shape (1-5) and Anthocyanin (1-9) grades.")

col_a, col_b = st.columns([6, 1])
with col_b:
    if st.button("🔄 Clear / Start Over"):
        st.session_state.uploader_key += 1
        st.rerun()

uploaded_files = st.file_uploader(
    "Upload images (you can select multiple files)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}"
)

if uploaded_files:
    st.write(f"**{len(uploaded_files)} image(s) uploaded**")
    results = []
    warnings = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, uploaded_file in enumerate(uploaded_files):
        status_text.write(f"Processing {uploaded_file.name} ({i+1}/{len(uploaded_files)})...")
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Quality check
        is_good, warning_msg = check_image_quality(img)
        if not is_good:
            warnings.append(f"{uploaded_file.name}: {warning_msg}")
            
        f_tip = extract_features_original(img).reshape(1, -1)
        f_antho = extract_features_red_crop(img).reshape(1, -1)

        tip_pred_rf = int(tip_rf.predict(f_tip)[0])
        tip_conf_rf = float(np.max(tip_rf.predict_proba(f_tip)[0]) * 100)
        
        tip_pred_xgb = int(tip_xgb.predict(f_tip)[0]) + 1
        tip_conf_xgb = float(np.max(tip_xgb.predict_proba(f_tip)[0]) * 100)
        
        tip_pred_lgb = int(tip_lgb.predict(f_tip)[0])
        tip_conf_lgb = float(np.max(tip_lgb.predict_proba(f_tip)[0]) * 100)

        antho_pred_rf = int(antho_rf.predict(f_antho)[0])
        antho_conf_rf = float(np.max(antho_rf.predict_proba(f_antho)[0]) * 100)
        
        antho_pred_xgb = int(antho_xgb.predict(f_antho)[0]) + 1
        antho_conf_xgb = float(np.max(antho_xgb.predict_proba(f_antho)[0]) * 100)
        
        antho_pred_lgb = int(antho_lgb.predict(f_antho)[0])
        antho_conf_lgb = float(np.max(antho_lgb.predict_proba(f_antho)[0]) * 100)

        results.append({
            "Image Name": uploaded_file.name,
            
            "Tip Shape (RF)": tip_pred_rf,
            "Tip RF Conf (%)": round(tip_conf_rf, 2),
            
            "Tip Shape (XGB)": tip_pred_xgb,
            "Tip XGB Conf (%)": round(tip_conf_xgb, 2),
            
            "Tip Shape (LGB)": tip_pred_lgb,
            "Tip LGB Conf (%)": round(tip_conf_lgb, 2),
            
            "Anthocyanin (RF)": antho_pred_rf,
            "Antho RF Conf (%)": round(antho_conf_rf, 2),
            
            "Anthocyanin (XGB)": antho_pred_xgb,
            "Antho XGB Conf (%)": round(antho_conf_xgb, 2),
            
            "Anthocyanin (LGB)": antho_pred_lgb,
            "Antho LGB Conf (%)": round(antho_conf_lgb, 2),
        })
        progress_bar.progress((i + 1) / len(uploaded_files))

    status_text.write("✅ All images processed!")
    progress_bar.empty()
    
    # Display warnings
    if warnings:
        for w in warnings:
            st.warning(w)

    st.subheader("📊 Results")
    df = pd.DataFrame(results)
    
    edited_df = st.data_editor(
        df, 
        use_container_width=True, 
        num_rows="dynamic",
        column_config={
            "Tip Shape (RF)": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
            "Tip Shape (XGB)": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
            "Tip Shape (LGB)": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
            "Anthocyanin (RF)": st.column_config.NumberColumn(min_value=1, max_value=9, step=1),
            "Anthocyanin (XGB)": st.column_config.NumberColumn(min_value=1, max_value=9, step=1),
            "Anthocyanin (LGB)": st.column_config.NumberColumn(min_value=1, max_value=9, step=1),
        }
    )

    st.subheader("💾 Export Results")
    col1, col2 = st.columns(2)
    with col1:
        csv = edited_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download as CSV", data=csv, file_name=f"results_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")
    with col2:
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
            edited_df.to_excel(writer, index=False, sheet_name='Results')
        st.download_button("📥 Download as Excel", data=excel_buffer.getvalue(), file_name=f"results_{datetime.now().strftime('%Y%m%d')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with st.expander("🖼️ View Uploaded Images"):
        cols = st.columns(3)
        for i, uploaded_file in enumerate(uploaded_files):
            with cols[i % 3]:
                st.image(uploaded_file, caption=uploaded_file.name, use_container_width=True)
