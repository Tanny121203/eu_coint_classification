import streamlit as st
import cv2
import numpy as np
import pandas as pd
import colorsys
import joblib
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog

# ------------------------------
# Constants (must match training)
# ------------------------------
FIXED_SIZE = (150, 150)
USE_CLAHE = True
CLASS_NAMES = ['10c', '1c', '1e', '20c', '2c', '2e', '50c', '5c']

# ------------------------------
# Feature extraction functions (same as in training)
# ------------------------------
def apply_clahe(img_rgb):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

def extract_color_features(img_rgb, img_gray, img_hsv, img_lab):
    feats = {}
    # RGB
    r_mean, g_mean, b_mean = np.mean(img_rgb, axis=(0,1))
    r_std, g_std, b_std = np.std(img_rgb, axis=(0,1))
    feats.update({'r_mean': r_mean, 'g_mean': g_mean, 'b_mean': b_mean,
                  'r_std': r_std, 'g_std': g_std, 'b_std': b_std})
    # HSV
    h_mean, s_mean, v_mean = np.mean(img_hsv, axis=(0,1))
    h_std, s_std, v_std = np.std(img_hsv, axis=(0,1))
    feats.update({'h_mean': h_mean, 's_mean': s_mean, 'v_mean': v_mean,
                  'h_std': h_std, 's_std': s_std, 'v_std': v_std})
    # LAB
    l_mean, a_mean, b2_mean = np.mean(img_lab, axis=(0,1))
    l_std, a_std, b2_std = np.std(img_lab, axis=(0,1))
    feats.update({'l_mean': l_mean, 'a_mean': a_mean, 'b2_mean': b2_mean,
                  'l_std': l_std, 'a_std': a_std, 'b2_std': b2_std})
    # HSL
    h, w = img_rgb.shape[:2]
    hsl_pixels = np.array([colorsys.rgb_to_hls(r/255, g/255, b/255)
                           for row in img_rgb for r,g,b in row]).reshape(h,w,3)
    hsl_mean = np.mean(hsl_pixels, axis=(0,1))
    hsl_std = np.std(hsl_pixels, axis=(0,1))
    feats.update({'hsl_h_mean': hsl_mean[0], 'hsl_l_mean': hsl_mean[1], 'hsl_s_mean': hsl_mean[2],
                  'hsl_h_std': hsl_std[0], 'hsl_l_std': hsl_std[1], 'hsl_s_std': hsl_std[2]})
    # YIQ
    yiq_pixels = np.array([colorsys.rgb_to_yiq(r/255, g/255, b/255)
                           for row in img_rgb for r,g,b in row]).reshape(h,w,3)
    yiq_mean = np.mean(yiq_pixels, axis=(0,1))
    yiq_std = np.std(yiq_pixels, axis=(0,1))
    feats.update({'yiq_y_mean': yiq_mean[0], 'yiq_i_mean': yiq_mean[1], 'yiq_q_mean': yiq_mean[2],
                  'yiq_y_std': yiq_std[0], 'yiq_i_std': yiq_std[1], 'yiq_q_std': yiq_std[2]})
    # Grayscale
    gray_mean = np.mean(img_gray)
    gray_std = np.std(img_gray)
    feats.update({'gray_mean': gray_mean, 'gray_std': gray_std,
                  'brightness': gray_mean, 'contrast': gray_std})
    # RGB histograms (16 bins)
    bins = 16
    for i, ch_name in enumerate(['r','g','b']):
        hist = cv2.calcHist([img_rgb], [i], None, [bins], [0,256]).flatten()
        hist = hist / (hist.sum() + 1e-12)
        for j, val in enumerate(hist):
            feats[f'hist_{ch_name}_{j}'] = val
    return feats

def extract_glcm_features(img_gray):
    feats = {}
    glcm = graycomatrix(img_gray, distances=[1,2], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=256, symmetric=True, normed=True)
    props = ['contrast', 'correlation', 'energy', 'homogeneity']
    for prop in props:
        values = graycoprops(glcm, prop).flatten()
        feats[f'glcm_{prop}_mean'] = np.mean(values)
        feats[f'glcm_{prop}_std'] = np.std(values)
    return feats

def extract_lbp_features(img_gray, radius=1, n_points=8):
    feats = {}
    lbp = local_binary_pattern(img_gray, n_points, radius, method='uniform')
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    for i, val in enumerate(hist):
        feats[f'lbp_hist_{i}'] = val
    feats['lbp_mean'] = np.mean(lbp)
    feats['lbp_std'] = np.std(lbp)
    return feats

def extract_hog_features(img_gray):
    feats = {}
    hog_vec = hog(img_gray, orientations=9, pixels_per_cell=(32,32),
                  cells_per_block=(2,2), block_norm='L2-Hys', feature_vector=True)
    for i, val in enumerate(hog_vec[:50]):
        feats[f'hog_{i}'] = val
    grad_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    feats['grad_mean'] = np.mean(grad_mag)
    feats['grad_std'] = np.std(grad_mag)
    return feats

def extract_shape_features(img_gray):
    feats = {}
    _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        area = img_gray.size
        perimeter = 2 * (img_gray.shape[0] + img_gray.shape[1])
        circularity = 0.0
        eccentricity = 0.0
    else:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * area / (perimeter**2 + 1e-12)
        if len(cnt) >= 5:
            (x,y), (MA,ma), angle = cv2.fitEllipse(cnt)
            MA = max(MA, ma)
            ratio = ma / MA if MA != 0 else 0
            ratio = min(ratio, 1.0)
            eccentricity = np.sqrt(1 - ratio**2)
        else:
            eccentricity = 0.0
    feats['shape_area'] = area
    feats['shape_perimeter'] = perimeter
    feats['shape_circularity'] = circularity
    feats['shape_eccentricity'] = eccentricity
    return feats

# ------------------------------
# Load model artifacts (cached)
# ------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load('best_model_prob.pkl')
    scaler = joblib.load('best_scaler.pkl')
    var_thresh = joblib.load('variance_threshold.pkl')
    selector_mask = joblib.load('selected_mask.pkl')
    encoder = joblib.load('label_encoder.pkl')
    # We also need the feature names (same order as training)
    # For simplicity, we'll reconstruct them from a saved list or from training data.
    # Since we don't have train_df here, we'll save feature_names during training.
    # We'll assume you saved it as 'feature_names.pkl'. If not, we'll adapt.
    # For now, we'll load from a file you must create.
    try:
        feature_names = joblib.load('feature_names.pkl')
    except:
        # Fallback: generate from known columns (if you saved train_all_features.csv)
        df = pd.read_csv('train_all_features.csv')
        feature_names = df.drop(columns=['image_id','label']).columns.tolist()
    return model, scaler, var_thresh, selector_mask, encoder, feature_names

# ------------------------------
# Prediction function
# ------------------------------
def predict_coin(image_bytes):
    # Load artifacts
    model, scaler, var_thresh, selector_mask, encoder, feature_names = load_artifacts()

    # Convert bytes to image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None, None, None
    img_bgr = cv2.resize(img_bgr, FIXED_SIZE)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if USE_CLAHE:
        img_rgb = apply_clahe(img_rgb)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)

    # Extract features
    color_feats = extract_color_features(img_rgb, img_gray, img_hsv, img_lab)
    glcm_feats = extract_glcm_features(img_gray)
    lbp_feats = extract_lbp_features(img_gray)
    hog_feats = extract_hog_features(img_gray)
    shape_feats = extract_shape_features(img_gray)

    all_feats = {**color_feats, **glcm_feats, **lbp_feats, **hog_feats, **shape_feats}
    for k, v in all_feats.items():
        if np.isnan(v):
            all_feats[k] = 0.0

    # Create feature vector in correct order
    X_new = np.array([all_feats[name] for name in feature_names]).reshape(1, -1)
    X_new_scaled = scaler.transform(X_new)
    X_new_var = var_thresh.transform(X_new_scaled)
    X_new_selected = X_new_var[:, selector_mask]

    probs = model.predict_proba(X_new_selected)[0]
    top3_idx = np.argsort(probs)[::-1][:3]
    top3_classes = encoder.inverse_transform(top3_idx)
    top3_probs = probs[top3_idx]

    return top3_classes[0], top3_classes, top3_probs

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="Coin Classifier", layout="centered")
st.title("💰 Euro Coin Classifier")
st.markdown("Upload a photo of a euro coin, and the model will predict its denomination.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    # Display uploaded image
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(uploaded_file, width=200, caption="Uploaded coin")
    with col2:
        with st.spinner("Analyzing..."):
            pred_class, top3_classes, top3_probs = predict_coin(uploaded_file.getvalue())

        if pred_class is None:
            st.error("Could not read image. Please try another file.")
        else:
            st.success(f"**Predicted class:** {pred_class} (confidence: {top3_probs[0]:.2%})")
            st.write("**Top 3 predictions:**")
            for cls, prob in zip(top3_classes, top3_probs):
                st.write(f"- {cls}: {prob:.2%}")

st.markdown("---")
st.caption("Model trained on handcrafted features (color, texture, shape) with CLAHE preprocessing.")