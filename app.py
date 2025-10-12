import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import os
from sklearn.cluster import KMeans
from matplotlib.colors import to_hex
from datetime import datetime

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Lumière Beauty - Foundation Matcher",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
    /* Same CSS as before, plus optional tweaks if needed */
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Helper Functions
# -----------------------------
def rgb_to_hex(rgb):
    return to_hex(np.array(rgb)/255)

def detect_undertone(rgb):
    r, g, b = rgb
    if r > g and r > b:
        return "Warm Golden"
    elif b > r and b > g:
        return "Cool Rose"
    else:
        return "Neutral Beige"

def get_skin_tone_advanced(image_rgb):
    """Faster skin tone detection using resized face region and clustering"""
    try:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        if len(faces) == 0:
            return None
        
        x, y, w, h = faces[0]
        face_region = image_rgb[y+int(h*0.2):y+int(h*0.8), x+int(w*0.2):x+int(w*0.8)]
        if face_region.size == 0:
            return None

        # Resize for speed
        face_region_small = cv2.resize(face_region, (50, 50), interpolation=cv2.INTER_AREA)
        pixels = face_region_small.reshape(-1, 3)
        
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=5)
        kmeans.fit(pixels)
        centers = kmeans.cluster_centers_
        lightness = centers.mean(axis=1)
        skin_color = centers[lightness.argmax()].astype(int)
        return skin_color
    except Exception:
        return None

def get_skin_tone_simple(image_rgb):
    try:
        h, w = image_rgb.shape[:2]
        center_region = image_rgb[h//3:2*h//3, w//3:2*w//3]
        if center_region.size == 0:
            return None
        avg_color = np.mean(center_region, axis=(0,1)).astype(int)
        return avg_color
    except Exception:
        return None

def recommend_foundation(avg_color, df_in, top_n=3):
    df_copy = df_in.copy()
    df_copy['color_diff'] = np.sqrt(
        (df_copy['r'] - avg_color[0])**2 +
        (df_copy['g'] - avg_color[1])**2 +
        (df_copy['b'] - avg_color[2])**2
    )
    return df_copy.sort_values(by="color_diff").head(top_n).reset_index(drop=True)

def apply_foundation(image_rgb, foundation_rgb, face_coords, mode="half", alpha=0.7):
    """Apply foundation with feathered mask for smooth blending"""
    try:
        h, w = image_rgb.shape[:2]
        mask = np.zeros((h,w), np.uint8)
        if face_coords is not None:
            x, y, w_face, h_face = face_coords
            center_x, center_y = x + w_face//2, y + h_face//2
            axes_x, axes_y = int(w_face*0.4), int(h_face*0.5)
            cv2.ellipse(mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 255, -1)
        else:
            center_x, center_y = w//2, h//2
            cv2.ellipse(mask, (center_x, center_y), (w//4, h//4), 0, 0, 360, 255, -1)

        # Feathered blur
        mask = cv2.GaussianBlur(mask, (51,51), 0)
        if mode=="half":
            mask[:, w//2:] = 0

        alpha_mask = (mask/255.0)*alpha
        foundation_layer = np.full_like(image_rgb, foundation_rgb)
        blended = image_rgb*(1-alpha_mask[...,None]) + foundation_layer*alpha_mask[...,None]
        return np.clip(blended, 0, 255).astype(np.uint8)
    except Exception:
        return image_rgb

def detect_face(image_rgb):
    try:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100,100))
        if len(faces)>0:
            return faces[0]
        return None
    except Exception:
        return None

# -----------------------------
# Dataset
# -----------------------------
@st.cache_data
def load_foundation_data():
    try:
        possible_paths = ["foundation_dataset.csv","./foundation_dataset.csv","data/foundation_dataset.csv"]
        df=None
        for path in possible_paths:
            if os.path.exists(path):
                df=pd.read_csv(path)
                break
        if df is None:
            df=pd.DataFrame({
                'brand':['Lumière','Estée Lauder','Chanel','Dior','Armani','YSL'],
                'product':['Perfect Skin','Double Wear','Ultra Le Teint','Forever','Luminous Silk','All Hours'],
                'name':['Natural Ivory','Warm Vanilla','Beige Naturel','Rose Beige','Golden Sand','Warm Porcelain'],
                'r':[180,190,200,170,185,175],
                'g':[150,140,130,145,135,140],
                'b':[120,110,100,125,115,105],
                'in_india':[True,True,False,True,False,True]
            })
        df.columns=[str(c).strip().lower() for c in df.columns]
        if 'in_india' not in df.columns:
            df['in_india']=False
        return df
    except Exception:
        return pd.DataFrame({
            'brand':['Lumière','Estée Lauder','Chanel'],
            'product':['Perfect Skin','Double Wear','Ultra Le Teint'],
            'name':['Natural Ivory','Warm Vanilla','Beige Naturel'],
            'r':[180,190,200],
            'g':[150,140,130],
            'b':[120,110,100],
            'in_india':[True,True,False]
        })

df = load_foundation_data()

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown("<h1 style='color:#8b6b61'>Lumière Beauty</h1>", unsafe_allow_html=True)
    preview_mode = st.radio("Display Mode:", ["Half Face", "Full Face"], horizontal=True)
    foundation_strength = st.slider("Foundation Opacity",0.3,1.0,0.7)

# -----------------------------
# Main App
# -----------------------------
uploaded_file = st.file_uploader("Upload Your Photo", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    col1, col2 = st.columns([1,1])
    with col1:
        st.image(image, caption="Your Photo", use_column_width=True)

    with col2:
        face_coords = detect_face(img_array)
        avg_color = get_skin_tone_advanced(img_array)
        if avg_color is None:
            avg_color = get_skin_tone_simple(img_array)

        if avg_color is not None:
            undertone = detect_undertone(avg_color)
            hex_color = rgb_to_hex(avg_color)
            st.markdown(f"**Skin Tone:** {hex_color.upper()} | **Undertone:** {undertone} | **RGB:** {avg_color.tolist()}")
            
            recommendations = recommend_foundation(avg_color, df, top_n=3)
            st.markdown("#### Recommended Foundations")
            rec_cols = st.columns(len(recommendations))
            for col, (_, rec) in zip(rec_cols, recommendations.iterrows()):
                with col:
                    rec_hex = rgb_to_hex([rec['r'], rec['g'], rec['b']])
                    availability = "Available" if rec['in_india'] else "International"
                    st.markdown(f"<div style='text-align:center;'>"
                                f"<div style='width:80px;height:80px;border-radius:50%;background-color:{rec_hex};margin:auto;'></div>"
                                f"<p>{rec['brand']}</p><p>{rec['product']}</p>"
                                f"<p>{rec['name']}</p><p>{rec_hex} | RGB({rec['r']},{rec['g']},{rec['b']})</p>"
                                f"<p>{availability}</p></div>", unsafe_allow_html=True)

            # Virtual try-on multiple swatches
            st.markdown("#### Virtual Try-On")
            selected_idx = st.selectbox("Select Foundation", options=range(len(recommendations)),
                                        format_func=lambda x: f"{recommendations.iloc[x]['brand']} - {recommendations.iloc[x]['product']}")
            chosen = recommendations.iloc[selected_idx]
            foundation_rgb = [chosen['r'], chosen['g'], chosen['b']]
            mode = "half" if preview_mode=="Half Face" else "full"
            applied_img = apply_foundation(img_array.copy(), foundation_rgb, face_coords, mode=mode, alpha=foundation_strength)
            comp_col1, comp_col2 = st.columns(2)
            with comp_col1:
                st.image(img_array, caption="Natural Skin", use_column_width=True)
            with comp_col2:
                st.image(applied_img, caption=f"With {chosen['brand']} Foundation", use_column_width=True)
            
            # Download with dynamic filename
            preview_image = Image.fromarray(applied_img)
            filename = f"Lumiere_{chosen['brand']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            with open(filename,"wb") as f:
                preview_image.save(f)
            with open(filename,"rb") as file:
                st.download_button("Download Preview", data=file, file_name=filename, mime="image/png")

        else:
            st.warning("Could not detect skin tone. Ensure your face is clearly visible.")

else:
    st.info("Upload a clear face photo to begin your analysis.")
