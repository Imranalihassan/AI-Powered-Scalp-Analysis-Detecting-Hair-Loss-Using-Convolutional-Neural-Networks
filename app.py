import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import ollama

# =========================
# CONFIG
# =========================
HAIR_MODEL_PATH = "models/hair_model.h5"
DISEASE_MODEL_PATH = "models/disease_model.keras"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="AI Hair Analysis", layout="wide")
st.title("🧠 AI Hair Analysis & Consultation System")

# =========================
# LOAD MODELS
# =========================
@st.cache_resource
def load_models():
    hair_model = tf.keras.models.load_model(HAIR_MODEL_PATH)
    disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)
    return hair_model, disease_model

hair_model, disease_model = load_models()

# =========================
# DISEASE CLASSES
# =========================
disease_classes = [
    "Acne Keloidalis",
    "Alopecia Areata",
    "Androgenic Alopecia",
    "Dissecting Cellulitis",
    "Folliculitis Decalvans",
    "Telogen Effluvium"
]

# =========================
# GRAD-CAM
# =========================
def get_gradcam_heatmap(model, img_array):
    base_model = model.layers[0]

    last_conv_layer = None
    for layer in reversed(base_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break

    grad_model = tf.keras.models.Model(
        [base_model.input],
        [base_model.get_layer(last_conv_layer).output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# =========================
# SIDEBAR FORM (FULL)
# =========================
st.sidebar.header("🧾 Patient Information")

name = st.sidebar.text_input("Full Name")
age = st.sidebar.number_input("Age", 10, 80)

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

stress = st.sidebar.selectbox("Stress Level", ["Low", "Medium", "High"])

sleep = st.sidebar.selectbox("Sleep Quality", ["Good", "Average", "Poor"])

diet = st.sidebar.selectbox("Diet Quality", ["Healthy", "Normal", "Unhealthy"])

hair_loss_duration = st.sidebar.selectbox(
    "Hair Loss Duration",
    ["Few weeks", "Few months", "More than 1 year"]
)

family_history = st.sidebar.selectbox(
    "Family History of Hair Loss",
    ["Yes", "No"]
)

scalp_issues = st.sidebar.selectbox(
    "Scalp Itching / Pain",
    ["Yes", "No"]
)

# =========================
# IMAGE UPLOAD
# =========================
uploaded_file = st.file_uploader("📤 Upload Scalp Image", type=["jpg", "png"])

if uploaded_file is not None:

    # Reset AI response for new image
    if "ai_response" in st.session_state:
        del st.session_state["ai_response"]

    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # =========================
    # PREPROCESS
    # =========================
    img_resized = cv2.resize(img, IMG_SIZE)
    img_array = img_resized / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # =========================
    # HAIR MODEL
    # =========================
    hair_pred = hair_model.predict(img_array)[0][0]
    hair_label = "Bald" if hair_pred < 0.5 else "Not Bald"
    hair_conf = float(1 - hair_pred if hair_pred < 0.5 else hair_pred)

    # =========================
    # DISEASE MODEL
    # =========================
    disease_pred = disease_model.predict(img_array)[0]
    disease_index = np.argmax(disease_pred)
    disease_label = disease_classes[disease_index]
    disease_conf = float(np.max(disease_pred))

    # 🔥 CONFIDENCE CHECK
    if disease_conf < 0.6:
        disease_label = "Uncertain condition (AI will analyze)"

    # =========================
    # DISPLAY RESULTS
    # =========================
    st.subheader(f"Hair Condition: {hair_label} ({hair_conf:.2f})")
    st.subheader(f"Disease: {disease_label}")
    st.write(f"Confidence: {disease_conf:.2f}")

    # =========================
    # GRAD-CAM
    # =========================
    heatmap = get_gradcam_heatmap(hair_model, img_array)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)

    col1, col2 = st.columns(2)
    col1.image(heatmap, caption="Heatmap")
    col2.image(overlay, caption="Overlay")

    # =========================
    # AI CONSULTATION (AUTO 🚀)
    # =========================
    st.subheader("🤖 AI Consultation")

    if "ai_response" not in st.session_state:

        prompt = f"""
You are a professional dermatologist.

Patient Information:
Name: {name}
Age: {age}
Gender: {gender}

Lifestyle:
Stress Level: {stress}
Sleep Quality: {sleep}
Diet Quality: {diet}

Hair History:
Hair Loss Duration: {hair_loss_duration}
Family History: {family_history}
Scalp Issues: {scalp_issues}

AI Analysis:
Hair Condition: {hair_label}
Detected Disease: {disease_label}
Confidence: {disease_conf}

Based on ALL the above:

1. Explain the condition clearly
2. Identify possible causes
3. Suggest treatments (medical + natural)
4. Give lifestyle advice
5. Mention if doctor visit is needed
"""

        with st.spinner("🧠 AI is analyzing..."):
            response = ollama.chat(
                model="llama3",
                messages=[{"role": "user", "content": prompt}]
            )

        st.session_state.ai_response = response["message"]["content"]

    st.write(st.session_state.ai_response)