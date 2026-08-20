from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import io
import base64
import ollama
import datetime
from pydantic import BaseModel
from typing import Optional

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

HAIR_MODEL_PATH = "models/hair_model.h5"
DISEASE_MODEL_PATH = "models/disease_model.keras"
IMG_SIZE = (224, 224)

# --- LOAD MODELS ---
print("Loading models...")
try:
    hair_model = tf.keras.models.load_model(HAIR_MODEL_PATH)
    disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)
except Exception as e:
    print(f"Error loading models (stubbing for now): {e}")
    hair_model = None
    disease_model = None

disease_classes = [
    "Acne Keloidalis",
    "Alopecia Areata",
    "Androgenic Alopecia",
    "Dissecting Cellulitis",
    "Folliculitis Decalvans",
    "Telogen Effluvium"
]

# --- IN MEMORY DB ---
scans_db = []

def get_gradcam_heatmap(model, img_array):
    if model is None:
        return np.ones(IMG_SIZE) * 0.5
        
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

@app.post("/analyze")
async def analyze_scan(
    file: UploadFile = File(...),
    name: str = Form(""),
    age: str = Form(""),
    gender: str = Form(""),
    stress: str = Form(""),
    sleep: str = Form(""),
    diet: str = Form(""),
    hair_loss_duration: str = Form(""),
    family_history: str = Form(""),
    scalp_issues: str = Form("")
):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    img = np.array(image)

    img_resized = cv2.resize(img, IMG_SIZE)
    img_array = img_resized / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predictions
    if hair_model and disease_model:
        hair_pred = hair_model.predict(img_array)[0][0]
        hair_label = "Bald" if hair_pred < 0.5 else "Not Bald"
        hair_conf = float(1 - hair_pred if hair_pred < 0.5 else hair_pred) * 100

        disease_pred = disease_model.predict(img_array)[0]
        disease_index = int(np.argmax(disease_pred))
        disease_label = disease_classes[disease_index]
        disease_conf = float(np.max(disease_pred)) * 100

        heatmap = get_gradcam_heatmap(hair_model, img_array)
    else:
        # Mock values if models are not loaded correctly
        hair_label = "Not Bald"
        hair_conf = 85.5
        disease_label = "Androgenic Alopecia"
        disease_conf = 72.3
        heatmap = np.ones((IMG_SIZE[0], IMG_SIZE[1])) * 0.5

    if disease_conf < 60.0:
        disease_label = "Uncertain condition (AI will analyze)"

    # Heatmap processing
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
    
    _, buffer = cv2.imencode('.jpg', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    base64_heatmap = base64.b64encode(buffer).decode('utf-8')
    
    _, buffer_orig = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    base64_orig = base64.b64encode(buffer_orig).decode('utf-8')

    scan_data = {
        "id": f"SCAN-{len(scans_db) + 9022}",
        "name": name,
        "age": age,
        "gender": gender,
        "stress": stress,
        "sleep": sleep,
        "diet": diet,
        "hair_loss_duration": hair_loss_duration,
        "family_history": family_history,
        "scalp_issues": scalp_issues,
        "hair": hair_label,
        "hair_confidence": round(hair_conf, 1),
        "disease": disease_label,
        "disease_confidence": round(disease_conf, 1),
        "heatmap": f"data:image/jpeg;base64,{base64_heatmap}",
        "thumbnail": f"data:image/jpeg;base64,{base64_orig}",
        "timestamp": datetime.datetime.now().strftime("%I:%M %p, %b %d")
    }

    scans_db.append(scan_data)
    return scan_data


class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(request: ChatRequest):
    recent_scan = scans_db[-1] if scans_db else None
    
    if recent_scan:
        context = f"""
Patient Information:
Name: {recent_scan.get('name', 'Unknown')}
Age: {recent_scan.get('age', 'Unknown')}
Gender: {recent_scan.get('gender', 'Unknown')}

Lifestyle:
Stress Level: {recent_scan.get('stress', 'Unknown')}
Sleep Quality: {recent_scan.get('sleep', 'Unknown')}
Diet Quality: {recent_scan.get('diet', 'Unknown')}

Hair History:
Duration: {recent_scan.get('hair_loss_duration', 'Unknown')}
Family History: {recent_scan.get('family_history', 'Unknown')}
Scalp Issues: {recent_scan.get('scalp_issues', 'Unknown')}

AI Analysis:
Hair Condition: {recent_scan.get('hair', 'Unknown')} ({recent_scan.get('hair_confidence', 0)}%)
Detected Disease: {recent_scan.get('disease', 'Unknown')} ({recent_scan.get('disease_confidence', 0)}%)
"""
    else:
        context = "No recent scan data available."

    prompt = f"""
You are a professional dermatologist.
{context}

Patient asks: {request.message}

1. Explain the condition clearly if asked.
2. Identify possible causes.
3. Suggest treatments (medical + natural).
4. Give lifestyle advice.
5. Mention if doctor visit is needed.
"""
    try:
        response = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": prompt}]
        )
        reply = response["message"]["content"]
    except Exception as e:
        print("Ollama error:", e)
        reply = f"Mock AI Response (Ollama connection failed): {request.message} + Context: {recent_scan.get('disease', 'None') if recent_scan else 'None'}"

    return {"response": reply}

@app.get("/scans")
def get_scans():
    return {"scans": list(reversed(scans_db))}

@app.get("/analytics")
def get_analytics():
    if not scans_db:
        return {"avg_confidence": 0, "total_scans": 0, "distribution": {}}
    
    avg_conf = sum(s["disease_confidence"] for s in scans_db) / len(scans_db)
    distribution = {}
    for s in scans_db:
        d = s["disease"]
        distribution[d] = distribution.get(d, 0) + 1
        
    return {
        "avg_confidence": round(avg_conf, 1),
        "total_scans": len(scans_db),
        "distribution": distribution
    }
