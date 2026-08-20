import cv2
import numpy as np
from PIL import Image

def analyze_hair(image):
    # Convert to OpenCV format
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect brightness (bald areas are brighter)
    brightness = np.mean(gray)

    # Simple logic
    if brightness > 150:
        stage = "Stage 4 (Advanced thinning)"
        risk = "High"
    elif brightness > 120:
        stage = "Stage 3 (Moderate thinning)"
        risk = "Medium"
    else:
        stage = "Stage 2 (Early thinning)"
        risk = "Low"

    return stage, risk