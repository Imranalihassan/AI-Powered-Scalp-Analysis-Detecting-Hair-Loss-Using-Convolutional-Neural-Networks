import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
MODEL_PATH = "models/hair_model.h5"
IMAGE_PATH = "test.jpg"
IMG_SIZE = (224, 224)

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH)

# =========================
# LOAD IMAGE
# =========================
img = cv2.imread(IMAGE_PATH)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img, IMG_SIZE)

img_array = img_resized / 255.0
img_array = np.expand_dims(img_array, axis=0)

# =========================
# PREDICTION
# =========================
prediction = model.predict(img_array)[0][0]

label = "Bald" if prediction < 0.5 else "Not Bald"
confidence = 1 - prediction if prediction < 0.5 else prediction

print(f"\nPrediction: {label}")
print(f"Confidence: {confidence:.2f}")

# =========================
# GET BASE MODEL
# =========================
base_model = model.layers[0]

# Find last Conv2D layer automatically
last_conv_layer_name = None
for layer in reversed(base_model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer_name = layer.name
        break

print("Using last conv layer:", last_conv_layer_name)

# =========================
# GRAD-CAM FUNCTION
# =========================
def get_gradcam_heatmap(base_model, img_array, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [base_model.input],
        [base_model.get_layer(last_conv_layer_name).output, base_model.output]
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
# GENERATE HEATMAP
# =========================
heatmap = get_gradcam_heatmap(base_model, img_array, last_conv_layer_name)

# =========================
# OVERLAY HEATMAP
# =========================
heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
heatmap = np.uint8(255 * heatmap)

heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)

# =========================
# DISPLAY RESULTS
# =========================
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(heatmap, cmap='jet')
plt.title("Heatmap")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(overlay)
plt.title(f"{label} ({confidence:.2f})")
plt.axis("off")

plt.tight_layout()
plt.show()