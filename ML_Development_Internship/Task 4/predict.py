import sys
import os
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array


# ==============================
# SETTINGS
# ==============================

MODEL_PATH = "hand_gesture_model.keras"
IMG_SIZE = 128

GESTURES = [
    "Palm",
    "L",
    "Fist",
    "Fist Moved",
    "Thumb",
    "Index",
    "OK",
    "Palm Moved",
    "C",
    "Down"
]


# ==============================
# CHECK IMAGE
# ==============================

if len(sys.argv) != 2:
    print("Usage: python predict.py <image_name>")
    print("Example: python predict.py test.png")
    sys.exit()


IMAGE_PATH = sys.argv[1]


if not os.path.exists(IMAGE_PATH):
    print("ERROR: Image not found:", IMAGE_PATH)
    sys.exit()


# ==============================
# LOAD MODEL
# ==============================

model = load_model(MODEL_PATH)


# ==============================
# LOAD IMAGE
# ==============================

img = load_img(
    IMAGE_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale"
)

img_array = img_to_array(img)

# Same preprocessing used during training
img_array = img_array / 255.0

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)


# ==============================
# PREDICTION
# ==============================

prediction = model.predict(
    img_array,
    verbose=0
)[0]

predicted_index = np.argmax(prediction)

predicted_gesture = GESTURES[predicted_index]

confidence = prediction[predicted_index] * 100


# ==============================
# RESULT
# ==============================

print("\n==============================")
print("HAND GESTURE RECOGNITION")
print("==============================")

print("Image:", IMAGE_PATH)
print("Prediction:", predicted_gesture)
print("Confidence:", round(confidence, 2), "%")

print("==============================")