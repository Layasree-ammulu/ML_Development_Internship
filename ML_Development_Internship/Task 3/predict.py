import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

# ==============================
# SETTINGS
# ==============================

MODEL_PATH = "dog_cat_classifier.keras"
IMAGE_PATH = "train_test.jpg"
IMG_SIZE = 128

# ==============================
# LOAD MODEL
# ==============================

model = load_model(MODEL_PATH)

# ==============================
# LOAD IMAGE
# ==============================

img = load_img(
    IMAGE_PATH,
    target_size=(IMG_SIZE, IMG_SIZE)
)

img_array = img_to_array(img)

# Same preprocessing used during training
img_array = img_array / 255.0

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# ==============================
# PREDICTION
# ==============================

prediction = model.predict(img_array, verbose=0)[0][0]

print("\n==============================")
print("IMAGE CLASSIFICATION")
print("==============================")

print("Prediction value:", prediction)

if prediction > 0.5:
    print("Prediction: DOG 🐶")
    print("Confidence:", round(prediction * 100, 2), "%")
else:
    print("Prediction: CAT 🐱")
    print("Confidence:", round((1 - prediction) * 100, 2), "%")