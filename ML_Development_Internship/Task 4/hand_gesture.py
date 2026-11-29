import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical


# ==============================
# SETTINGS
# ==============================

DATA_DIR = "leapGestRecog"

IMG_SIZE = 128
NUM_CLASSES = 10

CATEGORIES = [
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c",
    "10_down"
]


# ==============================
# LOAD DATASET
# ==============================

images = []
labels = []

print("Loading dataset...")

for person in os.listdir(DATA_DIR):

    person_path = os.path.join(DATA_DIR, person)

    if not os.path.isdir(person_path):
        continue

    for class_index, category in enumerate(CATEGORIES):

        category_path = os.path.join(person_path, category)

        if not os.path.isdir(category_path):
            continue

        for image_name in os.listdir(category_path):

            image_path = os.path.join(category_path, image_name)

            try:
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

                if image is None:
                    continue

                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

                images.append(image)
                labels.append(class_index)

            except Exception:
                pass


print("Dataset loaded!")
print("Total images:", len(images))


# ==============================
# CONVERT TO NUMPY
# ==============================

X = np.array(images, dtype=np.float32)
y = np.array(labels)

# Normalize pixels
X = X / 255.0

# Add channel dimension
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# One-hot encode labels
y = to_categorical(y, NUM_CLASSES)


# ==============================
# TRAIN / TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# ==============================
# CNN MODEL
# ==============================

model = Sequential([

    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(IMG_SIZE, IMG_SIZE, 1)
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.5),

    Dense(NUM_CLASSES, activation="softmax")
])


# ==============================
# COMPILE
# ==============================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# ==============================
# TRAIN
# ==============================

print("\nStarting training...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)


# ==============================
# EVALUATE
# ==============================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n==============================")
print("MODEL RESULTS")
print("==============================")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# ==============================
# SAVE MODEL
# ==============================

model.save("hand_gesture_model.keras")

print("\nModel saved as:")
print("hand_gesture_model.keras")


# ==============================
# ACCURACY GRAPH
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("accuracy.png")
plt.show()


# ==============================
# LOSS GRAPH
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig("loss.png")
plt.show()


# ==============================
# CLASSIFICATION REPORT
# ==============================

y_pred = model.predict(X_test, verbose=0)

y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("\nClassification Report:\n")

print(
    classification_report(
        y_true_classes,
        y_pred_classes,
        target_names=CATEGORIES
    )
)


# ==============================
# CONFUSION MATRIX
# ==============================

cm = confusion_matrix(
    y_true_classes,
    y_pred_classes
)

plt.figure(figsize=(10, 8))

plt.imshow(cm)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.xticks(
    range(NUM_CLASSES),
    CATEGORIES,
    rotation=45
)

plt.yticks(
    range(NUM_CLASSES),
    CATEGORIES
)

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()