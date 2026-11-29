import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import load_img, img_to_array

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = "train"

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 10


# ============================================================
# 2. CHECK DATASET
# ============================================================

if not os.path.exists(DATA_DIR):
    print("ERROR: train folder not found.")
    print("Make sure your folder structure is:")
    print("Task 3/")
    print("   train/")
    exit()

files = [
    file for file in os.listdir(DATA_DIR)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("Total images found:", len(files))


# ============================================================
# 3. CREATE LABELS FROM FILE NAMES
# ============================================================

image_paths = []
labels = []

for file in files:

    if file.startswith("cat."):
        image_paths.append(os.path.join(DATA_DIR, file))
        labels.append(0)

    elif file.startswith("dog."):
        image_paths.append(os.path.join(DATA_DIR, file))
        labels.append(1)


image_paths = np.array(image_paths)
labels = np.array(labels)

print("Cat images:", np.sum(labels == 0))
print("Dog images:", np.sum(labels == 1))


# ============================================================
# 4. TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("\nTraining images:", len(X_train))
print("Validation images:", len(X_val))


# ============================================================
# 5. DATA GENERATOR
# ============================================================

class ImageGenerator(tf.keras.utils.Sequence):

    def __init__(
        self,
        image_paths,
        labels,
        batch_size=32,
        img_size=128,
        shuffle=True
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.image_paths))

        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):

        batch_indices = self.indices[
            index * self.batch_size:
            (index + 1) * self.batch_size
        ]

        batch_paths = self.image_paths[batch_indices]
        batch_labels = self.labels[batch_indices]

        images = []

        for path in batch_paths:

            image = load_img(
                path,
                target_size=(self.img_size, self.img_size)
            )

            image = img_to_array(image)
            image = image / 255.0

            images.append(image)

        return np.array(images), np.array(batch_labels)

    def on_epoch_end(self):

        if self.shuffle:
            np.random.shuffle(self.indices)


train_data = ImageGenerator(
    X_train,
    y_train,
    batch_size=BATCH_SIZE,
    img_size=IMG_SIZE,
    shuffle=True
)

validation_data = ImageGenerator(
    X_val,
    y_val,
    batch_size=BATCH_SIZE,
    img_size=IMG_SIZE,
    shuffle=False
)


# ============================================================
# 6. BUILD CNN MODEL
# ============================================================

model = Sequential([

    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(2, 2),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(2, 2),

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(2, 2),

    Flatten(),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.5),

    Dense(
        1,
        activation="sigmoid"
    )
])


# ============================================================
# 7. COMPILE MODEL
# ============================================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


print("\nModel Summary:")
model.summary()


# ============================================================
# 8. TRAIN MODEL
# ============================================================

print("\nStarting training...")

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)


# ============================================================
# 9. EVALUATE MODEL
# ============================================================

loss, accuracy = model.evaluate(validation_data)

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy)


# ============================================================
# 10. SAVE MODEL
# ============================================================

model.save("dog_cat_classifier.keras")

print("\nModel saved as dog_cat_classifier.keras")


# ============================================================
# 11. ACCURACY GRAPH
# ============================================================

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

plt.tight_layout()

plt.savefig("accuracy_graph.png")

plt.show()


# ============================================================
# 12. LOSS GRAPH
# ============================================================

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

plt.tight_layout()

plt.savefig("loss_graph.png")

plt.show()


# ============================================================
# 13. MAKE PREDICTIONS
# ============================================================

validation_data.shuffle = False
validation_data.on_epoch_end()

predictions = model.predict(validation_data)

predicted_classes = (
    predictions > 0.5
).astype(int).flatten()

actual_classes = y_val


# ============================================================
# 14. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    actual_classes,
    predicted_classes
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Cat", "Dog"],
    yticklabels=["Cat", "Dog"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()


# ============================================================
# 15. CLASSIFICATION REPORT
# ============================================================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(
    classification_report(
        actual_classes,
        predicted_classes,
        target_names=["Cat", "Dog"]
    )
)


# ============================================================
# 16. FINAL MESSAGE
# ============================================================

print("\n==============================")
print("TASK 3 COMPLETED")
print("==============================")

print("Generated files:")

print("1. dog_cat_classifier.keras")
print("2. accuracy_graph.png")
print("3. loss_graph.png")
print("4. confusion_matrix.png")