# Task 3 – Dogs vs Cats Image Classification using CNN

## 1. Project Overview

This project implements a Convolutional Neural Network (CNN)-based deep learning model to classify images as either a cat or a dog.

The model learns visual features from cat and dog images and uses these learned features to predict the class of new images.

The project also includes a separate prediction program that can classify a new image using the trained model.

## 2. Objective

The objective is to develop a deep learning model that automatically classifies images into two categories:

- **Cat**
- **Dog**

## 3. Dataset

The project uses a Cats vs Dogs image dataset containing images of cats and dogs.

The class labels are identified from image filenames:

- `cat.*` → Cat → Label `0`
- `dog.*` → Dog → Label `1`

The dataset is divided into:

- 80% Training Data
- 20% Validation Data

Images are resized to **128 × 128 pixels** and normalized before being passed to the model.

**Dataset Source:** Kaggle

**Kaggle Dataset Link:** https://www.kaggle.com/competitions/dogs-vs-cats/data

Download the dataset from Kaggle and arrange the image files in a folder named `train`, as expected by the training program.

The image dataset is not included in this GitHub repository.

## 4. Deep Learning Algorithm

### Convolutional Neural Network (CNN)

A Convolutional Neural Network is a deep learning algorithm commonly used for image classification.

In this project, the CNN learns important visual features through convolution and pooling layers and classifies images as either Cat or Dog.

The model includes:

- Convolutional Layers
- Max Pooling Layers
- Flatten Layer
- Dense Layer
- Dropout Layer
- Sigmoid Output Layer

## 5. Methodology

1. Load the Cats vs Dogs dataset.
2. Identify image labels from filenames.
3. Resize the images.
4. Normalize pixel values.
5. Split the dataset into training and validation sets.
6. Create a CNN model.
7. Compile the model using the Adam optimizer and Binary Crossentropy loss.
8. Train the model.
9. Evaluate the model using validation data.
10. Generate accuracy and loss graphs.
11. Generate a confusion matrix.
12. Generate a classification report.
13. Save the trained model.
14. Use the trained model to predict new images.

## 6. Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## 7. Model Evaluation

The trained CNN model is evaluated using:

- Validation Accuracy
- Validation Loss
- Confusion Matrix
- Precision
- Recall
- F1-Score

## 8. Visualizations and Outputs

The program generates:

<img width="400" height="400" alt="accuracy_graph" src="https://github.com/user-attachments/assets/b808968d-26ea-4d25-ae3d-ec71419c0092" />
<img width="400" height="400" alt="confusion_matrix" src="https://github.com/user-attachments/assets/4cec7bca-b187-4e38-829f-15a5bd1e6ca0" />
<img width="400" height="400" alt="loss_graph" src="https://github.com/user-attachments/assets/c5dbdcf2-bd49-4106-b879-ddc9d7de6995" />


## 9. Project Structure

```text
Task-3/
│
├── dogs_cats.py
├── predict.py
├── README.md
```

The `train/` image dataset folder is downloaded separately from Kaggle and is not uploaded to GitHub.

## 10. How to Run

### Step 1: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 2: Download and prepare the dataset

Download the Cats vs Dogs dataset from Kaggle.

Place the image files in a folder named `train` in the Task-3 directory. The filenames must retain the `cat` or `dog` prefixes used by the program to identify labels.

### Step 3: Train the model

```bash
python dogs_cats.py
```

The program loads the images, preprocesses the data, trains the CNN model, evaluates its performance, saves the trained model, and generates visualizations.

### Step 4: Predict a new image

Place a test image in the project directory and update the `IMAGE_PATH` variable in `predict.py` to match its filename.

For example:

```python
IMAGE_PATH = "train_test.jpg"
```

Run:

```bash
python predict.py
```

The program predicts whether the image contains a Cat or Dog and displays the prediction confidence.

## 11. Result

The CNN model classifies images into Cat and Dog categories based on the visual features learned during training.

The trained model is saved as `dog_cat_classifier.keras` and can be used to classify new images without retraining.

## 12. Internship Details

- **Organization:** SkillCraft Technology
- **Program:** Machine Learning Internship
- **Task:** Implement a CNN model to classify images of cats and dogs.
