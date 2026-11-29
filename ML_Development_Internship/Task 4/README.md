# Task 4 – Hand Gesture Recognition using CNN

## 1. Project Overview

This project implements a **Hand Gesture Recognition system using a Convolutional Neural Network (CNN)**.

The model is trained on the LeapGestRecog dataset to recognize different hand gestures from images.

## 2. Objective

The objective is to build a deep learning model that can classify different hand gestures from input images using a CNN.

## 3. Dataset

The project uses the **LeapGestRecog dataset**, which contains images of different hand gestures organized into different gesture classes.

**Dataset Source:** Kaggle

**Kaggle Dataset Link:** https://www.kaggle.com/datasets/gti-upm/leapgestrecog

Download the dataset and extract it into a folder named `leapGestRecog` inside the Task-4 directory.

The image dataset is not included in this GitHub repository.

## 4. Deep Learning Algorithm

### Convolutional Neural Network (CNN)

A Convolutional Neural Network is used for image classification.

CNNs are effective for extracting important image features such as edges, shapes, and patterns.

In this project, the CNN learns visual patterns from hand gesture images and classifies them into their corresponding gesture categories.

## 5. Methodology

1. Load the hand gesture dataset.
2. Preprocess and resize the images.
3. Assign labels to the gesture classes.
4. Split the dataset into training and testing data.
5. Build and train a CNN model.
6. Evaluate the trained model.
7. Generate accuracy and loss graphs.
8. Generate a confusion matrix.
9. Use the trained model to predict gestures from new images.

## 6. Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn

## 7. Model Evaluation

The CNN model is evaluated using:

- Accuracy
- Training and validation loss
- Confusion Matrix
- Classification results

## 8. Visualizations and Outputs

The project generates:

<img width="400" height="400" alt="accuracy" src="https://github.com/user-attachments/assets/73087bb6-2546-467d-9a97-0c435410d6c5" />
<img width="400" height="400" alt="confusion_matrix" src="https://github.com/user-attachments/assets/71c5f1be-206d-4d72-8c50-03ed06ea5b6a" />
<img width="400" height="400" alt="loss" src="https://github.com/user-attachments/assets/65cef8ce-1eab-47f9-a2f5-338b953cd9bb" />


## 9. Project Structure

```text
Task-4/
│
├── hand_gesture.py
├── predict.py
├── requirements.txt
├── README.md
```

The `leapGestRecog/` dataset folder is downloaded separately from Kaggle and is not uploaded to GitHub.

## 10. How to Run

### Step 1: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 2: Download and prepare the dataset

Download the LeapGestRecog dataset from Kaggle and extract it into the Task-4 directory.

Make sure the extracted dataset folder is named `leapGestRecog` and retains the original participant and gesture-category folder structure expected by the program.

### Step 3: Train the model

```bash
python hand_gesture.py
```

The program loads the dataset, preprocesses the images, trains the CNN model, evaluates its performance, and generates visualization files.

### Step 4: Predict a new hand gesture

The prediction program accepts an image path as a command-line argument:

```bash
python predict.py path/to/your/image.png
```

Replace the example path with the location of your test image.

The program loads the trained model and predicts the hand gesture from the input image.

## 11. Result

The CNN model learns different hand gesture patterns from the dataset and classifies hand gesture images into their corresponding categories.

Accuracy, loss, and confusion matrix visualizations are generated to evaluate the model's performance.

## 12. Internship Details

- **Organization:** SkillCraft Technology
- **Program:** Machine Learning Internship
- **Task:** Hand Gesture Recognition using CNN.
