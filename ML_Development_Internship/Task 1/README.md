# Task 1 – House Price Prediction using Linear Regression

## 1. Project Overview

This project implements a Linear Regression-based machine learning model to predict house prices using selected features from a housing dataset.

The model learns the relationship between house characteristics and their sale prices and uses this relationship to predict prices for new houses.

## 2. Objective

The objective is to develop a machine learning model that predicts the sale price of a house based on three important property features:

- **GrLivArea:** Above-ground living area
- **Bedroom:** Number of bedrooms
- **FullBath:** Number of full bathrooms

**Target Variable:** `SalePrice`

## 3. Dataset

The project uses a housing dataset containing information about residential properties and their sale prices.

**Dataset Source:** Kaggle

**Kaggle Dataset Link:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

**Dataset File Required:** `train.csv`

Download the dataset from Kaggle and place `train.csv` in the same directory as `house_prediction.py` before running the program.

The CSV file is not included in this GitHub repository.

## 4. Machine Learning Algorithm

### Linear Regression

Linear Regression is a supervised machine learning algorithm used to predict continuous numerical values.

In this project, the algorithm learns the relationship between selected house features and their sale prices.

## 5. Methodology

1. Load the housing dataset.
2. Explore the dataset.
3. Select relevant input features.
4. Select the target variable.
5. Perform the required preprocessing.
6. Split the dataset into training and testing sets.
7. Train the Linear Regression model.
8. Predict house prices using test data.
9. Evaluate the model.
10. Generate visualizations.

## 6. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## 7. Model Evaluation

The model is evaluated using:

- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **R² Score**

These metrics help measure the difference between actual and predicted house prices.

## 8. Visualizations and Outputs

The program generates:

<img width="400" height="400" alt="square_footage_vs_price" src="https://github.com/user-attachments/assets/726834a9-fdcf-4bbd-bb81-379afd27668d" />
<img width="400" height="400" alt="bedrooms_vs_price" src="https://github.com/user-attachments/assets/b0b7b27c-1446-4a92-9b2a-b42aceb49541" />
<img width="400" height="400" alt="bathrooms_vs_price" src="https://github.com/user-attachments/assets/2fe12d03-2f90-4bc9-8450-5b75c36e1f0d" />
<img width="400" height="400" alt="actual_vs_predicted" src="https://github.com/user-attachments/assets/f107eda7-410b-4f73-86af-8926d8b2bbb7" />

These outputs help understand the relationship between house features and prices and compare actual prices with predicted prices.

## 9. Project Structure

```text
Task-1/
│
├── house_prediction.py
├── requirements.txt
├── README.md
├── train.csv
```

The original training dataset `train.csv` is downloaded separately from Kaggle and is not uploaded to GitHub.

## 10. How to Run

### Step 1: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 2: Download the dataset

Download the dataset from the Kaggle link above and place the file named `train.csv` in the Task-1 folder.

### Step 3: Run the program

```bash
python house_prediction.py
```

The program loads the dataset, trains the Linear Regression model, predicts house prices, evaluates the model, and generates output files and visualizations.

## 11. Result

The Linear Regression model predicts house prices based on selected property features. Its performance is evaluated using MAE, MSE, and R² Score, along with visual comparisons of actual and predicted prices.

## 12. Internship Details

- **Organization:** SkillCraft Technology
- **Program:** Machine Learning Internship
- **Task:** Implement a Linear Regression model to predict house prices based on selected features.
