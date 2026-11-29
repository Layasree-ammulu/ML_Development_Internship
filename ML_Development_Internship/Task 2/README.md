# Task 2 – Customer Segmentation using K-Means Clustering

## 1. Project Overview

This project implements K-Means Clustering to segment customers of a retail store based on their annual income and spending score.

The model groups customers with similar characteristics into different clusters.

## 2. Objective

The objective is to identify different customer segments based on:

- Annual Income
- Spending Score

Customer segmentation helps identify groups of customers with similar purchasing characteristics.

## 3. Dataset

The project uses the **Mall Customers Dataset**.

The dataset contains the following information:

- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

The main features used for clustering are:

- **Annual Income (k$)**
- **Spending Score (1-100)**

**Dataset Source:** Kaggle

**Kaggle Dataset Link:** [Add your original Kaggle dataset link here]

**Dataset File Required:** `Mall_Customers.csv`

Download the dataset from Kaggle and place `Mall_Customers.csv` in the same directory as `customer_segmentation.py` before running the program.

The CSV file is not included in this GitHub repository.

## 4. Machine Learning Algorithm

### K-Means Clustering

K-Means is an unsupervised machine learning algorithm used to divide data into a predefined number of clusters.

In this project, K-Means groups customers based on their annual income and spending score.

## 5. Data Preprocessing

The selected features are standardized using **StandardScaler** before applying K-Means clustering.

This ensures that the features are scaled for the clustering algorithm.

## 6. Elbow Method

The Elbow Method is used to determine a suitable number of clusters.

The program calculates inertia for values of K from 1 to 10.

Based on the Elbow Method, **K = 5** is selected for the final K-Means model.

The resulting graph is saved as `elbow_method.png`.

## 7. Methodology

1. Load the customer dataset.
2. Explore the dataset.
3. Check for missing values.
4. Select Annual Income and Spending Score.
5. Standardize the selected features.
6. Apply the Elbow Method.
7. Select K = 5.
8. Train the K-Means clustering model.
9. Assign cluster labels to customers.
10. Analyze the characteristics of each cluster.
11. Visualize the customer segments.
12. Save the clustered dataset.

## 8. Cluster Analysis

The project calculates the average values of:

- Age
- Annual Income
- Spending Score

It also displays the number of customers present in each cluster.

## 9. Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib

## 10. Visualizations and Outputs

The project generates:

- `elbow_method.png` – Inertia values for different cluster counts.
- `customer_segments.png` – Customer clusters and their centers.
- `customer_segments.csv` – Dataset with assigned cluster labels.
- `output.txt` – Program output.

## 11. Project Structure

```text
Task-2/
│
├── customer_segmentation.py
├── requirements.txt
├── README.md
├── elbow_method.png
├── customer_segments.png
├── customer_segments.csv
└── output.txt
```

The original `Mall_Customers.csv` dataset is downloaded separately from Kaggle and is not uploaded to GitHub.

## 12. How to Run

### Step 1: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 2: Download the dataset

Download the Mall Customers dataset from the Kaggle link above and place it in the Task-2 folder with the filename `Mall_Customers.csv`.

### Step 3: Run the program

```bash
python customer_segmentation.py
```

The program loads the dataset, preprocesses the features, applies K-Means clustering, generates visualizations, analyzes the clusters, and saves the clustering results.

## 13. Result

The K-Means clustering model divides customers into five clusters based on annual income and spending score. The project also analyzes the characteristics of each cluster and visualizes the resulting customer segments.

## 14. Internship Details

- **Organization:** SkillCraft Technology
- **Program:** Machine Learning Internship
- **Task:** Create a K-Means clustering algorithm to group customers of a retail store based on their purchase history.