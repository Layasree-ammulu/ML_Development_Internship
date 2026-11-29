import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. Load Dataset
# ==========================================

df = pd.read_csv("Mall_Customers.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# 2. Select Features
# ==========================================

# We use Annual Income and Spending Score
# for customer segmentation.

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]


# ==========================================
# 3. Standardize the Features
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================
# 4. Elbow Method
# ==========================================

inertia = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    inertia.append(kmeans.inertia_)


# Plot Elbow Method

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    inertia,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")

plt.grid(True)

plt.savefig("elbow_method.png")

plt.show()


# ==========================================
# 5. Train K-Means Model
# ==========================================

# From the Elbow Method, K = 5 is selected.

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)


# ==========================================
# 6. Add Cluster Labels to Dataset
# ==========================================

df["Cluster"] = clusters + 1


# ==========================================
# 7. Display Customer Segments
# ==========================================

print("\nCustomer Segmentation Results:")

print(
    df[
        [
            "CustomerID",
            "Gender",
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Cluster"
        ]
    ].head(20)
)


# ==========================================
# 8. Display Number of Customers in Each Cluster
# ==========================================

print("\nCustomers in Each Cluster:")

print(df["Cluster"].value_counts().sort_index())


# ==========================================
# 9. Calculate Cluster Characteristics
# ==========================================

cluster_summary = df.groupby("Cluster")[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
].mean()

print("\nCluster Characteristics:")

print(cluster_summary)


# ==========================================
# 10. Visualize Customer Segments
# ==========================================

plt.figure(figsize=(9, 6))

for cluster in sorted(df["Cluster"].unique()):

    cluster_data = df[df["Cluster"] == cluster]

    plt.scatter(
        cluster_data["Annual Income (k$)"],
        cluster_data["Spending Score (1-100)"],
        label=f"Cluster {cluster}",
        s=70
    )


# Convert cluster centers back to original scale

centers_scaled = kmeans.cluster_centers_

centers = scaler.inverse_transform(centers_scaled)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=200,
    label="Cluster Centers"
)


plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")

plt.legend()
plt.grid(True)

plt.savefig("customer_segments.png")

plt.show()


# ==========================================
# 11. Save Results
# ==========================================

df.to_csv(
    "customer_segments.csv",
    index=False
)

print("\nCustomer segmentation completed successfully.")

print("\nFiles generated:")

print("- elbow_method.png")
print("- customer_segments.png")
print("- customer_segments.csv")