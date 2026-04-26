import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

# -----------------------------
# Create required folders
# -----------------------------
if not os.path.exists("graphs"):
    os.makedirs("graphs")
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("data/Mall_Customers.csv")
print("Total Customers:", len(df))

# -----------------------------
# Feature Selection
# -----------------------------
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# -----------------------------
# Data Preprocessing (Scaling)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Elbow Method (Find optimal K)
# -----------------------------
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.savefig("graphs/elbow.png")
plt.close()

# -----------------------------
# Apply K-Means
# -----------------------------
kmeans = KMeans(n_clusters=4, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# -----------------------------
# Save Results
# -----------------------------
df.to_csv("outputs/cluster_summary.csv", index=False)

# -----------------------------
# Visualization
# -----------------------------
plt.scatter(df['Annual Income (k$)'],
            df['Spending Score (1-100)'],
            c=df['Cluster'])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")
plt.savefig("graphs/clusters.png")
plt.close()

# -----------------------------
# Cluster Analysis
# -----------------------------
print("\nCluster Summary:")
print(df.groupby('Cluster').mean(numeric_only=True))  # Fix applied here
print("\nCustomer Segmentation Completed")