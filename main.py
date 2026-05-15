import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans




# Load Dataset
data = pd.read_csv("data/Mall_Customers.csv")

# Show First 5 Rows
print(data.head())

# Dataset Information
print(data.info())

# Statistical Summary
print(data.describe())

# Select Features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

print(X.head())

# Find WCSS for different clusters

wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

print(wcss)


# Elbow Method Graph

plt.plot(range(1,11), wcss)

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.show()


# Apply KMeans

kmeans = KMeans(n_clusters=5, random_state=42)

y_kmeans = kmeans.fit_predict(X)

print(y_kmeans)

# Result Analysis

print("\nCustomer Segments Analysis\n")

print("Cluster 1 -> High Income & High Spending Customers")

print("Cluster 2 -> High Income & Low Spending Customers")

print("Cluster 3 -> Low Income & High Spending Customers")

print("Cluster 4 -> Low Income & Low Spending Customers")

print("Cluster 5 -> Average Income & Average Spending Customers")



# Visualization

plt.figure(figsize=(8,6))

plt.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=y_kmeans,
    cmap='rainbow'
)

plt.xlabel("Annual Income")

plt.ylabel("Spending Score")

plt.title("Customer Segmentation")

plt.show()


