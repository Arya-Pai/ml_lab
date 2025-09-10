import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 1. Load dataset
data = pd.read_csv("data.csv")
X = data[['x', 'y']]

# 2. Determine optimal clusters using Elbow Method
inertia = []
K_range = range(1, 7)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

# 3. Plot Elbow Curve
plt.plot(K_range, inertia, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia (Sum of squared distances)')
plt.title('Elbow Method for Optimal k')
plt.show()

# 4. Apply K-Means with chosen clusters (e.g., k=3)
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)

# 5. Assign clusters to data
data['Cluster'] = kmeans.labels_
print("Cluster assignments:\n", data)

# 6. Centroids
print("\nCentroids:\n", kmeans.cluster_centers_)

# 7. Plot final clusters
plt.scatter(data['x'], data['y'], c=data['Cluster'], cmap='rainbow', s=100)
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], color='black', marker='X', s=200)
plt.xlabel('X')
plt.ylabel('Y')
plt.title('K-Means Clustering')
plt.show()
