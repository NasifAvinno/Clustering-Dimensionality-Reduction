import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage


iris = load_iris()
X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)

print("First 5 rows:")
display(df.head())

print("Dataset Shape:", df.shape)

print("\nTarget Classes:")
print(iris.target_names)


# standarizing dataset
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Standardized Data:")
print(X_scaled[:5])


# applying k-means clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

print("Cluster Labels:")
print(kmeans_labels)


# applying elbow method
wcss = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)


# Ploting elbow Graph
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker='o'
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Inertia)")
plt.xticks(range(1, 11))
plt.grid(True)

plt.show()


# Visualizing K-Means clusters in 2D
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap='viridis',
    s=50
)

plt.title("K-Means Clustering on Iris Dataset")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.colorbar(label="Cluster")
plt.show()


# evaluating K-Means clustering
ari_kmeans = adjusted_rand_score(y, kmeans_labels)

silhouette_kmeans = silhouette_score(
    X_scaled,
    kmeans_labels
)

print("K-Means ARI:", ari_kmeans)
print("K-Means Silhouette Score:", silhouette_kmeans)


# applying PCA
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    X_pca,
    columns=['Principal Component 1', 'Principal Component 2']
)

print(pca_df.head())

plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap='viridis',
    s=50
)

plt.title("PCA - Iris Dataset (2 Components)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.colorbar(label="Actual Species")
plt.show()


# Explained variance
explained_variance = pca.explained_variance_ratio_

print("Explained Variance Ratio:")
print(explained_variance)

print(
    "Total Explained Variance:",
    sum(explained_variance)
)

plt.figure(figsize=(7, 5))

plt.bar(
    ['PC1', 'PC2'],
    explained_variance,
    color=['skyblue', 'orange']
)

plt.title("Explained Variance Ratio")
plt.ylabel("Variance Explained")
plt.xlabel("Principal Components")

plt.show()


# K-Means on original data
kmeans_original = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

original_labels = kmeans_original.fit_predict(X_scaled)


# K-Means on PCA data
kmeans_pca = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

pca_labels = kmeans_pca.fit_predict(X_pca)


# Comparing
original_ari = adjusted_rand_score(y, original_labels)

pca_ari = adjusted_rand_score(y, pca_labels)

print("Original Data ARI:", original_ari)

print("PCA Data ARI:", pca_ari)


# Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Original data
axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=original_labels,
    cmap='viridis',
    s=50
)

axes[0].set_title("K-Means on Original Data")
axes[0].set_xlabel("Sepal Length")
axes[0].set_ylabel("Sepal Width")


# PCA data
axes[1].scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=pca_labels,
    cmap='viridis',
    s=50
)

axes[1].set_title("K-Means on PCA Data")
axes[1].set_xlabel("Principal Component 1")
axes[1].set_ylabel("Principal Component 2")

plt.tight_layout()
plt.show()


# Hierarchical Clustering
# Applying Agglomerative Clustering
hierarchical = AgglomerativeClustering(
    n_clusters=3,
    linkage='ward'
)

hierarchical_labels = hierarchical.fit_predict(X_scaled)

print("Hierarchical Cluster Labels:")
print(hierarchical_labels)


# Drawing the Dendrogram
# Calculate linkage matrix
linked = linkage(
    X_scaled,
    method='ward'
)

# Plot dendrogram
plt.figure(figsize=(12, 6))

dendrogram(
    linked,
    truncate_mode='lastp',
    p=30,
    leaf_rotation=90,
    leaf_font_size=10
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points / Clusters")
plt.ylabel("Euclidean Distance")

plt.show()


# Visualizing Hierarchical Clusters
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=hierarchical_labels,
    cmap='viridis',
    s=50
)

plt.title("Hierarchical Clustering - Iris Dataset")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.colorbar(label="Cluster")
plt.show()


# Comparing Hierarchical Clustering with K-Means
# Calculate ARI scores
ari_hierarchical = adjusted_rand_score(
    y,
    hierarchical_labels
)

ari_kmeans = adjusted_rand_score(
    y,
    original_labels
)

print("K-Means ARI:", ari_kmeans)

print("Hierarchical ARI:", ari_hierarchical)


# Comparison graph
methods = ['K-Means', 'Hierarchical']

scores = [
    ari_kmeans,
    ari_hierarchical
]

plt.figure(figsize=(7, 5))

plt.bar(
    methods,
    scores,
    color=['skyblue', 'orange']
)

plt.title("K-Means vs Hierarchical Clustering")
plt.ylabel("Adjusted Rand Index")
plt.ylim(0, 1)

plt.show()



# DBSCAN
# Applying DBSCAN
dbscan = DBSCAN(
    eps=0.5,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(X_scaled)

print("DBSCAN Cluster Labels:")
print(dbscan_labels)

# Count clusters and noise points
n_clusters = len(set(dbscan_labels)) - (
    1 if -1 in dbscan_labels else 0
)

n_noise = np.sum(dbscan_labels == -1)

print("Number of Clusters:", n_clusters)
print("Number of Noise Points:", n_noise)


# Experimenting with different eps and min_samples values
# Different parameter combinations
eps_values = [0.3, 0.5, 0.7, 1.0]
min_samples_values = [3, 5, 10]

results = []

for eps in eps_values:

    for min_samples in min_samples_values:

        dbscan_test = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        labels = dbscan_test.fit_predict(X_scaled)

        clusters = len(set(labels)) - (
            1 if -1 in labels else 0
        )

        noise = np.sum(labels == -1)

        results.append({
            'eps': eps,
            'min_samples': min_samples,
            'clusters': clusters,
            'noise_points': noise
        })

results_df = pd.DataFrame(results)

display(results_df)


# Ploting DBSCAN clusters with noise highlighted
dbscan = DBSCAN(
    eps=0.5,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(X_scaled)

noise_mask = dbscan_labels == -1

plt.figure(figsize=(8, 6))

plt.scatter(
    X[~noise_mask, 0],
    X[~noise_mask, 1],
    c=dbscan_labels[~noise_mask],
    cmap='viridis',
    s=50,
    label='Clusters'
)

plt.scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    color='red',
    marker='x',
    s=100,
    label='Noise Points'
)

plt.title("DBSCAN Clustering with Noise Points")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.legend()
plt.show()


# Comparing DBSCAN with K-Means
# K-Means
kmeans_final = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_final_labels = kmeans_final.fit_predict(X_scaled)


# DBSCAN
dbscan_final = DBSCAN(
    eps=0.5,
    min_samples=5
)

dbscan_final_labels = dbscan_final.fit_predict(X_scaled)


# Calculating ARI
ari_kmeans = adjusted_rand_score(
    y,
    kmeans_final_labels
)

ari_dbscan = adjusted_rand_score(
    y,
    dbscan_final_labels
)

print("K-Means ARI:", ari_kmeans)

print("DBSCAN ARI:", ari_dbscan)


# Ploting comparison
plt.figure(figsize=(8, 5))

plt.bar(
    ['K-Means', 'DBSCAN'],
    [ari_kmeans, ari_dbscan],
    color=['skyblue', 'orange']
)

plt.title("K-Means vs DBSCAN")
plt.ylabel("Adjusted Rand Index")
plt.ylim(0, 1)

plt.show()


# Comparison of all clustering algorithms
# Calculating ARI scores

kmeans_ari = adjusted_rand_score(
    y,
    kmeans_final_labels
)

hierarchical_ari = adjusted_rand_score(
    y,
    hierarchical_labels
)

dbscan_ari = adjusted_rand_score(
    y,
    dbscan_final_labels
)

# Creating comparison table
comparison = pd.DataFrame({
    'Algorithm': [
        'K-Means',
        'Hierarchical Clustering',
        'DBSCAN'
    ],

    'ARI Score': [
        kmeans_ari,
        hierarchical_ari,
        dbscan_ari
    ]
})

display(comparison)

# Plot comparison
plt.figure(figsize=(9, 5))

sns.barplot(
    data=comparison,
    x='Algorithm',
    y='ARI Score'
)

plt.title("Comparison of Clustering Algorithms")
plt.ylabel("Adjusted Rand Index")
plt.xticks(rotation=15)
plt.ylim(0, 1)

plt.show()
