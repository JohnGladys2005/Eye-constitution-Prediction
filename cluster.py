# STEP 1: Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

# STEP 2: Load your dataset
df = pd.read_csv("eye_features_labeled.csv")

# STEP 3: Select features for clustering
features = ['aspect_ratio', 'dominant_hue', 'redness', 'white_area', 'sharpness']
X = df[features]
y = df['label']  # actual Siddha label

# STEP 4: Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 5: Dimensionality Reduction for Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

tsne = TSNE(n_components=2, perplexity=10, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)

# STEP 6: KMeans Clustering (optional)
kmeans = KMeans(n_clusters=3, random_state=42)
df['kmeans_cluster'] = kmeans.fit_predict(X_scaled)

# STEP 7: Plot PCA
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette='Set1')
plt.title("PCA - Eye Feature Clustering by Constitution")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.grid(True)
plt.show()

# STEP 8: Plot t-SNE
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue=y, palette='Set2')
plt.title("t-SNE - Eye Feature Clustering by Constitution")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.grid(True)
plt.show()

# STEP 9: Pairplot for all features
sns.pairplot(df[features + ['label']], hue='label', palette='husl')
plt.suptitle("Feature Distributions by Constitution Type", y=1.02)
plt.show()
