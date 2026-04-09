import os
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data"
EMBEDDINGS_PATH = os.path.join(DATA_PATH, "embeddings.npy")
IMAGE_IDS_PATH = os.path.join(DATA_PATH, "image_ids.npy")
CLUSTER_OUTPUT_PATH = os.path.join(DATA_PATH, "cluster_labels.npy")

# ==============================
# CONFIG
# ==============================

N_CLUSTERS = 8   # You can experiment with 6–10

# ==============================
# LOAD DATA
# ==============================

print("Loading embeddings...")
embeddings = np.load(EMBEDDINGS_PATH)

print("Embedding shape:", embeddings.shape)

# ==============================
# OPTIONAL: STANDARDIZE DATA
# ==============================

print("Scaling embeddings...")
scaler = StandardScaler()
embeddings_scaled = scaler.fit_transform(embeddings)

# ==============================
# APPLY K-MEANS
# ==============================

print(f"Training KMeans with {N_CLUSTERS} clusters...")

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(embeddings_scaled)

print("Clustering completed.")

# ==============================
# SAVE RESULTS
# ==============================

np.save(CLUSTER_OUTPUT_PATH, cluster_labels)

print("Cluster labels saved.")
print("Cluster distribution:")

unique, counts = np.unique(cluster_labels, return_counts=True)

for u, c in zip(unique, counts):
    print(f"Cluster {u}: {c} items")
