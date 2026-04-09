import os
import numpy as np

DATA_PATH = "data"

IMAGE_IDS_PATH = os.path.join(DATA_PATH, "image_ids.npy")
CLUSTER_LABELS_PATH = os.path.join(DATA_PATH, "cluster_labels.npy")

# Load data
image_ids = np.load(IMAGE_IDS_PATH)
cluster_labels = np.load(CLUSTER_LABELS_PATH)

def recommend_similar_cluster_items(query_image_id, top_k=5):
    # Find index of query image
    try:
        idx = np.where(image_ids == query_image_id)[0][0]
    except IndexError:
        print("Image ID not found.")
        return []

    query_cluster = cluster_labels[idx]

    # Get all items in same cluster
    cluster_indices = np.where(cluster_labels == query_cluster)[0]

    # Remove the query image itself
    cluster_indices = cluster_indices[cluster_indices != idx]

    # Limit results
    recommended_indices = cluster_indices[:top_k]

    results = image_ids[recommended_indices]

    return results


# Test block
if __name__ == "__main__":
    test_id = image_ids[0]

    recs = recommend_similar_cluster_items(test_id)

    print("Recommendations from same cluster:")
    for r in recs:
        print("Image ID:", r)
