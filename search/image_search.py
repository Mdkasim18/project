import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
from models.resnet_model import load_resnet_model

DATA_PATH = "data"
IMAGES_PATH = os.path.join(DATA_PATH, "images")
EMBEDDINGS_PATH = os.path.join(DATA_PATH, "embeddings.npy")
IMAGE_IDS_PATH = os.path.join(DATA_PATH, "image_ids.npy")

IMG_SIZE = (224, 224)

# ==============================
# LOAD STORED DATA
# ==============================

embeddings = np.load(EMBEDDINGS_PATH)
image_ids = np.load(IMAGE_IDS_PATH)

model = load_resnet_model()

# ==============================
# COSINE SIMILARITY FUNCTION
# ==============================

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ==============================
# EXTRACT EMBEDDING FOR QUERY IMAGE
# ==============================

def extract_query_embedding(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    features = model.predict(img_array, verbose=0)
    return features.flatten()


# ==============================
# SEARCH FUNCTION
# ==============================

def search_similar_images(query_image_path, top_k=5):
    query_embedding = extract_query_embedding(query_image_path)

    similarities = []

    for i, emb in enumerate(embeddings):
        score = cosine_similarity(query_embedding, emb)
        similarities.append((image_ids[i], score))

    # Sort by similarity score (descending)
    similarities = sorted(similarities, key=lambda x: x[1], reverse=True)

    # Return top_k results
    top_results = similarities[:top_k]

    return top_results


# ==============================
# TEST BLOCK
# ==============================

if __name__ == "__main__":
    test_image = os.path.join(IMAGES_PATH, f"{image_ids[0]}.jpg")

    results = search_similar_images(test_image)

    print("Top similar images:")
    for img_id, score in results:
        print(f"Image ID: {img_id} | Similarity: {score:.4f}")
