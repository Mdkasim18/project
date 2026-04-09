import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = "data"
CSV_PATH = os.path.join(DATA_PATH, "cleaned_styles.csv")

# ==============================
# LOAD DATA
# ==============================

df = pd.read_csv(CSV_PATH)

# Create combined text field
# Fill missing values safely
df["productDisplayName"] = df["productDisplayName"].fillna("")

df["combined_text"] = (
    df["articleType"].astype(str) + " " +
    df["baseColour"].astype(str) + " " +
    df["gender"].astype(str) + " " +
    df["usage"].astype(str) + " " +
    df["productDisplayName"].astype(str)
)


df["combined_text"] = df["combined_text"].fillna("")
df["combined_text"] = df["combined_text"].str.lower()

# ==============================
# TF-IDF VECTORIZATION
# ==============================

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["combined_text"])

print("TF-IDF matrix shape:", tfidf_matrix.shape)

# ==============================
# SEARCH FUNCTION
# ==============================

def search_text(query, top_k=5):
    query = query.lower()
    query_vec = vectorizer.transform([query])

    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    top_indices = similarities.argsort()[-top_k:][::-1]

    results = []

    for idx in top_indices:
        results.append((
            df.iloc[idx]["id"],
            similarities[idx]
        ))

    return results


# ==============================
# TEST BLOCK
# ==============================

if __name__ == "__main__":
    query = "black shirt for men"

    results = search_text(query)

    print("Top text search results:")
    for img_id, score in results:
        print(f"Image ID: {img_id} | Score: {score:.4f}")
