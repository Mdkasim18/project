import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = "data"

# Load once
metadata = pd.read_csv(os.path.join(DATA_PATH, "cleaned_styles.csv"))
metadata["id"] = metadata["id"].astype(int)

# Set index for fast lookup
metadata = metadata.set_index("id")

embeddings = np.load(os.path.join(DATA_PATH, "embeddings.npy"))
image_ids = np.load(os.path.join(DATA_PATH, "image_ids.npy"))

id_index = {img_id: idx for idx, img_id in enumerate(image_ids)}


# =========================
# CATEGORY GROUPS
# =========================

MEN_UPPER = ["Tshirts", "Shirts", "Kurtas"]
MEN_LOWER = ["Jeans", "Trousers", "Shorts"]
MEN_FOOT = ["Casual Shoes", "Formal Shoes", "Sandals"]

WOMEN_UPPER = ["Tops", "Kurtas", "Dresses", "Sarees"]
WOMEN_LOWER = ["Jeans", "Leggings", "Skirts"]
WOMEN_FOOT = ["Heels", "Sandals", "Casual Shoes"]


# =========================
# AGE GROUP
# =========================

def get_age_group(age):
    if age <= 19:
        return "teen"
    elif age <= 40:
        return "adult"
    else:
        return "elder"


# =========================
# OCCASION FILTER
# =========================

def filter_by_occasion(df, occasion):

    occasion = occasion.lower()

    if "marriage" in occasion or "wedding" in occasion:
        return df[df["articleType"].isin(
            ["Kurtas", "Sarees", "Heels", "Formal Shoes"]
        )]

    if "office" in occasion:
        return df[df["articleType"].isin(
            ["Shirts", "Trousers", "Formal Shoes", "Kurtas"]
        )]

    if "college" in occasion or "casual" in occasion:
        return df[df["articleType"].isin(
            ["Tshirts", "Jeans", "Tops", "Casual Shoes"]
        )]

    return df


# =========================
# FAST RANKING
# =========================

def fast_rank(df_subset, age_group):

    valid_ids = [i for i in df_subset.index if i in id_index]

    if not valid_ids:
        return None

    indices = [id_index[i] for i in valid_ids]
    subset_embeddings = embeddings[indices]

    # Instead of mean anchor, just pick the visually strongest item
    similarities = cosine_similarity(
        subset_embeddings,
        subset_embeddings.mean(axis=0).reshape(1, -1)
    ).flatten()

    # Age soft bias
    for i, img_id in enumerate(valid_ids):
        article = metadata.loc[img_id]["articleType"]

        if age_group == "teen" and article in ["Tshirts", "Tops", "Shorts"]:
            similarities[i] += 0.03

        elif age_group == "adult" and article in ["Shirts", "Trousers"]:
            similarities[i] += 0.03

        elif age_group == "elder" and article in ["Kurtas", "Sarees"]:
            similarities[i] += 0.03

    best_idx = similarities.argmax()
    return metadata.loc[valid_ids[best_idx]]


# =========================
# MAIN FUNCTION
# =========================

def generate_ai_outfit(age, gender, size, occasion):

    gender = gender.lower()
    age_group = get_age_group(age)

    # Gender filter
    if gender == "men":
        df = metadata[metadata["gender"].isin(["Men", "Boys"])]
        upper_cat = MEN_UPPER
        lower_cat = MEN_LOWER
        foot_cat = MEN_FOOT
    else:
        df = metadata[metadata["gender"].isin(["Women", "Girls"])]
        upper_cat = WOMEN_UPPER
        lower_cat = WOMEN_LOWER
        foot_cat = WOMEN_FOOT

    # Occasion filter
    df = filter_by_occasion(df, occasion)

    if df.empty:
        return []

    # Select outfit components
    upper = fast_rank(df[df["articleType"].isin(upper_cat)], age_group)
    lower = fast_rank(df[df["articleType"].isin(lower_cat)], age_group)
    foot = fast_rank(df[df["articleType"].isin(foot_cat)], age_group)

    outfit = []

    for item in [upper, lower, foot]:
        if item is not None:
            img_id = item.name  # because index is id
            outfit.append({
                "id": int(img_id),
                "name": item["productDisplayName"],
                "category": item["articleType"],
                "color": item["baseColour"],
                "price": round((int(img_id) % 2000) + 499)
            })

    return outfit