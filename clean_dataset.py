import pandas as pd
import os

# Path to original styles.csv
DATA_PATH = "data"
STYLES_FILE = os.path.join(DATA_PATH, "styles.csv")
IMAGES_PATH = os.path.join(DATA_PATH, "images")

# Categories needed for real outfit system
selected_categories = [
    "Tshirts", "Shirts", "Jeans", "Trousers", "Shorts",
    "Tops", "Dresses", "Kurtas", "Sarees",
    "Leggings", "Palazzos", "Skirts",
    "Casual Shoes", "Formal Shoes", "Sandals", "Heels"
]

print("Loading original styles.csv...")
df = pd.read_csv(STYLES_FILE, on_bad_lines="skip")

print("Original rows:", len(df))

# Remove null articleTypes
df = df.dropna(subset=["articleType"])

# Keep only selected categories
df = df[df["articleType"].isin(selected_categories)]

print("After filtering categories:", len(df))

# Remove rows without images
valid_rows = []

for _, row in df.iterrows():
    img_path = os.path.join(IMAGES_PATH, f"{row['id']}.jpg")
    if os.path.exists(img_path):
        valid_rows.append(row)

df_clean = pd.DataFrame(valid_rows)

print("After checking images:", len(df_clean))

# Save new cleaned file
df_clean.to_csv(os.path.join(DATA_PATH, "cleaned_styles_v2.csv"), index=False)

print("Saved cleaned_styles_v2.csv successfully.")