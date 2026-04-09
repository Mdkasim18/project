import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
from models.resnet_model import load_resnet_model

DATA_PATH = "data"
CSV_PATH = os.path.join(DATA_PATH, "cleaned_styles.csv")
IMAGES_PATH = os.path.join(DATA_PATH, "images")

EMBEDDINGS_PATH = os.path.join(DATA_PATH, "embeddings.npy")
IMAGE_IDS_PATH = os.path.join(DATA_PATH, "image_ids.npy")

IMG_SIZE = (224, 224)

def extract_embeddings():
    df = pd.read_csv(CSV_PATH)
    model = load_resnet_model()

    embeddings = []
    image_ids = []

    for img_id in tqdm(df["id"]):
        img_path = os.path.join(IMAGES_PATH, f"{img_id}.jpg")

        img = image.load_img(img_path, target_size=IMG_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        features = model.predict(img_array, verbose=0)

        embeddings.append(features.flatten())
        image_ids.append(img_id)

    embeddings = np.array(embeddings)
    image_ids = np.array(image_ids)

    np.save(EMBEDDINGS_PATH, embeddings)
    np.save(IMAGE_IDS_PATH, image_ids)

    print("Embeddings saved.")
    print("Shape:", embeddings.shape)

if __name__ == "__main__":
    extract_embeddings()
