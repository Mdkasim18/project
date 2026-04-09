from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import os
from search.text_search import search_text
from search.image_search import search_similar_images
from search.contextual_ai import generate_ai_outfit


app = Flask(__name__)

# Load metadata once
metadata = pd.read_csv("data/cleaned_styles.csv")
metadata["id"] = metadata["id"].astype(int)
metadata = metadata.set_index("id")

# ===============================
# Serve dataset images
# ===============================
@app.route('/data/images/<filename>')
def serve_image(filename):
    return send_from_directory('data/images', filename)


# ===============================
# Home Page
# ===============================
@app.route("/")
def home():
    return render_template("index.html")


# ===============================
# Featured Products (On Load)
# ===============================
@app.route("/featured")
def featured():
    sample = metadata.sample(20)

    response = []
    for img_id, product in sample.iterrows():
        response.append({
            "id": int(img_id),
            "name": product["productDisplayName"],
            "category": product["articleType"],
            "color": product["baseColour"],
            "gender": product["gender"],
            "price": round((int(img_id) % 2000) + 499)
        })

    return jsonify(response)


# ===============================
# Text Search API
# ===============================
@app.route("/text-search", methods=["POST"])
def text_search_api():
    data = request.get_json()
    query = data.get("query")
    limit = int(data.get("limit", 20))

    results = search_text(query, top_k=limit)

    response = []
    for img_id, score in results:
        img_id = int(img_id)
        if img_id not in metadata.index:
            continue

        product = metadata.loc[img_id]

        response.append({
            "id": img_id,
            "score": float(score),
            "name": product["productDisplayName"],
            "category": product["articleType"],
            "color": product["baseColour"],
            "gender": product["gender"],
            "price": round((img_id % 2000) + 499)
        })

    return jsonify(response)


# ===============================
# Image Search API
# ===============================
@app.route("/image-search", methods=["POST"])
def image_search_api():
    file = request.files.get("image")

    if not file:
        return jsonify({"error": "No image uploaded"}), 400

    temp_path = "temp_query.jpg"
    file.save(temp_path)

    results = search_similar_images(temp_path, top_k=20)

    response = []
    for img_id, score in results:
        img_id = int(img_id)
        if img_id not in metadata.index:
            continue

        product = metadata.loc[img_id]

        response.append({
            "id": img_id,
            "score": float(score),
            "name": product["productDisplayName"],
            "category": product["articleType"],
            "color": product["baseColour"],
            "gender": product["gender"],
            "price": round((img_id % 2000) + 499)
        })

    return jsonify(response)




@app.route("/contextual-ai", methods=["POST"])
def contextual_ai_api():
    data = request.get_json()

    age = int(data["age"])
    gender = data["gender"]
    size = data["size"]
    occasion = data["occasion"]

    results = generate_ai_outfit(age, gender, size, occasion)

    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True)
