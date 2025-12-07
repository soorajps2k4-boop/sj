from flask import Flask, render_template, request
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import os
app = Flask(__name__, template_folder="sj")


# -------- Load data --------
recipes_df = pd.read_csv("data/recipes.csv")

# Drop any unnamed index column
unnamed = [c for c in recipes_df.columns if str(c).lower().startswith("unnamed")]
if unnamed:
    recipes_df = recipes_df.drop(columns=unnamed)

# -------- Load model --------
with open("models/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("models/recipe_matrix.pkl", "rb") as f:
    recipe_matrix = pickle.load(f)


def fix_image_name(raw):
    """Ensure image has .jpg extension and no spaces."""
    raw = str(raw).strip()
    if not raw:
        return ""
    root, ext = os.path.splitext(raw)
    if not ext:
        raw = raw + ".jpg"
    return raw


# -------- Home page (list of results) --------
@app.route("/", methods=["GET", "POST"])
def index():
    user_ingredients = ""
    results = []

    if request.method == "POST":
        user_ingredients = request.form.get("ingredients", "")

        if user_ingredients.strip():
            user_vec = vectorizer.transform([user_ingredients])
            sims = cosine_similarity(user_vec, recipe_matrix).flatten()

            top_n = 5
            top_indices = sims.argsort()[::-1][:top_n]

            for idx in top_indices:
                row = recipes_df.iloc[idx]
                img_name = fix_image_name(row.get("image_name", ""))

                results.append({
                    "id": int(idx),                         # 👈 used in link
                    "name": row["recipe_name"],
                    "ingredients": row["ingredients"],
                    "instructions": row["instructions"],
                    "image": img_name,
                    "similarity": round(float(sims[idx]) * 100, 2)
                })

    return render_template("b.html",
                           user_ingredients=user_ingredients,
                           results=results)


# -------- Single recipe page --------
@app.route("/recipe/<int:recipe_id>")
def recipe_page(recipe_id):
    # recipe_id is the same idx we stored above
    row = recipes_df.iloc[recipe_id]
    img_name = fix_image_name(row.get("image_name", ""))

    recipe = {
        "id": recipe_id,
        "name": row["recipe_name"],
        "ingredients": row["ingredients"],
        "instructions": row["instructions"],
        "image": img_name,
    }

    return render_template("recipe_page.html", recipe=recipe)


if __name__ == "__main__":
    app.run(debug=True)
