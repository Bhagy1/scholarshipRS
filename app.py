from flask import Flask, render_template, request
import pickle
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------------------
# LOAD MODEL + DATA
# ---------------------------
def load_model():
    global tfidf, df

    with open("models/scholarship_tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)

    with open("models/scholarship_data.pkl", "rb") as f:
        df = pickle.load(f)

load_model()


# ---------------------------
# RECOMMENDATION FUNCTION
# ---------------------------
def recommend_scholarships(user_text, student_type, top_k):

    # Filter dataset correctly
    if student_type == "Indian":
        filtered_df = df[
            df["eligible_countries"].str.contains("India|All|Global", case=False, na=False)
        ]
    else:  # International students
        filtered_df = df[
            ~df["eligible_countries"].str.contains("India Only", case=False, na=False)
        ]

    # TF-IDF transform
    user_vec = tfidf.transform([user_text])
    docs_vec = tfidf.transform(filtered_df["combined_text"])

    # Cosine similarity
    similarity = cosine_similarity(user_vec, docs_vec).flatten()

    top_idx = similarity.argsort()[::-1][:top_k]

    results = []
    for idx in top_idx:
        row = filtered_df.iloc[idx].to_dict()
        row["score"] = round(similarity[idx], 3)
        results.append(row)

    return results




# ---------------------------
# ROUTES
# ---------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/india")
def india_page():
    return render_template("india.html")


@app.route("/international")
def international_page():
    return render_template("international.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    details = request.form["details"]
    student_type = request.form["student_type"]
    top_k = int(request.form.get("top_k", 5))

    results = recommend_scholarships(details, student_type, top_k)
    
    return render_template(
        "results.html",
        results=results
    )






# ---------------------------
# RUN FLASK
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
