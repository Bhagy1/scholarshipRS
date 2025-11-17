# Scholarship Recommender


Simple Flask app that recommends scholarships (India / International) using TF-IDF similarity on your dataset.


## How to run


1. Place `Universities_Schoolarships_All_Around_the_World.csv` inside `data/`.
2. Install requirements: `pip install -r requirements.txt`
3. Generate model files by running training: `python models/train.py`
4. Run the app: `python app.py`
5. Open http://127.0.0.1:5000 in your browser.