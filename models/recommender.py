# models/recommender.py
import os
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


ROOT = os.path.dirname(os.path.dirname(__file__))
TFIDF_PATH = os.path.join(ROOT, 'models', 'scholarship_tfidf.pkl')
DF_PATH = os.path.join(ROOT, 'models', 'scholarship_data.pkl')




class ScholarshipRecommender:
def __init__(self):
# lazy load
with open(TFIDF_PATH, 'rb') as f:
self.tfidf = pickle.load(f)
with open(DF_PATH, 'rb') as f:
self.df = pickle.load(f)


def recommend(self, user_text, student_type='Indian', top_k=7):
# filter rows
if student_type.lower() == 'indian':
mask = self.df['eligible_countries'].str.contains('India|All|Global', case=False, na=False)
filtered = self.df[mask].reset_index(drop=True)
else:
filtered = self.df.reset_index(drop=True)


if filtered.empty:
return []


# vectorize
user_vec = self.tfidf.transform([user_text])
docs_vec = self.tfidf.transform(filtered['combined_text'].astype('U'))


# cosine similarity
sim = cosine_similarity(user_vec, docs_vec).flatten()
idx = np.argsort(sim)[-top_k:][::-1]


results = []
for i in idx:
row = filtered.iloc[i]
results.append({
'title': row.get('title', ''),
'degrees': row.get('degrees', ''),
'funds': row.get('funds', ''),
'location': row.get('location', ''),
'eligible_countries': row.get('eligible_countries', ''),
'score': float(sim[i])
})
return results




if __name__ == '__main__':
# quick test
r = ScholarshipRecommender()
print(r.recommend('masters in computer science fully funded', 'Indian', 5))