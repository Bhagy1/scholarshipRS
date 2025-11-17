import os
# normalize columns
df.columns = df.columns.str.lower().str.replace(' ', '_')
if 'unnamed:_0' in df.columns:
df = df.rename(columns={'unnamed:_0': 'id'})


# fill missing values
text_cols = ['title', 'degrees', 'funds', 'location', 'eligible_countries']
for col in text_cols:
if col not in df.columns:
df[col] = ''
df[col] = df[col].fillna('')


# ensure eligible_countries exists
if 'eligible_countries' not in df.columns or df['eligible_countries'].isnull().all():
df['eligible_countries'] = 'All'


# create combined text
df['combined_text'] = (
df['title'].astype(str) + ' ' +
df['degrees'].astype(str) + ' ' +
df['funds'].astype(str) + ' ' +
df['location'].astype(str)
)


return df




def train_and_save():
print('Loading and cleaning data...')
df = load_and_clean()


print('Training TF-IDF vectorizer...')
tfidf = TfidfVectorizer(stop_words='english', max_features=50000)
tfidf.fit(df['combined_text'].values.astype('U'))


# Save
os.makedirs(os.path.dirname(OUT_TFIDF), exist_ok=True)
with open(OUT_TFIDF, 'wb') as f:
pickle.dump(tfidf, f)


with open(OUT_DF, 'wb') as f:
pickle.dump(df, f)


print('Saved:', OUT_TFIDF, OUT_DF)




if __name__ == '__main__':
train_and_save()