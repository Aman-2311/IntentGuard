import pandas as pd
from dataset import DATA_DIR, LABEL_MAP

df = pd.read_csv(DATA_DIR / "train.csv")

print("Total samples:", len(df))
print("Total categories:", df["category"].nunique())

all_categories = set(df["category"].dropna().unique())
supported = set(LABEL_MAP)
remaining = all_categories - supported

print("\nSupported categories:", len(supported))
print("Remaining categories:", len(remaining))


remaining_df = df[df["category"].isin(remaining)]

print("\nRemaining category distribution:")
print(remaining_df["category"].value_counts().to_string())

print("\nRemaining samples:", len(remaining_df))



category_text = df.groupby("category")["text"].apply(" ".join)

print("\nTotal category documents:", len(category_text))

print("\nExample category:")
print(category_text.index[0])

print("\nExample text:")
print(category_text.iloc[0][:500])


from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    stop_words="english"
)

category_vectors = vectorizer.fit_transform(category_text)

print("TF-IDF shape:", category_vectors.shape)

#similartiy
from sklearn.metrics.pairwise import cosine_similarity

similarity_matrix = cosine_similarity(category_vectors)

print("Similarity matrix shape:", similarity_matrix.shape)