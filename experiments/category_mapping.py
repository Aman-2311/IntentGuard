# Previous embedding generation and save step. Uncomment only when regenerating embeddings.
# import pandas as pd
# from sentence_transformers import SentenceTransformer
# from dataset import DATA_DIR

# df = pd.read_csv(DATA_DIR / "train.csv")

# model = SentenceTransformer("all-MiniLM-L6-v2")

# embeddings = model.encode(
#     df["text"].tolist(),
#     batch_size=32,
#     show_progress_bar=True,
#     normalize_embeddings=True
# )

# print("Embedding shape:", embeddings.shape)

# import numpy as np

# np.save(DATA_DIR / "train_embeddings.npy", embeddings)

import pandas as pd
import numpy as np
from dataset import DATA_DIR

df = pd.read_csv(DATA_DIR / "train.csv")

embeddings = np.load(DATA_DIR / "train_embeddings.npy")

embedding_df = pd.DataFrame(embeddings)

embedding_df["category"] = df["category"]

category_embeddings = embedding_df.groupby("category").mean()

print("Original shape:", embeddings.shape)
print("Category shape:", category_embeddings.shape)



departments = {
    "card_issue": (
        "Debit or credit card not working, card activation, "
        "contactless payment problems and card malfunction."
    ),

    "account_access": (
        "Forgotten passwords, login problems, blocked accounts "
        "and difficulty accessing online banking."
    ),

    "billing": (
        "Incorrect charges, duplicate transactions, unexpected "
        "fees and billing errors."
    ),

    "fraud": (
        "Unauthorized transactions, stolen cards, suspicious "
        "payments and unauthorized account access."
    )
}


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

department_embeddings = model.encode(
    list(departments.values()),
    normalize_embeddings=True
)

print("Department shape:", department_embeddings.shape)

similarity = cosine_similarity(category_embeddings.to_numpy(), department_embeddings)

similarity_df = pd.DataFrame(
    similarity,
    index=category_embeddings.index,
    columns=departments.keys()
)

print(similarity_df.round(3).head(10))


#best match - similar cosine into 1 
results = pd.DataFrame()

results["best_match"] = similarity_df.idxmax(axis=1)

results["similarity"] = similarity_df.max(axis=1)

#margine- diffrence btween departmnrt value 

sorted_scores = np.sort(similarity, axis=1)

results["margin"] = (
    sorted_scores[:, -1] - sorted_scores[:, -2]
)


results = results.sort_values(
    by="similarity",
    ascending=False
)

print(results.round(3).to_string())


examples = df.groupby("category")["text"].apply(
    lambda x: " | ".join(x.sample(3, random_state=42))
)

results["examples"] = examples
results["final_label"] = ""

results.to_csv(DATA_DIR / "category_review.csv")

print("\nReview CSV saved successfully.")