from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

messages = [
    "Someone stole my card",
    "My debit card was taken without my permission",
    "My card is not working"
]

embeddings = model.encode(messages)

print("Embedding shape:", embeddings.shape)
print("First 10 values:", embeddings[0][:10])


from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(embeddings)

print("\nSimilarity Matrix:")
print(similarity.round(3))