from sklearn.feature_extraction.text import(
    CountVectorizer,
    TfidfVectorizer
)

documents = [
    "my card is blocked",
    "my card is lost",
    "my loan is approved",
    "my password is forgotten"
]

#bag of words
bow=CountVectorizer()
result=bow.fit_transform(documents)

print("Vocabulary: ")
print(bow.get_feature_names_out())

#tf-idf

tfidf=TfidfVectorizer()
X_tfidf=tfidf.fit_transform(documents)

print("\nTf-idf: ")
print(X_tfidf.toarray().round(3))


#demo

new_message = ["my gaming card is lost "]

new_vector = tfidf.transform(new_message)

print("\n New message: ")
print(new_vector.toarray().round(3))