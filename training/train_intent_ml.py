import pandas as pd

from dataset import DATA_DIR
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

train_df = pd.read_csv(DATA_DIR / "processed" / "intent_train.csv")
val_df = pd.read_csv(DATA_DIR / "processed" / "intent_val.csv")

X_train = train_df["text"]
y_train = train_df["final_label"]

X_val = val_df["text"]
y_val = val_df["final_label"]


import pandas as pd

from dataset import DATA_DIR
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

train_df = pd.read_csv(DATA_DIR / "processed" / "intent_train.csv")
val_df = pd.read_csv(DATA_DIR / "processed" / "intent_val.csv")

X_train = train_df["text"]
y_train = train_df["final_label"]

X_val = val_df["text"]
y_val = val_df["final_label"]

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True
    )),

    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)


y_pred = model.predict(X_val)

print("\nINTENT ML VALIDATION")

print("Total features:",
      len(model.named_steps["tfidf"].vocabulary_))

print("\nClasses:", model.classes_)

print(classification_report(
    y_val, y_pred, digits=4
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_val, y_pred,
    labels=model.classes_
))