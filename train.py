
from pathlib import Path
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from dataset import load_dataset
from Classifier import classify_intent


# 1. Load data
train = load_dataset("train.csv")
test = load_dataset("test.csv")

X_train = train["text"]
y_train = train["intent"]

X_test = test["text"]
y_test = test["intent"]


# 2. Build ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])


# 3. Train model
model.fit(X_train, y_train)


# 4. Evaluate ML predictions
predictions = model.predict(X_test)

print("Training samples:", len(train))
print("Testing samples:", len(test))

print("\nML accuracy:",
      accuracy_score(y_test, predictions))

print("\nML classification report:")
print(classification_report(
    y_test, predictions, zero_division=0
))


# 5. Evaluate original rule-based baseline
rule_predictions = [
    classify_intent(text) for text in X_test
]

print("\nRule-based accuracy:",
      accuracy_score(y_test, rule_predictions))


# 6. Save trained pipeline
model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(model, model_dir / "intent_model.joblib")

print("\nModel saved successfully!")
