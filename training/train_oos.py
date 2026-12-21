import pandas as pd

from dataset import DATA_DIR
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train_df = pd.read_csv(DATA_DIR / "processed" / "oos_train.csv")
val_df = pd.read_csv(DATA_DIR / "processed" / "oos_val.csv")

X_train = train_df["text"]
y_train = train_df["oos_label"]

X_val = val_df["text"]
y_val = val_df["oos_label"]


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

print("Training completed!")

print("Classes:", model.classes_)

print("Total features:",
      len(model.named_steps["tfidf"].vocabulary_))


from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_val)


print("\nValidation Report:")
print(classification_report(y_val, y_pred, digits=4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred, labels=model.classes_))



from sklearn.base import clone

normal_model = clone(model)

normal_model.set_params(
    classifier__class_weight=None
)

normal_model.fit(X_train, y_train)

normal_pred = normal_model.predict(X_val)

print("\nNORMAL MODEL")

print(classification_report(
    y_val, normal_pred, digits=4
))

print(confusion_matrix(
    y_val, normal_pred,
    labels=normal_model.classes_
))


unseen_df = pd.read_csv(
    DATA_DIR / "processed" / "oos_unseen.csv"
)

X_unseen = unseen_df["text"]

unseen_pred = normal_model.predict(X_unseen)

correct = (unseen_pred == "unsupported").sum()

incorrect = (unseen_pred == "supported").sum()

print("\nUNSEEN CATEGORY EVALUATION")

print("Total messages:", len(unseen_df))
print("Correctly rejected:", correct)
print("Incorrectly accepted:", incorrect)

print(
    "Unseen rejection rate:",
    round(correct / len(unseen_df) * 100, 2),
    "%"
)

correct = (unseen_pred == "unsupported").sum()

incorrect = (unseen_pred == "supported").sum()

print("\nUNSEEN CATEGORY EVALUATION")

print("Total messages:", len(unseen_df))
print("Correctly rejected:", correct)
print("Incorrectly accepted:", incorrect)

print(
    "Unseen rejection rate:",
    round(correct / len(unseen_df) * 100, 2),
    "%"
)

unseen_df["prediction"] = unseen_pred

category_results = pd.crosstab(
    unseen_df["category"],
    unseen_df["prediction"]
)

print("\nCategory-wise results:")
print(category_results.to_string())


errors = unseen_df[
    unseen_df["prediction"] == "supported"
]

print("\nIncorrectly accepted messages:")

print(
    errors[["text", "category"]]
    .sample(10, random_state=42)
    .to_string(index=False)
)

probabilities = normal_model.predict_proba(X_val)

print("\nClasses:", normal_model.classes_)

print("\nFirst 5 probabilities:")
print(probabilities[:5].round(4))

supported_probs = probabilities[:, 0]


import numpy as np

thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

for threshold in thresholds:

    predictions = np.where(
        supported_probs >= threshold,
        "supported",
        "unsupported"
    )

    false_accept = (
        (predictions == "supported") &
        (y_val == "unsupported")
    ).sum()

    false_reject = (
        (predictions == "unsupported") &
        (y_val == "supported")
    ).sum()

    print(
        f"Threshold: {threshold:.2f} | "
        f"False Accept: {false_accept} | "
        f"False Reject: {false_reject}"
    )




    upper_threshold = 0.70
lower_threshold = 0.30

decisions = np.where(
    supported_probs >= upper_threshold,
    "supported",
    np.where(
        supported_probs <= lower_threshold,
        "unsupported",
        "needs_review"
    )
)

print("\nDUAL THRESHOLD RESULTS")

print(pd.crosstab(
    y_val,
    decisions,
    rownames=["Actual"],
    colnames=["Decision"]
))

test_df = pd.read_csv(DATA_DIR / "test.csv")

mapping = pd.read_csv(DATA_DIR / "category_mapping.csv")

test_df = test_df.merge(
    mapping[["category", "final_label"]],
    on="category",
    how="left",
    validate="many_to_one"
)

assert test_df["final_label"].notna().all()

test_df["oos_label"] = np.where(
    test_df["final_label"] == "unsupported",
    "unsupported",
    "supported"
)

test_probs = normal_model.predict_proba(
    test_df["text"]
)[:, 0]

test_decisions = np.where(
    test_probs >= upper_threshold,
    "supported",
    np.where(
        test_probs <= lower_threshold,
        "unsupported",
        "needs_review"
    )
)

print("\nFINAL OOS TEST RESULTS")

print(pd.crosstab(
    test_df["oos_label"],
    test_decisions,
    rownames=["Actual"],
    colnames=["Decision"]
))

print("\nTotal test messages:", len(test_df))



import joblib
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"

MODEL_DIR.mkdir(exist_ok=True)

oos_artifacts = {
    "model": normal_model,
    "upper_threshold": upper_threshold,
    "lower_threshold": lower_threshold
}

joblib.dump(
    oos_artifacts,
    MODEL_DIR / "oos_model.joblib"
)

print("\nOOS model saved successfully.")
