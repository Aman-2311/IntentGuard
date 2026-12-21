from sklearn.metrics import accuracy_score

from sklearn.metrics import confusion_matrix
import pandas as pd

from sklearn.metrics import classification_report

from dataset import load_dataset
from Classifier import classify_intent
from ml_classifier import model

test = load_dataset("test.csv")

y_true = test["intent"]

y_rule = test["text"].apply(classify_intent)

y_ml = model.predict(test["text"])

print("Total samples:", len(y_true))
print("Rule predictions:", y_rule.head())
print("ML predictions:", y_ml[:5])

rule_accuracy = accuracy_score(y_true, y_rule)
ml_accuracy = accuracy_score(y_true, y_ml)

print(f"Rule Accuracy: {rule_accuracy:.2%}")
print(f"ML Accuracy: {ml_accuracy:.2%}")


labels = model.classes_

cm = confusion_matrix(y_true, y_ml, labels=labels)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

print("\nML Confusion Matrix:")
print(cm_df)


print("\nRule-Based Report:")
print(classification_report(y_true, y_rule, zero_division=0))

print("\nML Report:")
print(classification_report(y_true, y_ml, zero_division=0))


results = test.copy()

results["rule_prediction"] = y_rule
results["ml_prediction"] = y_ml

errors = results[
    results["intent"] != results["ml_prediction"]
]

print("\nIncorrect ML Predictions:")

print(errors[
    ["text", "intent", "ml_prediction"]
].head(10).to_string(index=False))