import pandas as pd

from dataset import DATA_DIR
from intent_classifier import predict_intent


df = pd.read_csv(DATA_DIR / "processed" / "intent_val.csv")

results = df["text"].apply(predict_intent)
df["prediction"] = results.apply(lambda result: result["intent"])
df["confidence"] = results.apply(lambda result: result["confidence"])

thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]

print(f"Validation messages: {len(df)}")

for threshold in thresholds:
    accepted = df[df["confidence"] >= threshold]
    review = len(df) - len(accepted)
    mistakes = (accepted["prediction"] != accepted["final_label"]).sum()
    accuracy = (
        (len(accepted) - mistakes) / len(accepted) * 100
        if len(accepted) else 0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Accepted: {len(accepted)} | "
        f"Review: {review} | "
        f"Mistakes: {mistakes} | "
        f"Accuracy: {accuracy:.2f}%"
    )
