import pandas as pd

from dataset import DATA_DIR
from intent_classifier import predict_intent
from oos_classifier import predict_oos


df = pd.read_csv(DATA_DIR / "pipeline_results.csv")

missed_fraud = df[
    (df["final_label"] == "fraud")
    & (df["decision"] != "fraud_review")
    & (~df["security_alert"].astype(str).str.lower().eq("true"))
]

print("\nMISSED FRAUD CASES")
print(
    missed_fraud[
        ["text", "category", "predicted_intent", "decision"]
    ].to_string(index=False)
)

wrong_routes = df[
    (df["decision"] == "auto_route_candidate")
    & (df["final_label"] != df["predicted_intent"])
]

print("\nINCORRECT AUTOMATIC ROUTES")
print(
    wrong_routes[
        ["text", "final_label", "predicted_intent"]
    ].to_string(index=False)
)

conflicts = df[
    (df["decision"] == "unsupported")
    & (df["predicted_intent"] == "fraud")
].copy()
print("\nTOTAL FRAUD CONFLICTS:", len(conflicts))

conflicts["intent_confidence"] = conflicts["text"].apply(
    lambda message: predict_intent(message)["confidence"]
)
conflicts["scope_probability"] = conflicts["text"].apply(
    lambda message: predict_oos(message)["supported_probability"]
)

print("\nActual label distribution:")
print(conflicts["final_label"].value_counts().to_string())

actual_fraud = conflicts[conflicts["final_label"] == "fraud"]
print("\nACTUAL FRAUD CONFLICTS")
print(
    actual_fraud[
        ["text", "intent_confidence", "scope_probability"]
    ].round(4).to_string(index=False)
)
