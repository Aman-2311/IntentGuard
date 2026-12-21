import pandas as pd

from dataset import DATA_DIR
from intent_router import route_message


df = pd.read_csv(DATA_DIR / "processed" / "oos_val.csv")

results = df["text"].apply(route_message)
df["decision"] = results.apply(lambda result: result["decision"])
df["intent"] = results.apply(lambda result: result["intent"])
df["confidence"] = results.apply(lambda result: result["intent_confidence"])
df["scope_probability"] = results.apply(
    lambda result: result["supported_probability"]
)

conflicts = df[
    (df["decision"] == "unsupported")
    & (df["intent"] == "fraud")
].copy()

print("\nVALIDATION FRAUD CONFLICTS")
print(conflicts["final_label"].value_counts())

print("\nTHRESHOLD COMPARISON")

for intent_threshold in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
    for scope_threshold in [0.00, 0.10, 0.15, 0.20, 0.25]:
        selected = conflicts[
            (conflicts["confidence"] >= intent_threshold)
            & (conflicts["scope_probability"] >= scope_threshold)
        ]

        recovered = (selected["final_label"] == "fraud").sum()
        extra_reviews = len(selected) - recovered

        print(
            f"Intent: {intent_threshold:.2f} | "
            f"Scope: {scope_threshold:.2f} | "
            f"Recovered: {recovered} | "
            f"Extra reviews: {extra_reviews}"
        )

print("\nACTUAL VALIDATION FRAUD CONFLICTS")
print(
    conflicts.loc[
        conflicts["final_label"] == "fraud",
        ["text", "confidence", "scope_probability"],
    ].round(4).to_string(index=False)
)
