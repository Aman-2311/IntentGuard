import pandas as pd

from dataset import DATA_DIR
from intent_router import route_message


df = pd.read_csv(DATA_DIR / "test.csv")
mapping = pd.read_csv(DATA_DIR / "category_mapping.csv")

df = df.merge(
    mapping[["category", "final_label"]],
    on="category",
    how="left",
    validate="many_to_one",
)
assert df["final_label"].notna().all()

print("Total test messages:", len(df), flush=True)

results = df["text"].apply(route_message)
df["decision"] = results.apply(lambda result: result["decision"])
df["predicted_intent"] = results.apply(lambda result: result["intent"])
df["security_alert"] = results.apply(lambda result: result["security_alert"])

print("\nDecision Distribution:")
print(df["decision"].value_counts().to_string())

print("\nActual vs Decision:")
print(pd.crosstab(df["final_label"], df["decision"]).to_string())

auto = df[df["decision"] == "auto_route_candidate"]
correct = (auto["final_label"] == auto["predicted_intent"]).sum()
incorrect = len(auto) - correct

print("\nAutomatic Routing Results")
print("Total auto-routed:", len(auto))
print("Correct:", correct)
print("Incorrect:", incorrect)
if len(auto) > 0:
    print("Accuracy:", round(correct / len(auto) * 100, 2))

unsupported_auto = auto[auto["final_label"] == "unsupported"]
fraud = df[df["final_label"] == "fraud"]
fraud_without_alert = fraud[
    (fraud["decision"] != "fraud_review") & ~fraud["security_alert"]
]
review_decisions = {
    "needs_clarification", "multi_intent_review", "fraud_review", "needs_review"
}

print("\nRouting Checks")
print("Unsupported auto-routed:", len(unsupported_auto))
print("Fraud without specialist decision or security alert:", len(fraud_without_alert))
print("Sent to human review:", df["decision"].isin(review_decisions).sum())

unsupported = df[df["final_label"] == "unsupported"]
false_accept = (unsupported["decision"] == "auto_route_candidate").sum()
fraud_detected = (
    (fraud["decision"] == "fraud_review")
    | ((fraud["decision"] == "multi_intent_review") & fraud["security_alert"])
).sum()

automatic = df["decision"].isin(["auto_route_candidate", "unsupported"]).sum()
human_review = df["decision"].isin(
    ["needs_review", "fraud_review", "multi_intent_review"]
).sum()
clarification = (df["decision"] == "needs_clarification").sum()

print("\nSAFETY AND COVERAGE")
print("Auto-route precision:", f"{correct / len(auto):.2%}" if len(auto) else "N/A")
print("Unsupported false accepts:", false_accept)
print("Fraud escalation recall:", f"{fraud_detected / len(fraud):.2%}")
print("Automation coverage:", f"{automatic / len(df):.2%}")
print("Human review rate:", f"{human_review / len(df):.2%}")
print("Clarification requests:", clarification)

df.to_csv(DATA_DIR / "pipeline_results.csv", index=False)
print("\nEvaluation results saved.")
