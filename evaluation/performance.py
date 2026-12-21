import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from dataset import DATA_DIR
from intent_router import route_message


def measure():
    data = pd.read_csv(DATA_DIR / "test.csv").merge(
        pd.read_csv(DATA_DIR / "category_mapping.csv")[["category", "final_label"]],
        on="category", how="left", validate="many_to_one"
    )
    truth = data.final_label
    if truth.isna().any():
        raise ValueError("Missing test labels")
    routes = pd.DataFrame(data.text.map(route_message).tolist())
    supported = truth != "unsupported"
    fraud = truth == "fraud"
    decision = routes.decision
    auto = decision == "auto_route_candidate"
    reviews = decision.isin(["needs_review", "multi_intent_review", "fraud_review"])
    escalated = (decision == "fraud_review") | (
        (decision == "multi_intent_review") & routes.security_alert
    )
    metrics = {
        "Automation coverage": (auto | (decision == "unsupported")).mean(),
        "Auto-route precision": (routes.intent[auto] == truth[auto]).mean(),
        "Fraud escalation recall": escalated[fraud].mean(),
        "Human review rate": reviews.mean(),
    }
    pairs = {
        "Logistic Regression · scope": (
            supported.map({True: "supported", False: "unsupported"}), routes.scope,
            ["supported", "unsupported", "needs_review"]
        ),
        "PyTorch · department": (
            truth[supported], routes.intent[supported],
            ["account_access", "billing", "card_issue", "fraud"]
        ),
    }
    rows, matrices = [], {}
    for name, (actual, predicted, labels) in pairs.items():
        report = classification_report(actual, predicted, output_dict=True, zero_division=0)
        scores = report["weighted avg"]
        rows.append({"Model": name, "Samples": len(actual), "Accuracy": (actual == predicted).mean(),
                     "Precision": scores["precision"], "Recall": scores["recall"], "F1": scores["f1-score"]})
        matrix = pd.DataFrame(confusion_matrix(actual, predicted, labels=labels),
                              index=labels, columns=labels)
        matrices[name] = matrix.loc[matrix.sum(axis=1) > 0]
    return metrics, decision.value_counts(), pd.DataFrame(rows), matrices
