import joblib
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"

artifacts = joblib.load(MODEL_DIR / "oos_model.joblib")

model = artifacts["model"]
upper_threshold = artifacts["upper_threshold"]
lower_threshold = artifacts["lower_threshold"]


def predict_oos(message):
    probabilities = model.predict_proba([message])[0]
    supported_index = list(model.classes_).index("supported")
    supported_probability = float(probabilities[supported_index])

    if supported_probability >= upper_threshold:
        status = "supported"
    elif supported_probability <= lower_threshold:
        status = "unsupported"
    else:
        status = "needs_review"

    return {
        "status": status,
        "supported_probability": supported_probability,
    }


if __name__ == "__main__":

    messages = [
        "Someone stole my card",
        "I forgot my banking password",
        "My debit card is not working",
        "Why was I charged twice?",
        "I want to apply for a home loan",
        "Where is the nearest ATM?",
        "Tell me a joke",
        "What is the weather today?",
        "Card",
        "Help me",
        "Mera card kaam nahi kar raha",
        "Someone accessed my account without permission"
    ]

    for message in messages:

        result = predict_oos(message)

        print(f"\nMessage: {message}")
        print(f"Decision: {result['status']}")
        print(f"Supported probability: "
              f"{result['supported_probability']:.2%}")
