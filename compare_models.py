
from ml_classifier import predict_intent
from dl_classifier import predict_dl_intent

messages = [
    "Someone stole my card",
    "I forgot my online banking password",
    "Why was I charged twice?",
    "My debit card is not working",
    "Someone accessed my account without permission",
    "I want to apply for a home loan",
    "My payment was declined",
    "There is a transaction I did not authorize",
]

print("\nMODEL COMPARISON\n")

for message in messages:
    ml_intent, ml_confidence = predict_intent(message)
    dl_intent, dl_confidence = predict_dl_intent(message)

    print(f"Message: {message}")
    print(f"Logistic Regression: {ml_intent} ({ml_confidence:.2%})")
    print(f"Neural Network:      {dl_intent} ({dl_confidence:.2%})")
    print("-" * 55)
