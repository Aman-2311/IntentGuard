import torch
import torch.nn as nn
import joblib
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"

checkpoint = torch.load(
    MODEL_DIR / "intent_dl_v2.pt",
    map_location="cpu",
    weights_only=True
)

vectorizer = joblib.load(
    MODEL_DIR / "intent_vectorizer_v2.joblib"
)

encoder = joblib.load(
    MODEL_DIR / "intent_encoder_v2.joblib"
)


model = nn.Sequential(
    nn.Linear(checkpoint["input_size"], 128),
    nn.ReLU(),
    nn.Dropout(0.2),

    nn.Linear(128, 64),
    nn.ReLU(),

    nn.Linear(64, checkpoint["output_size"])
)

model.load_state_dict(checkpoint["model_state"])

model.eval()

def predict_intent(message):

    features = vectorizer.transform([message])

    tensor = torch.tensor(
        features.toarray(),
        dtype=torch.float32
    )

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    intent = encoder.inverse_transform(
        [predicted.item()]
    )[0]

    all_scores = dict(zip(
        encoder.classes_,
        probabilities[0].tolist()
    ))

    return {
        "intent": intent,
        "confidence": confidence.item(),
        "all_scores": all_scores
    }


if __name__ == "__main__":

    messages = [
        "My debit card is not working",
        "My card is not working",
        "My debit card stopped working",
        "My credit card is not working",
        "My card is broken",
        "Someone stole my debit card"
    ]

    for message in messages:

        result = predict_intent(message)

        print(f"\nMessage: {message}")
        for label, score in result["all_scores"].items():
            print(f"{label}: {score:.2%}")
