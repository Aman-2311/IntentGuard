
import joblib
import torch

from dl_model import IntentClassifier


# Load the exact preprocessing tools used during training
vectorizer = joblib.load("models/intent_dl_vectorizer.joblib")
encoder = joblib.load("models/intent_dl_encoder.joblib")

# Rebuild the same network architecture
model = IntentClassifier(
    input_size=len(vectorizer.get_feature_names_out()),
    num_classes=len(encoder.classes_)
)

# Load the learned weights
model.load_state_dict(
    torch.load(
        "models/intent_dl_model.pt",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


def predict_dl_intent(message):
    # Convert text into the same TF-IDF feature positions
    features = vectorizer.transform([message]).toarray()

    # Convert NumPy array into a PyTorch tensor
    features = torch.tensor(features, dtype=torch.float32)

    # Predict without training
    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)[0]

    # Find the category with the highest probability
    predicted_index = torch.argmax(probabilities).item()

    intent = encoder.inverse_transform([predicted_index])[0]
    confidence = probabilities[predicted_index].item()

    return intent, confidence


if __name__ == "__main__":
    message = "Someone accessed my account without permission"

    intent, confidence = predict_dl_intent(message)

    print("Message:", message)
    print("Predicted intent:", intent)
    print(f"Confidence: {confidence:.2%}")


