from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent/"models"/"intent_model.joblib"

model =joblib.load(MODEL_PATH)

def predict_intent(message):
    probabilities = model.predict_proba([message])[0]
    best_index = probabilities.argmax()

    intent = model.classes_[best_index]
    confidence = float(probabilities[best_index])

    return intent, confidence


if __name__ == "__main__":
    print(predict_intent("Someone stole my card"))