from Classifier import classify_intent
from ml_classifier import predict_intent

print("welcome to IntentGuard!")

message = input("Enter your request:")

rule_intent =classify_intent(message)
ml_intent,confidence = predict_intent(message)

print("RUle prediction : ",rule_intent)
print("ML prediction : ", ml_intent)
print(f"confidence :{confidence:.2%}")