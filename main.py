from Classifier import classify_intent

print("welcome to IntentGuard!")
message = input("Enter your request:")

intent =classify_intent(message)
print("Detect intent : ",intent)