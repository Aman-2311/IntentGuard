from oos_classifier import predict_oos
from intent_classifier import predict_intent

INTENT_THRESHOLD = 0.90

def detect_multiple_intents(message):

    text = message.lower()

    intent_groups = {
        "card_security": [
            "stolen", "stole my card", "lost card", "card is lost", "block my card"
        ],

        "account_access": [
            "password", "login", "passcode"
        ],

        "billing": [
            "charged twice", "extra charge", "duplicate charge"
        ],

        "loan": [
            "home loan", "personal loan", "apply for a loan"
        ]
    }

    detected = []

    for group, keywords in intent_groups.items():

        if any(word in text for word in keywords):
            detected.append(group)

    return detected

def check_rules(message):
    text = " ".join(message.lower().split())
    vague_messages = {"card", "help", "help me", "account", "something is wrong"}
    if not text or text in vague_messages:
        return "needs_clarification"

    security_phrases = [
        "without permission", "stolen card", "stole my card",
        "unauthorized transaction", "unauthorized access"
    ]
    if any(phrase in text for phrase in security_phrases):
        return "fraud_review"
    return None


def route_message(message):

    rule = check_rules(message)
    detected = detect_multiple_intents(message)

    scope = predict_oos(message)
    intent = predict_intent(message)

    scope_status = scope["status"]
    scope_prob = scope["supported_probability"]

    predicted_intent = intent["intent"]
    confidence = intent["confidence"]

    security_alert = (
        rule == "fraud_review" or
        "card_security" in detected
    )

    # Experimental thresholds: validation contained only one positive fraud conflict.
    fraud_conflict = (
        scope_status == "unsupported"
        and predicted_intent == "fraud"
        and confidence >= 0.95
        and scope_prob >= 0.15
    )

    if rule == "needs_clarification":
        decision = "needs_clarification"
        reason = "Customer request is unclear"

    elif len(detected) >= 2:
        decision = "multi_intent_review"
        reason = "Multiple request types detected"

    elif security_alert:
        decision = "fraud_review"
        reason = "Explicit security concern detected"

    elif fraud_conflict:
        decision = "fraud_review"
        security_alert = True
        reason = "Potential fraud despite unsupported prediction"

    elif scope_status == "unsupported":
        decision = "unsupported"
        reason = "Request outside supported services"

    elif predicted_intent == "fraud":
        decision = "fraud_review"
        security_alert = True
        reason = "Potential fraud detected"

    elif scope_status == "needs_review":
        decision = "needs_review"
        reason = "Uncertain request scope"

    elif confidence < INTENT_THRESHOLD:
        decision = "needs_review"
        reason = "Low intent confidence"

    else:
        decision = "auto_route_candidate"
        reason = "Supported request with sufficient confidence"

    return {
        "message": message,
        "scope": scope_status,
        "supported_probability": scope_prob,
        "intent": predicted_intent,
        "intent_confidence": confidence,
        "decision": decision,
        "detected_groups": detected,
        "security_alert": security_alert,
        "reason": reason
    }
if __name__ == "__main__":

    messages = [
        "Someone stole my card",
        "I forgot my banking password",
        "Why was I charged twice?",
        "I want a home loan",
        "Tell me a joke",
        "Someone accessed my account without permission",
        "Card",
        "Help me",
        "My card was stolen and I want a home loan",
        "I forgot my password and need a home loan",
        "I was charged twice and forgot my password",
        "My card is lost and I need to block it",
        "My debit card is not working",
    ]

    for message in messages:

        result = route_message(message)

        print(f"\nMessage: {message}")

        print(
            f"Scope: {result['scope']} "
            f"({result['supported_probability']:.2%})"
        )

        print(
            f"Intent: {result['intent']} "
            f"({result['intent_confidence']:.2%})"
        )
        print(f"Final Decision: {result['decision']}")
        print(f"Detected groups: {result['detected_groups']}")
        print(f"Security alert: {result['security_alert']}")
