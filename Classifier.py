RULES ={
    "fraud":["fraud","unauthorized","stolen"],
    "card_issue":["card","debit","credit-card"],
    "account_acess":["password","login","sign in"],
    "billing":["charge","fee","charged"],
    "loan":["loan", "mortgage", "borrow"]
}

def classify_intent (message):
    message =message.lower().strip()

    for intent,keyword in RULES.items():
        for keyword in keyword:
            if keyword in message:
                return intent

    return "unknown"