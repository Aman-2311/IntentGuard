from intent_router import route_message


test_cases = [
    ("Someone stole my card", "fraud_review", "fraud"),
    ("I forgot my banking password", "auto_route_candidate", "account_access"),
    ("My debit card is not working", "auto_route_candidate", "card_issue"),
    ("Why was I charged twice?", "auto_route_candidate", "billing"),
    ("I want a home loan", "unsupported", None),
    ("Tell me a joke", "unsupported", None),
    ("Card", "needs_clarification", None),
    ("Help me", "needs_clarification", None),
    ("Someone accessed my account without permission", "fraud_review", "fraud"),
    ("My card was stolen and I want a home loan", "multi_intent_review", None),
    ("I forgot my password and need a home loan", "multi_intent_review", None),
    ("", "needs_clarification", None),
]

passed = 0

for message, expected_decision, expected_intent in test_cases:
    result = route_message(message)
    decision_correct = result["decision"] == expected_decision
    intent_correct = expected_intent is None or result["intent"] == expected_intent

    if decision_correct and intent_correct:
        passed += 1
        print(f"PASS | {message!r}")
    else:
        print(f"FAIL | {message!r}")
        print("Expected:", expected_decision, expected_intent)
        print("Actual:", result["decision"], result["intent"])

print(f"\nPassed: {passed}/{len(test_cases)}")

if passed != len(test_cases):
    raise SystemExit(1)
