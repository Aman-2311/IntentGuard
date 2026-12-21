from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

LABEL_MAP ={
    "card_not_working": "card_issue",
    "activate_my_card": "card_issue",
    "contactless_not_working": "card_issue",

    "passcode_forgotten": "account_access",

    "compromised_card": "fraud",
    "card_payment_not_recognised": "fraud",
    "lost_or_stolen_card": "fraud",

    "card_payment_fee_charged": "billing",
    "extra_charge_on_statement": "billing",
    "transaction_charged_twice": "billing"
}

def load_dataset(filename):
    df =pd.read_csv(DATA_DIR/filename) 

    df = df.dropna(subset=['text', 'category'])

    df =df[df["category"].isin(LABEL_MAP)].copy()
    #Check whether each category exists as a key in our dictionary.
    #.copy() creates an independent DataFrame so we can modify it safely without ambiguity about modifying the original table.

    #Create a new column called intent by replacing the original categories with our categories using the dictionary.
    df["intent"] = df["category"].map(LABEL_MAP)

    return df

if __name__ == "__main__":
    train =load_dataset("train.csv")

    print(train[["text", "intent"]].head())

    print("\nClass distribution:")

    print(train["intent"].value_counts())#Count how many training examples belong to each category.
