import pandas as pd
from dataset import DATA_DIR

df = pd.read_csv(DATA_DIR / "train.csv")

mapping = pd.read_csv(DATA_DIR / "category_mapping.csv")

print("Original dataset:", df.shape)
print("Mapping dataset:", mapping.shape)

final_df = df.merge(
    mapping[["category", "final_label"]],
    on="category",
    how="left",
    validate="many_to_one"
)


print("\nFinal dataset:", final_df.shape)

print("\nMissing labels:")
print(final_df["final_label"].isna().sum())

print("\nClass distribution:")
print(final_df["final_label"].value_counts())


oos_df = final_df[["text", "category", "final_label"]].copy()

oos_df["oos_label"] = oos_df["final_label"].apply(
    lambda x: "unsupported" if x == "unsupported" else "supported"
)

intent_df = final_df[
    final_df["final_label"] != "unsupported"
].copy()

print("\nOOS Dataset:")
print(oos_df["oos_label"].value_counts())

print("\nIntent Dataset:")
print(intent_df["final_label"].value_counts())


from sklearn.model_selection import train_test_split

unsupported_categories = oos_df[
    oos_df["oos_label"] == "unsupported"
]["category"].unique()

known_categories, unseen_categories = train_test_split(
    sorted(unsupported_categories),
    test_size=0.20,
    random_state=42
)

print("\nKnown categories:", len(known_categories))
print("Unseen categories:", len(unseen_categories))

print("\nReserved unseen categories:")
print(unseen_categories)

unseen_df = oos_df[
    oos_df["category"].isin(unseen_categories)
].copy()

known_df = oos_df[
    ~oos_df["category"].isin(unseen_categories)
].copy()

unseen_df = oos_df[
    oos_df["category"].isin(unseen_categories)
].copy()

known_df = oos_df[
    ~oos_df["category"].isin(unseen_categories)
].copy()


print("\nKnown messages:", len(known_df))
print("Unseen messages:", len(unseen_df))

print("\nKnown distribution:")
print(known_df["oos_label"].value_counts())

print("\nUnseen distribution:")
print(unseen_df["oos_label"].value_counts())


train_df, val_df = train_test_split(
    known_df,
    test_size=0.20,
    random_state=42,
    stratify=known_df["oos_label"]
)


output_dir = DATA_DIR / "processed"

output_dir.mkdir(exist_ok=True)

train_df.to_csv(output_dir / "oos_train.csv", index=False)
val_df.to_csv(output_dir / "oos_val.csv", index=False)
unseen_df.to_csv(output_dir / "oos_unseen.csv", index=False)

print("\nTraining:", train_df.shape)
print("Validation:", val_df.shape)
print("Unseen:", unseen_df.shape)

print("\nTraining distribution:")
print(train_df["oos_label"].value_counts())

print("\nValidation distribution:")
print(val_df["oos_label"].value_counts())


intent_train = train_df[
    train_df["oos_label"] == "supported"
].copy()

intent_val = val_df[
    val_df["oos_label"] == "supported"
].copy()

intent_train.to_csv(
    output_dir / "intent_train.csv",
    index=False
)

intent_val.to_csv(
    output_dir / "intent_val.csv",
    index=False
)

print("\nIntent Training:", intent_train.shape)
print("Intent Validation:", intent_val.shape)

print("\nTraining distribution:")
print(intent_train["final_label"].value_counts())

print("\nValidation distribution:")
print(intent_val["final_label"].value_counts())


overlap = set(intent_train["text"]) & set(intent_val["text"])

print("\nOverlapping messages:", len(overlap))