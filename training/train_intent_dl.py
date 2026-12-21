import pandas as pd
import torch

from dataset import DATA_DIR
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

train_df = pd.read_csv(DATA_DIR / "processed" / "intent_train.csv")
val_df = pd.read_csv(DATA_DIR / "processed" / "intent_val.csv")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(train_df["text"])
X_val = vectorizer.transform(val_df["text"])

encoder = LabelEncoder()

y_train = encoder.fit_transform(train_df["final_label"])
y_val = encoder.transform(val_df["final_label"])

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Classes:", encoder.classes_)
print("Encoded labels:", y_train[:10])




import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)

X_train_tensor = torch.tensor(
    X_train.toarray(), dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val.toarray(), dtype=torch.float32
)

y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

train_dataset = TensorDataset(
    X_train_tensor, y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)


model = nn.Sequential(
    nn.Linear(X_train.shape[1], 128),
    nn.ReLU(),
    nn.Dropout(0.2),

    nn.Linear(128, 64),
    nn.ReLU(),

    nn.Linear(64, len(encoder.classes_))
)

print(model)


from sklearn.utils.class_weight import compute_class_weight
import numpy as np

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = torch.tensor(
    weights, dtype=torch.float32
)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)



import copy
from sklearn.metrics import f1_score

epochs = 10
best_f1 = -1
best_state = None

for epoch in range(epochs):

    model.train()

    total_loss = 0
    correct = 0

    for features, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

    train_acc = correct / len(train_dataset)

    model.eval()

    with torch.no_grad():

        val_outputs = model(X_val_tensor)

        val_predictions = val_outputs.argmax(dim=1)

        val_acc = (
            val_predictions == y_val_tensor
        ).float().mean().item()

        val_f1 = f1_score(
            y_val,
            val_predictions.numpy(),
            average="macro"
        )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Loss: {total_loss/len(train_loader):.4f} | "
        f"Train: {train_acc:.2%} | "
        f"Val: {val_acc:.2%} | "
        f"F1: {val_f1:.4f}"
    )

model.load_state_dict(best_state)

print("\nBest epoch:", best_epoch)
print("Best validation F1:", best_f1)


from sklearn.metrics import classification_report, confusion_matrix

model.eval()

with torch.no_grad():

    outputs = model(X_val_tensor)

    predictions = outputs.argmax(dim=1).numpy()

print("\nDL CLASSIFICATION REPORT")

print(classification_report(
    y_val,
    predictions,
    target_names=encoder.classes_,
    digits=4
))


print("\nClasses:", encoder.classes_)

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_val,
    predictions
))


import joblib
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"

MODEL_DIR.mkdir(exist_ok=True)

torch.save({
    "model_state": model.state_dict(),
    "input_size": X_train.shape[1],
    "output_size": len(encoder.classes_),
    "best_epoch": best_epoch,
    "validation_f1": float(best_f1)
}, MODEL_DIR / "intent_dl_v2.pt")

joblib.dump(
    vectorizer,
    MODEL_DIR / "intent_vectorizer_v2.joblib"
)

joblib.dump(
    encoder,
    MODEL_DIR / "intent_encoder_v2.joblib"
)

print("\nUpdated DL model saved successfully.")
