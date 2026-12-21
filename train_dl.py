from dl_model import IntentClassifier

from dataset import load_dataset
from sklearn.model_selection import train_test_split

train = load_dataset("train.csv")
test = load_dataset("test.csv")

train, val = train_test_split(
    train,
    test_size=0.2,
    random_state=42,
    stratify=train["intent"]
)

print("Training samples:", len(train))
print("Validation samples:", len(val))
print("Testing samples:", len(test))

#convert into numerical feature :

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2
)

X_train = vectorizer.fit_transform(train["text"])
X_val = vectorizer.transform(val["text"])
X_test = vectorizer.transform(test["text"])

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

#Encode the labels
#PyTorch's Cross-Entropy Loss, in the class-index format we will use, requires numerical class indices.

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

y_train =encoder.fit_transform(train["intent"])
y_val=encoder.fit_transform(val["intent"])
y_test=encoder.fit_transform(test["intent"])

print("Classes:", encoder.classes_)
print("Encoded labels:", y_train[:5])

#Convert everything into tensors
#Currently, our TF-IDF features are sparse matrices, and our encoded labels are NumPy arrays.

import torch

X_train = torch.tensor(
    X_train.toarray(), dtype=torch.float32
)

X_val = torch.tensor(
    X_val.toarray(), dtype=torch.float32
)

X_test = torch.tensor(
    X_test.toarray(), dtype=torch.float32
)

y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

print(X_train.shape)
print(y_train.shape)


#TensorDataset pairs them together so that every customer message remains associated with its correct label.

from torch.utils.data import TensorDataset

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

print(train_dataset[0])


#mini-batch training
#We need to divide our dataset into batches. PyTorch provides DataLoader to automate this process.

from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


#Inspect an actual batch

features, labels = next(iter(train_loader))

print("Feature batch shape:", features.shape)
print("Label batch shape:", labels.shape)
print("Labels:", labels)
print("Total batches:", len(train_loader))


input_size = X_train.shape[1]
num_classes = len(encoder.classes_)

model = IntentClassifier(input_size, num_classes)

print("\nNeural Network:")
print(model)

outputs = model(features)

print("\nInput shape:", features.shape)
print("Output shape:", outputs.shape)



# Part 5.10 — Train the neural network

import torch.nn as nn

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 10

for epoch in range(epochs):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in train_loader:
        # 1. Clear gradients from the previous batch
        optimizer.zero_grad()

        # 2. Predict four scores for each message
        outputs = model(features)

        # 3. Compare predictions with correct labels
        loss = criterion(outputs, labels)

        # 4. Calculate gradients
        loss.backward()

        # 5. Update network weights
        optimizer.step()

        # Track training results
        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {average_loss:.4f} | "
        f"Train Accuracy: {accuracy:.2%}"
    )



# Part 5.11 — Validate the trained network

model.eval()

val_loss = 0.0
val_correct = 0
val_total = 0

with torch.no_grad():
    for features, labels in val_loader:
        outputs = model(features)
        loss = criterion(outputs, labels)

        val_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        val_correct += (predictions == labels).sum().item()
        val_total += labels.size(0)

average_val_loss = val_loss / val_total
val_accuracy = val_correct / val_total

print("\nValidation Results")
print(f"Validation Loss: {average_val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.2%}")




# Part 5.12 — Final test evaluation

from sklearn.metrics import classification_report, confusion_matrix

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for features, labels in test_loader:
        outputs = model(features)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

print("\nFinal Test Results")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        zero_division=0
    )
)

print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))




import os
import joblib
import torch


# Part 5.13 — Save trained artifacts

os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/intent_dl_model.pt"
)

joblib.dump(
    vectorizer,
    "models/intent_dl_vectorizer.joblib"
)

joblib.dump(
    encoder,
    "models/intent_dl_encoder.joblib"
)

print("\nSaved neural network and preprocessing artifacts.")
