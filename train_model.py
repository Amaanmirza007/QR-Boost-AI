
import csv
import pickle
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load labelled dataset
with open("training_data.csv", newline="") as file:
    records = list(csv.DictReader(file))

feature_names = [
    "brightness",
    "contrast",
    "sharpness",
    "noise",
    "entropy"
]

# Train AI only on baseline failures
train = [
    row for row in records
    if row["split"] == "train"
    and row["baseline_success"] == "0"
]

test = [
    row for row in records
    if row["split"] == "test"
    and row["baseline_success"] == "0"
]


def get_features(rows):
    return np.array([
        [float(row[name]) for name in feature_names]
        for row in rows
    ])


X_train = get_features(train)
y_train = [row["label"] for row in train]

X_test = get_features(test)
y_test = [row["label"] for row in test]

# Create Decision Tree model
model = DecisionTreeClassifier(
    max_depth=6,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Evaluate classifier
print("\n===== AI TRAINING RESULTS =====")

print("Training samples:", len(train))
print("Testing samples:", len(test))

print("Training accuracy:",
      round(model.score(X_train, y_train) * 100, 2), "%")

print("Testing accuracy:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(
    y_test, predictions, zero_division=0
))

print("\n===== CONFUSION MATRIX =====")

labels = sorted(set(y_test) | set(predictions))

print("Labels:", labels)

print(confusion_matrix(
    y_test, predictions, labels=labels
))

# Evaluate actual QR recovery
all_test = [
    row for row in records
    if row["split"] == "test"
]

total = len(all_test)

baseline_correct = sum(
    int(row["baseline_success"])
    for row in all_test
)

ai_recovered = 0
exhaustive_recovered = 0

for row, prediction in zip(test, predictions):

    methods = row["successful_methods"].split("|")

    if row["successful_methods"]:
        exhaustive_recovered += 1

    if prediction in methods:
        ai_recovered += 1

ai_correct = baseline_correct + ai_recovered

print("\n===== QR RECOGNITION RESULTS =====")

print("Total independent test images:", total)

print("Baseline accuracy:",
      round(baseline_correct / total * 100, 2), "%")

print("AI-assisted accuracy:",
      round(ai_correct / total * 100, 2), "%")

print("Exhaustive enhancement accuracy:",
      round((baseline_correct + exhaustive_recovered)
            / total * 100, 2), "%")

print("Additional AI recoveries:", ai_recovered)

print("Improvement:",
      round(ai_recovered / total * 100, 2),
      "percentage points")

# Feature importance
print("\n===== FEATURE IMPORTANCE =====")

for name, importance in zip(
    feature_names, model.feature_importances_
):
    print(f"{name}: {importance:.4f}")

# Save trained AI model
with open("qr_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nAI model saved as qr_model.pkl")
print("Model training completed successfully!")
