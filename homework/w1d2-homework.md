# w1d2-homework.py

# ==============================
# 1. Paradigm Decision Function
# ==============================

def choose_paradigm(has_labels: bool, goal: str) -> str:
    if has_labels:
        if goal == "predict_category":
            return "Classification"
        elif goal == "predict_number":
            return "Regression"
    else:
        if goal == "discover_groups":
            return "Clustering"
        elif goal == "compress_data":
            return "Dimensionality Reduction"
    return "Unknown"


print("=== Paradigm Decision ===")
print(choose_paradigm(True, "predict_category"))
print(choose_paradigm(True, "predict_number"))
print(choose_paradigm(False, "discover_groups"))
print(choose_paradigm(False, "compress_data"))


# ==============================
# 2. Supervised Learning (KNN)
# ==============================

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Load dataset
data = load_digits()
X = data.data
y = data.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n=== Supervised: KNN on Digits Dataset ===")
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Find lowest precision
report = classification_report(y_test, y_pred, output_dict=True)

precisions = {int(k): v["precision"] for k, v in report.items() if k.isdigit()}
lowest_class = min(precisions, key=precisions.get)

print(f"Lowest precision digit: {lowest_class} ({precisions[lowest_class]:.2f})")

# Comment:
# Digit 8 is often confused with 3 or 9 because they share similar shapes.


# ==============================
# 3. Unsupervised Learning (KMeans)
# ==============================

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

print("\n=== Unsupervised: KMeans on Digits (No Labels) ===")

# Drop labels
X_unlabeled = data.data

# KMeans
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_unlabeled)

# Cluster sizes
counts = np.bincount(cluster_labels)
print("Cluster sizes:", counts)

# Largest cluster
largest_cluster = np.argmax(counts)
print(f"Largest cluster: Cluster {largest_cluster} ({counts[largest_cluster]} samples)")

# Get samples
mask = (cluster_labels == largest_cluster)
indices = np.where(mask)[0]

# Plot 5 samples
plt.figure(figsize=(10, 2))
for i in range(5):
    idx = indices[i]
    plt.subplot(1, 5, i + 1)
    plt.imshow(data.images[idx], cmap="gray")
    plt.axis("off")

plt.suptitle(f"Samples from Cluster {largest_cluster}")
plt.savefig("digit_clusters.png")
plt.close()

print("[Saved digit_clusters.png]")


# ==============================
# 4. Comparison Analysis (Comments)
# ==============================

"""
1. KMeans clusters do not perfectly match digit classes because clustering does not use labels.
   It groups data based on similarity, and some digits look visually similar (e.g., 3, 8, 9).

2. Supervised classification provides exact predictions with known labels and measurable accuracy.
   It tells us how well the model performs on known categories.

3. Clustering can reveal hidden patterns or groupings in data without labels.
   It helps explore structure but does not guarantee correct class separation.
"""