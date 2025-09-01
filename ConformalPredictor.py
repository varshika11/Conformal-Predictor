import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from collections import Counter

# Load Ionosphere dataset
def load_ionosphere(file_path="ionosphere.txt"):
    X = np.genfromtxt(file_path, delimiter=",", usecols=np.arange(34))
    y = np.genfromtxt(file_path, delimiter=",", usecols=34, dtype=int)
    return X, y

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

def kNN(X_train, y_train, X_test, y_test, k=1):
    predictions = []
    for x_test in X_test:
        distances = np.linalg.norm(X_train - x_test, axis=1)
        nearest_indices = distances.argsort()[:k]
        nearest_labels = y_train[nearest_indices]
        pred = Counter(nearest_labels).most_common(1)[0][0]
        predictions.append(pred)

    predictions = np.array(predictions)
    error_count = np.sum(predictions != y_test)
    error_rate = error_count / len(y_test)

    print(f"Errors: {error_count}, Error rate: {error_rate:.3f}")

def conformal_predictor(X_train, y_train, X_test, y_test):
    n_train = X_train.shape[0]
    unique_labels = np.unique(y_train)
    p_values_table = []

    for x_test in X_test:
        p_values = {}
        for label in unique_labels:
            augmented_y = np.append(y_train, label)
            augmented_X = np.vstack([X_train, x_test])
            distances = np.linalg.norm(augmented_X[:, None, :] - augmented_X[None, :, :], axis=2)
            # conformity score: distance to nearest same-class / nearest different-class
            scores = []
            for i in range(n_train):
                same_class = np.where(augmented_y == augmented_y[i])[0]
                diff_class = np.where(augmented_y != augmented_y[i])[0]
                nearest_same = np.min(distances[i, same_class[same_class != i]])
                nearest_diff = np.min(distances[i, diff_class])
                score = nearest_diff / nearest_same if nearest_same != 0 else 0
                scores.append(score)
            test_score = scores[-1]
            rank = sum(s < test_score for s in scores) + 1
            p_values[label] = rank / (n_train + 1)
        p_values_table.append(p_values)

    # average false p-value
    avg_false_p = np.mean([p[l] for i, p in enumerate(p_values_table) 
                           for l in unique_labels if l != y_test[i]])
    print(f"Average false p-value: {avg_false_p:.3f}")

# ------------------ Run experiments ------------------
datasets = [("Ionosphere", load_ionosphere), ("Iris", lambda: load_iris(return_X_y=True))]

for name, loader in datasets:
    print(f"Dataset: {name}")
    X, y = loader()
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1810)

    print("kNN k=1")
    kNN(X_train, y_train, X_test, y_test, k=1)
    print("kNN k=3")
    kNN(X_train, y_train, X_test, y_test, k=3)
    print("Conformal Predictor")
    conformal_predictor(X_train, y_train, X_test, y_test)
    print("-----")