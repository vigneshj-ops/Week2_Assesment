import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

df = pd.read_csv("Telco-Customer-Churn.csv")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Convert target into 0 and 1
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Remove customer ID
df = df.drop(columns=["customerID"], errors="ignore")

# Remove rows with missing target
df = df.dropna(subset=["Churn"])

X = df.drop("Churn", axis=1)
y = df["Churn"].astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Second split: 20% validation, 20% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTRAIN / VALIDATION / TEST SPLIT")
print("--------------------------------")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nTest data is kept aside for final evaluation.")

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = X.select_dtypes(
    include=["object"]
).columns

# Preprocessing for Decision Tree
tree_preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_columns),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_columns)
    ]
)

depths = [1, 3, 5, 10, None]

train_scores = []
val_scores = []

print("\nDECISION TREE RESULTS")
print("---------------------")

for depth in depths:

    model = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_prediction = model.predict(X_train)
    val_prediction = model.predict(X_val)

    train_accuracy = accuracy_score(
        y_train, train_prediction
    )

    val_accuracy = accuracy_score(
        y_val, val_prediction
    )

    train_scores.append(train_accuracy)
    val_scores.append(val_accuracy)

    print(
        f"Depth {depth}: "
        f"Train {train_accuracy:.2f} "
        f"Validation {val_accuracy:.2f}"
    )


# Plot train vs validation accuracy
plt.figure(figsize=(9, 5))

depth_labels = ["1", "3", "5", "10", "None"]

plt.plot(
    depth_labels,
    train_scores,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_labels,
    val_scores,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Decision Tree Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting: Training vs Validation Accuracy")
plt.legend()
plt.grid()
plt.savefig("overfitting_plot.png")
plt.show()

lr_preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_columns),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_columns)
    ]
)

lr_model = Pipeline([
    ("preprocessor", lr_preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

cv_scores = cross_val_score(
    lr_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nLOGISTIC REGRESSION - 5 FOLD CV")
print("--------------------------------")
print("Individual scores:", np.round(cv_scores, 3))
print(f"Mean accuracy: {cv_scores.mean():.2f}")
print(f"Standard deviation: {cv_scores.std():.2f}")

print(
    f"CV: {cv_scores.mean():.2f} "
    f"+/- {cv_scores.std():.2f}"
)

X_numeric = X[["tenure", "MonthlyCharges"]].copy()

print("\nDATA LEAKAGE DEMONSTRATION")
print("--------------------------")

# WRONG WAY: Scale before splitting
scaler_wrong = StandardScaler()

X_scaled_wrong = scaler_wrong.fit_transform(X_numeric)

X_train_wrong, X_val_wrong, y_train_wrong, y_val_wrong = train_test_split(
    X_scaled_wrong,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

wrong_model = LogisticRegression(max_iter=1000)

wrong_model.fit(X_train_wrong, y_train_wrong)

wrong_prediction = wrong_model.predict(X_val_wrong)

wrong_accuracy = accuracy_score(
    y_val_wrong, wrong_prediction
)

print("Accuracy with scaling before split:", round(wrong_accuracy, 3))


# CORRECT WAY: Split first, scale training data only
X_train_raw, X_val_raw, y_train_raw, y_val_raw = train_test_split(
    X_numeric,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

scaler_correct = StandardScaler()

X_train_correct = scaler_correct.fit_transform(X_train_raw)

X_val_correct = scaler_correct.transform(X_val_raw)

correct_model = LogisticRegression(max_iter=1000)

correct_model.fit(X_train_correct, y_train_raw)

correct_prediction = correct_model.predict(X_val_correct)

correct_accuracy = accuracy_score(
    y_val_raw, correct_prediction
)

print("Accuracy with correct scaling:", round(correct_accuracy, 3))


print("\nSUPERVISED VS UNSUPERVISED")
print("--------------------------")

problems = {
    "Spam Detection": "Supervised",
    "Customer Segmentation": "Unsupervised",
    "House Price Prediction": "Supervised",
    "Anomaly Detection": "Unsupervised"
}

for problem, category in problems.items():
    print(problem, ":", category)

print("\nMACHINE LEARNING WORKFLOW")
print("-------------------------")

workflow = [
    "1. Collect Data",
    "2. Clean and Prepare Data",
    "3. Explore and Analyze Data",
    "4. Split Data into Train, Validation and Test",
    "5. Train Machine Learning Model",
    "6. Evaluate and Improve Model",
    "7. Deploy the Final Model"
]

for step in workflow:
    print(step)


print("\nTASK COMPLETED SUCCESSFULLY!")
