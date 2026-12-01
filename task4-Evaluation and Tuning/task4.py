
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score,
    precision_recall_curve, mean_absolute_error,
    mean_squared_error, r2_score
)

from sklearn.dummy import DummyRegressor
from xgboost import XGBClassifier
from scipy.stats import randint, uniform


# =====================================
# 1. LOAD DATA
# =====================================

df = pd.read_csv("data/loan_data.csv")

X = df.drop(columns=["approved", "application_date"])
y = LabelEncoder().fit_transform(df["approved"])

num_cols = ["age", "income", "loan_amount", "credit_score"]
cat_cols = ["education", "employment_type", "property_area"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])


# =====================================
# 2. TRAIN, VALIDATION AND TEST SPLIT
# =====================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)


# =====================================
# 3. CREATE CLASSIFICATION MODELS
# =====================================

logistic = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

tree = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

forest = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

xgb = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        eval_metric="logloss",
        random_state=42
    ))
])


# =====================================
# 4. GRID SEARCH - RANDOM FOREST
# =====================================

grid_params = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    forest,
    grid_params,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_forest = grid_search.best_estimator_

print("\nRANDOM FOREST GRID SEARCH")
print("Best Parameters:", grid_search.best_params_)
print("Best Score:", grid_search.best_score_)


# =====================================
# 5. RANDOMIZED SEARCH - XGBOOST
# =====================================

random_params = {
    "model__n_estimators": randint(100, 400),
    "model__max_depth": randint(2, 8),
    "model__learning_rate": uniform(0.01, 0.2)
}

random_search = RandomizedSearchCV(
    xgb,
    random_params,
    n_iter=15,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

best_xgb = random_search.best_estimator_

print("\nXGBOOST RANDOM SEARCH")
print("Best Parameters:", random_search.best_params_)
print("Best Score:", random_search.best_score_)


# =====================================
# 6. EVALUATE ALL CLASSIFIERS
# =====================================

models = {
    "Logistic Regression": logistic,
    "Decision Tree": tree,
    "Random Forest": best_forest,
    "XGBoost": best_xgb
}

results = []

for name, model in models.items():

    if name in ["Logistic Regression", "Decision Tree"]:
        model.fit(X_train, y_train)

    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, pred)
    precision = precision_score(y_val, pred, zero_division=0)
    recall = recall_score(y_val, pred, zero_division=0)
    f1 = f1_score(y_val, pred, zero_division=0)
    auc = roc_auc_score(y_val, prob)

    print("\n", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC-AUC:", auc)
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, pred))

    results.append([name, accuracy, precision, recall, f1, auc])


# =====================================
# 7. RESULTS TABLE
# =====================================

results_df = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"
])

print("\nMODEL COMPARISON")
print(results_df)

results_df.to_csv("evaluation_results.csv", index=False)


# =====================================
# 8. ROC CURVES - 3 MODELS
# =====================================

plt.figure(figsize=(8, 6))

for name in ["Logistic Regression", "Random Forest", "XGBoost"]:

    model = models[name]
    prob = model.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_val, prob)
    auc = roc_auc_score(y_val, prob)

    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.2f}")

plt.plot([0, 1], [0, 1], "--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.savefig("roc_curve.png")
plt.show()


# =====================================
# 9. DECISION THRESHOLD - 75% RECALL
# =====================================

best_model_name = results_df.sort_values(
    "ROC-AUC", ascending=False
).iloc[0]["Model"]

best_model = models[best_model_name]

prob = best_model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = precision_recall_curve(
    y_val, prob
)

valid = np.where(recall_values[:-1] >= 0.75)[0]

if len(valid) > 0:

    best_index = valid[np.argmax(precision_values[valid])]

    threshold = thresholds[best_index]

    threshold_pred = (prob >= threshold).astype(int)

    print("\nDECISION THRESHOLD")
    print("Best Model:", best_model_name)
    print("Threshold:", threshold)
    print("Recall:", recall_score(y_val, threshold_pred))
    print("Precision:", precision_score(y_val, threshold_pred))

else:
    print("\nNo threshold achieved 75% recall.")


# =====================================
# 10. REGRESSION - LOAN AMOUNT
# =====================================

reg_data = df[
    ["age", "income", "credit_score", "loan_amount"]
].dropna()

X_reg = reg_data[["age", "income", "credit_score"]]
y_reg = reg_data["loan_amount"]

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_reg_train = scaler.fit_transform(X_reg_train)
X_reg_test = scaler.transform(X_reg_test)

# Linear Regression
reg_model = LinearRegression()
reg_model.fit(X_reg_train, y_reg_train)

reg_pred = reg_model.predict(X_reg_test)

# Mean baseline
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_reg_train, y_reg_train)

baseline_pred = baseline.predict(X_reg_test)


print("\nREGRESSION RESULTS")

print("Linear Regression MAE:",
      mean_absolute_error(y_reg_test, reg_pred))

print("Linear Regression RMSE:",
      np.sqrt(mean_squared_error(y_reg_test, reg_pred)))

print("Linear Regression R2:",
      r2_score(y_reg_test, reg_pred))

print("\nMEAN BASELINE")

print("Baseline MAE:",
      mean_absolute_error(y_reg_test, baseline_pred))

print("Baseline RMSE:",
      np.sqrt(mean_squared_error(y_reg_test, baseline_pred)))

print("Baseline R2:",
      r2_score(y_reg_test, baseline_pred))


# =====================================
# 11. FINAL TEST EVALUATION
# =====================================

# Best model is evaluated on test data only once

test_pred = best_model.predict(X_test)
test_prob = best_model.predict_proba(X_test)[:, 1]

print("\nFINAL TEST RESULTS")
print("Best Model:", best_model_name)
print("Test Accuracy:", accuracy_score(y_test, test_pred))
print("Test Precision:", precision_score(y_test, test_pred, zero_division=0))
print("Test Recall:", recall_score(y_test, test_pred, zero_division=0))
print("Test F1:", f1_score(y_test, test_pred, zero_division=0))
print("Test ROC-AUC:", roc_auc_score(y_test, test_prob))

print("\nTASK COMPLETED!")
