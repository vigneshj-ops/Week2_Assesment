
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, silhouette_score

from xgboost import XGBClassifier


# 1. Load data
df = pd.read_csv("data/loan_data.csv")

X = df.drop(columns=["approved", "application_date"])
y = LabelEncoder().fit_transform(df["approved"])

# 2. Preprocessing
num_cols = ["age", "income", "loan_amount", "credit_score"]
cat_cols = ["education", "employment_type", "property_area"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", __import__("sklearn").preprocessing.OneHotEncoder(
            handle_unknown="ignore"))
    ]), cat_cols)
])

# 3. Train and validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Classification models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, oob_score=True, random_state=42
    )
}

results = []

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_val)

    score = accuracy_score(y_val, pred)
    results.append([name, score])

    print("\n", name)
    print("Validation Accuracy:", score)

    if name == "Logistic Regression":
        print("Predicted probabilities:")
        print(pipeline.predict_proba(X_val.iloc[:5]))
        print("Predictions:", pipeline.predict(X_val.iloc[:5]))

    if name == "Random Forest":
        print("OOB Score:", pipeline.named_steps["model"].oob_score_)

        importance = pipeline.named_steps["model"].feature_importances_
        features = pipeline.named_steps["preprocessor"].get_feature_names_out()

        print("Top 5 Features:")
        print(pd.Series(importance, index=features).nlargest(5))


# 5. XGBoost with early stopping
preprocessor.fit(X_train)

X_train_xgb = preprocessor.transform(X_train)
X_val_xgb = preprocessor.transform(X_val)

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    eval_metric="logloss",
    early_stopping_rounds=20,
    random_state=42
)

xgb.fit(
    X_train_xgb,
    y_train,
    eval_set=[(X_val_xgb, y_val)],
    verbose=False
)

xgb_pred = xgb.predict(X_val_xgb)

xgb_score = accuracy_score(y_val, xgb_pred)

results.append(["XGBoost", xgb_score])

print("\nXGBoost Accuracy:", xgb_score)

print("XGBoost Top 5 Features:")
features = preprocessor.get_feature_names_out()
print(pd.Series(xgb.feature_importances_, index=features).nlargest(5))


# 6. Results table
results = pd.DataFrame(results, columns=["Model", "Validation Score"])

print("\nMODEL RESULTS")
print(results)

results.to_csv("model_results.csv", index=False)

# 7. Linear, Ridge and Lasso Regression

X_reg = df[["age", "income", "credit_score"]]
y_reg = df["loan_amount"]

# Remove rows where loan_amount is missing
data = pd.concat([X_reg, y_reg], axis=1).dropna()

X_reg = data[["age", "income", "credit_score"]]
y_reg = data["loan_amount"]

# Scale input features
scaler = StandardScaler()
X_reg = scaler.fit_transform(X_reg)

# Train models
linear = LinearRegression()
ridge = Ridge()
lasso = Lasso()

linear.fit(X_reg, y_reg)
ridge.fit(X_reg, y_reg)
lasso.fit(X_reg, y_reg)

# Compare coefficients
print("\nREGRESSION COEFFICIENTS")

print(pd.DataFrame({
    "Feature": ["age", "income", "credit_score"],
    "Linear": linear.coef_,
    "Ridge": ridge.coef_,
    "Lasso": lasso.coef_
}))

# Count Lasso zero coefficients
print("Lasso Zero Coefficients:", np.sum(lasso.coef_ == 0))

# 8. K-Means clustering
cluster_data = df[["age", "income", "credit_score"]]

cluster_data = SimpleImputer(strategy="median").fit_transform(cluster_data)
cluster_data = StandardScaler().fit_transform(cluster_data)

inertia = []
silhouette = []

for k in range(2, 9):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(cluster_data)

    inertia.append(kmeans.inertia_)
    silhouette.append(silhouette_score(cluster_data, labels))

    print(f"K={k}, Silhouette Score={silhouette[-1]:.4f}")


# 9. Elbow plot
plt.plot(range(2, 9), inertia, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Curve")
plt.savefig("elbow_curve.png")
plt.show()


# 10. Silhouette plot
plt.plot(range(2, 9), silhouette, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores")
plt.savefig("silhouette_scores.png")
plt.show()


# 11. Customer segments
best_k = range(2, 9)[np.argmax(silhouette)]

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)

df["cluster"] = kmeans.fit_predict(cluster_data)

print("\nCUSTOMER SEGMENTS")
print(df.groupby("cluster")[["age", "income", "credit_score"]].mean())

df.to_csv("clustered_loan_data.csv", index=False)

print("\nTASK COMPLETED!")
