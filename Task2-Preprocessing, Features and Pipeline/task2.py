import os

os.makedirs("models", exist_ok=True)

import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)
from sklearn.model_selection import cross_val_score, StratifiedKFold

from feature_engineering import FeatureEngineer

df = pd.read_csv("data/loan_data.csv")

print("Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

X = df.drop(columns=["approved"])
y = df["approved"]

numeric_features = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "application_year",
    "application_month",
    "income_loan_ratio",
    "log_loan_amount"
]

categorical_features = [
    "employment_type",
    "property_area"
]

ordinal_features = ["education"]

numeric_transformer = Pipeline(steps=[

    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler())

])

categorical_transformer = Pipeline(steps=[

    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OneHotEncoder(handle_unknown="ignore"))

])

ordinal_transformer = Pipeline(steps=[

    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OrdinalEncoder(
        categories=[[
            "High School",
            "Bachelor",
            "Master",
            "PhD"
        ]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))

])

preprocessor = ColumnTransformer(

    transformers=[

        ("num", numeric_transformer, numeric_features),

        ("cat", categorical_transformer, categorical_features),

        ("ord", ordinal_transformer, ordinal_features)

    ],

    remainder="drop"

)

pipeline = Pipeline(steps=[

    ("feature_engineering", FeatureEngineer()),

    ("preprocessing", preprocessor),

    ("classifier", __import__(
        "sklearn.ensemble",
        fromlist=["RandomForestClassifier"]
    ).RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))

])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(

    pipeline,

    X,
    y,
    cv=cv,
    scoring="accuracy"

)

print("\nCross Validation Scores:", scores)

print(
    "Pipeline CV accuracy:",
    round(scores.mean(), 4)
)

knn_numeric_transformer = Pipeline(steps=[

    ("imputer", KNNImputer(n_neighbors=5)),

    ("scaler", StandardScaler())

])

knn_preprocessor = ColumnTransformer(

    transformers=[

        ("num", knn_numeric_transformer, numeric_features),

        ("cat", categorical_transformer, categorical_features),

        ("ord", ordinal_transformer, ordinal_features)

    ]

)

knn_pipeline = Pipeline(steps=[

    ("feature_engineering", FeatureEngineer()),

    ("preprocessing", knn_preprocessor),

    ("classifier", __import__(
        "sklearn.ensemble",
        fromlist=["RandomForestClassifier"]
    ).RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))

])

knn_scores = cross_val_score(

    knn_pipeline,

    X,

    y,

    cv=cv,

    scoring="accuracy"

)

print("\nKNN Imputer CV Accuracy:", round(knn_scores.mean(), 4))

pipeline.fit(X, y)

print("\nFinal pipeline trained successfully!")

joblib.dump(
    pipeline,
    "models/loan_pipeline.joblib"
)

print("Pipeline saved successfully!")

loaded_model = joblib.load(
    "models/loan_pipeline.joblib"
)

print("Pipeline loaded successfully!")

new_data = pd.DataFrame({

    "application_date": [
        "2026-01-15",
        "2026-02-20",
        "2026-03-10"
    ],

    "age": [25, 40, 32],

    "income": [50000, 80000, 60000],

    "loan_amount": [100000, 150000, 90000],

    "credit_score": [720, 650, 780],

    "education": [
        "Bachelor",
        "Master",
        "High School"
    ],

    "employment_type": [
        "Salaried",
        "Self-employed",
        "Salaried"
    ],

    "property_area": [
        "Urban",
        "Rural",
        "Semiurban"
    ]

})


predictions = loaded_model.predict(new_data)

print("\nPredictions for 3 new rows:")
print(predictions)
