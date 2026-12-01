
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        # Convert application date into datetime
        date = pd.to_datetime(
            X["application_date"],
            errors="coerce"
        )

        # Feature 1: Date decomposition
        X["application_year"] = date.dt.year
        X["application_month"] = date.dt.month

        # Feature 2: Income / loan amount interaction
        X["income_loan_ratio"] = (
            X["income"] / X["loan_amount"].replace(0, np.nan)
        )

        # Feature 3: Log transformation of loan amount
        X["log_loan_amount"] = np.log1p(
            X["loan_amount"].clip(lower=0)
        )

        # Remove original date column
        X = X.drop(columns=["application_date"])

        return X
