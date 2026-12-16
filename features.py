import numpy as np


def add_features(X):
    """Used by both training and prediction."""
    X = X.copy()
    # a missing account value is information in itself, so keep it as a category
    for col in ["Saving accounts", "Checking account"]:
        X[col] = X[col].fillna("unknown")
    X["Monthly payment"] = X["Credit amount"] / X["Duration"]
    X["Log credit"] = np.log1p(X["Credit amount"])
    return X