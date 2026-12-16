import pandas as pd

from features import add_features


def add_features_v2(X):
    X = add_features(X)
    X["Age group"] = pd.cut(X["Age"], [0, 25, 35, 50, 200],
                            labels=["young", "adult", "middle", "senior"]).astype(str)
    X["Duration group"] = pd.cut(X["Duration"], [0, 12, 24, 36, 1000],
                                 labels=["short", "medium", "long", "very long"]).astype(str)
    X["Accounts"] = X["Checking account"] + " + " + X["Saving accounts"]
    return X