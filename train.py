import warnings

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from features_v2 import add_features_v2

warnings.filterwarnings("ignore", category=FutureWarning)

data = pd.read_csv("dataset/german_credit_data.csv")
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

X = data.drop("Risk", axis=1)
y = data["Risk"]

numeric = ["Age", "Credit amount", "Duration", "Monthly payment", "Log credit"]
categorical = ["Sex", "Job", "Housing", "Saving accounts",
               "Checking account", "Purpose",
               "Age group", "Duration group", "Accounts"]

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("encoder", OneHotEncoder(handle_unknown="ignore"))]),
     categorical),
])

pipeline = Pipeline([
    ("features", FunctionTransformer(add_features_v2)),
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression()),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

forest = RandomForestClassifier(n_estimators=300, max_depth=8,
                                min_samples_leaf=3, random_state=42)
extra = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=42)
boost = GradientBoostingClassifier(n_estimators=100, learning_rate=0.03,
                                   max_depth=2, random_state=42)
logistic = LogisticRegression(C=0.3, max_iter=5000)

candidates = {
    "Logistic Regression": (logistic, {"classifier__C": [0.03, 0.1, 0.3, 1]}),
    "Random Forest": (forest, {"classifier__max_depth": [5, 8, None],
                               "classifier__min_samples_leaf": [2, 3, 5]}),
    "Extra Trees": (extra, {"classifier__min_samples_leaf": [2, 3, 5]}),
    "Gradient Boosting": (boost, {"classifier__n_estimators": [50, 100, 200]}),
    "SVM": (SVC(), {"classifier__C": [0.3, 1, 3],
                    "classifier__gamma": ["scale", 0.03]}),
    "Combined (voting)": (VotingClassifier(
        [("lr", logistic), ("rf", forest), ("et", extra), ("gb", boost)],
        voting="soft"), {}),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_name, best_search = None, None

print("Cross-validation accuracy on training data:")
for name, (classifier, grid) in candidates.items():
    grid = {"classifier": [classifier], **grid}
    search = GridSearchCV(pipeline, grid, cv=cv, scoring="accuracy", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"  {name}: {search.best_score_ * 100:.2f}%")
    if best_search is None or search.best_score_ > best_search.best_score_:
        best_name, best_search = name, search

model = best_search.best_estimator_
y_pred = model.predict(X_test)

print("\nBest model:", best_name)
print(f"Baseline (always the majority class): "
      f"{y_test.value_counts(normalize=True).max() * 100:.2f}%")
print(f"Test accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

scores = (model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba")
          else model.decision_function(X_test))
print(f"ROC AUC: {roc_auc_score(y_test, scores):.3f}")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, "credit_model.pkl")
print("Model saved successfully!")

proba = model.predict_proba(X_test)
bad = list(model.classes_).index("bad")

print("\nEffect of the decision threshold:")
for t in [0.5, 0.4, 0.3, 0.2]:
    pred = ["bad" if p >= t else "good" for p in proba[:, bad]]
    print(f"\nMark as bad if risk >= {t}")
    print(classification_report(y_test, pred, zero_division=0))