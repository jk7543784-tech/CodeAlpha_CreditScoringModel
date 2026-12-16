import joblib
import pandas as pd

model = joblib.load("credit_model.pkl")

# read the exact category names the model was trained on
preprocessor = model.named_steps["preprocessor"]
columns = preprocessor.transformers_[1][2]
encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
allowed = dict(zip(columns, encoder.categories_))

def ask_choice(column):
    options = {str(v).lower(): v for v in allowed[column]}
    while True:
        text = input(f"{column} ({'/'.join(options)}): ").strip().lower()
        if text in options:
            return options[text]
        print("Please type one of the options shown.")


def ask_number(label):
    while True:
        try:
            value = float(input(f"{label}: "))
            if value > 0:
                return value
        except ValueError:
            pass
        print("Please enter a positive number.")


print("Enter applicant details:")
applicant = {"Age": ask_number("Age")}
for column in ["Sex", "Job", "Housing", "Saving accounts", "Checking account"]:
    applicant[column] = ask_choice(column)
applicant["Credit amount"] = ask_number("Credit amount")
applicant["Duration"] = ask_number("Loan duration in months")
applicant["Purpose"] = ask_choice("Purpose")

proba = model.predict_proba(pd.DataFrame([applicant]))[0]
risk = proba[list(model.classes_).index("bad")]
print("\nPrediction:", "Bad Credit Risk" if risk >= 0.4 else "Good Credit Risk")
print(f"Estimated risk score: {risk:.0%}")