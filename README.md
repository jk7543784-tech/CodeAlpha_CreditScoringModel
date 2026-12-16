# Credit Scoring Model Using Machine Learning

## Project Description
This project uses Machine Learning to predict the credit risk of loan applicants. It analyzes financial and personal information to classify applicants into two categories: Good Credit Risk and Bad Credit Risk.

## Objective
The main objective is to develop a Machine Learning model that helps understand and predict the credit risk of loan applicants using historical credit data.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Dataset
- Dataset: German Credit Dataset
- Total Records: 1,000
- Input Features: 9
- Target Column: Risk
- Good = Good Credit Risk
- Bad = Bad Credit Risk

## Machine Learning Algorithm
**Balanced Logistic Regression**

The model uses a Machine Learning pipeline containing:
- SimpleImputer to handle missing values.
- StandardScaler to scale numerical features.
- OneHotEncoder to convert categorical features into numerical form.
- Logistic Regression with balanced class weights.

## Model Performance

The dataset was divided into:
- 80% Training Data
- 20% Testing Data

**Model Accuracy: 64.5%**

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Bad Credit Risk | 0.44 | 0.62 | 0.51 |
| Good Credit Risk | 0.80 | 0.66 | 0.72 |

### Confusion Matrix

```text
[[37 23]
 [48 92]]
```

## Project Files

- `train.py` – Loads the dataset, trains and evaluates the model.
- `predict.py` – Takes applicant information and predicts credit risk.
- `credit_model.pkl` – Saved trained Machine Learning model.
- `dataset/german_credit_data.csv` – Dataset used for training and testing.
- `requirements.txt` – Required Python libraries.

## How to Run the Project

### Install Dependencies

```powershell
pip install -r requirements.txt
```

### Train the Model

```powershell
python train.py
```

### Make a Prediction

```powershell
python predict.py
```

### Can be used both for train and predictoin
```powershell
python features.py
python features_v2.py
```

## Limitations
- The dataset contains only 1,000 records.
- The model does not identify every bad credit-risk applicant correctly.
- Its predictions should not be used as the only basis for real financial or loan decisions.
- The project is developed for educational purposes.

## Conclusion
This project demonstrates how Machine Learning can be used to analyze credit information and predict the credit risk of loan applicants. The Balanced Logistic Regression model achieved 64.5% accuracy on the test dataset.
