# Heart Disease Predictor

A machine learning web application built with **Streamlit** and deployed on **Streamlit Cloud** to assist in early heart disease risk assessment using **11 clinical and demographic features**.

🔗 **Live App:** [https://heart-disease-yousra.streamlit.app/](https://heart-disease-yousra.streamlit.app/)

## Overview

The application integrates four trained classification models:
- **Decision Trees** (`tree.pkl`)
- **Logistic Regression** (`LogisticRegression.pkl`)
- **Random Forest** (`RandomForest.pkl`)
- **Support Vector Machine** (`SVM.pkl`)

## App Features

- **Predict (Single Patient):** Enter 11 clinical features interactively and get predictions across all four machine learning models.
- **Bulk Predict (CSV Upload):** Upload a CSV file containing patient records to generate predictions across all models and download the results as a CSV file.
- **Model Information:** View a visual bar chart comparing the accuracy scores of the models.

## Input Features (11 Features)

1. `Age`: Age of the patient (years)
2. `Sex`: Sex (`0`: Male, `1`: Female)
3. `ChestPainType`: Chest pain type (`0`: Atypical Angina, `1`: Non-Anginal Pain, `2`: Asymptomatic, `3`: Typical Angina)
4. `RestingBP`: Resting blood pressure (mm Hg)
5. `Cholesterol`: Serum cholesterol (mm/dl)
6. `FastingBS`: Fasting blood sugar (`1` if `> 120 mg/dl`, `0` otherwise)
7. `RestingECG`: Resting ECG results (`0`: Normal, `1`: ST-T Wave Abnormality, `2`: Left Ventricular Hypertrophy)
8. `MaxHR`: Maximum heart rate achieved
9. `ExerciseAngina`: Exercise-induced angina (`1`: Yes, `0`: No)
10. `Oldpeak`: ST depression value
11. `ST_Slope`: Slope of peak exercise ST segment (`0`: Upsloping, `1`: Flat, `2`: Downsloping)

## Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the Streamlit app:

```bash
streamlit run app.py
```
