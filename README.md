# ❤️ Heart Disease Predictor ✨

An interactive **Streamlit** web application for predicting the presence of heart disease using **9 machine learning models** on both single patient records and bulk CSV uploads, accompanied by data preprocessing, exploratory analysis, and model training workflows.

## 🚀 Live Demo & Deployment

The interactive web application is deployed on Streamlit Community Cloud:

- **Live App:** [Heart Disease Predictor App](https://heart-disease-yousra.streamlit.app/)

### App Features
- **Single-Patient Prediction (`Predict`):** Enter the 11 clinical features interactively for instant cardiovascular risk assessment.
- **Batch Prediction (`Bulk Predict`):** Upload a CSV file adhering to the 11-feature schema (with `NaN`/missing value validation) to score multiple records at once.
- **Model Information:** View model details, feature encodings, and evaluation context.

*Developed by **Eng. Yousra Elmaandy**.*

## 📋 Table of Contents 🧭

* [Overview](#-overview)
* [Features](#-features)
* [Dataset & Preprocessing](#-dataset--preprocessing)
* [Model Evaluation & Selection Summary](#-model-evaluation--selection-summary)
* [How the Application Works Internally](#-how-the-application-works-internally)
* [Project Structure](#-project-structure)
* [Installation & Usage](#-installation--usage)
* [Input Feature Conventions](#-input-feature-conventions)
* [Notes & Disclaimer](#-notes--disclaimer)

## 🔍 Overview 📌

This project provides an end-to-end workflow for cardiovascular risk prediction:

1. **Data Exploration, Cleaning & Training (`Heart_Disease_Prediction_Data_Preprocessing_&Data_Visualizatio&Model_Training.ipynb`):** 🧹 Performs dataset inspection, categorical encoding, missing/invalid value imputation (`KNNImputer`), correlation and interactive Plotly visualizations, and training/evaluation across multiple classifiers.
2. **Interactive Web Application (`app.py`):** 💻 Offers a clean three-tab Streamlit interface (`Predict`, `Bulk Predict`, and `Model Information`) to generate predictions from pre-trained pickled models.

## ✨ Features 🌟

* **🩺 Single Patient Prediction (`Predict` tab):** Enter clinical features via interactive inputs and view prediction results (`No heart disease detected.` vs. `Heart disease detected.`) across all 9 models.
* **📂 Bulk CSV Prediction (`Bulk Predict` tab):** Upload a `.csv` file with the required 11 features, validate columns and missing values, preview all model predictions side by side, and download results as `predictions.csv`.
* **📊 Model Comparison (`Model Information` tab):** Displays an interactive Plotly bar chart comparing model accuracy scores.
* **⚡ Cached Model Loading:** Uses `@st.cache_resource` to load trained models once per session for responsive inference.

## 🧪 Dataset & Preprocessing 🧬

The primary training dataset (`heart.csv`) contains **918 records** 📋 and **12 columns** (11 input features + `HeartDisease` target, with `0` duplicate rows and `0` initial `NaN` entries).

Key preprocessing steps performed in the training notebook:

* **🔢 Categorical Integer Encoding:** Mapped categorical text columns (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`) using unique value ordering (`0` to `n - 1`):
  * `Sex`: `M -> 0`, `F -> 1`
  * `ChestPainType`: `ATA -> 0`, `NAP -> 1`, `ASY -> 2`, `TA -> 3`
  * `RestingECG`: `Normal -> 0`, `ST -> 1`, `LVH -> 2`
  * `ExerciseAngina`: `N -> 0`, `Y -> 1`
  * `ST_Slope`: `Up -> 0`, `Flat -> 1`, `Down -> 2`
* **🩹 Invalid Zero Imputation:** Replaced invalid `0` values in `Cholesterol` (172 zero entries) and `RestingBP` (row index `449` with `0.0`) with `np.nan`, then imputed values using `KNNImputer(n_neighbors=3)`.
* **🧱 Data Type Casting:** Cast all columns except `Oldpeak` (which remains `float64`) to `int32`.
* **✂️ Train/Test Split:** Stratified `80% / 20%` split (`test_size=0.2, random_state=42, stratify=y`), producing `184` test samples (`82` class `0` and `102` class `1`).

## 📈 Model Evaluation & Selection Summary 🏆

Below is a summary of the 9 classifiers evaluated in the project (combining test results reported in the notebook and the comparison chart in `app.py`):

| Model | Key Metric / Reported Score | Notes |
| ----- | ----- | ----- |
| **🌳 Decision Trees** | `80.98%` (`0.80978` accuracy) | Tuned with `GridSearchCV` (`class_weight='balanced'`, `cv=5`) |
| **📐 Support Vector Machine** | `84.22%` (`0.84229` weighted F1) | Best kernel found: `linear` |
| **🌲 Random Forest** | `84.23%` (in `app.py` chart) / `87.50%` (`0.875` in notebook cell) | Tuned with `GridSearchCV` |
| **⚡ LightGBM** | `84.78%` accuracy | `n_estimators=150, learning_rate=0.05` |
| **📉 Logistic Regression** | `85.86%` (`0.85870` in `app.py` / notebook) | Best solver in notebook search: `newton-cholesky` |
| **🚀 XGBoost** | `86.96%` accuracy (`0.87` macro/weighted F1) | Precision: `0.85` (0) / `0.89` (1), Recall: `0.87` both |
| **🌊 Gradient Boosting** | `86.96%` accuracy (`0.87` macro/weighted F1) | Precision: `0.85` (0) / `0.88` (1), Recall: `0.85` (0) / `0.88` (1) |
| **🐱 CatBoost** | `86.96%` accuracy (`0.87` macro/weighted F1) | Precision: `0.84` (0) / `0.90` (1), Recall: `0.88` (0) / `0.86` (1) |
| **🗳️ Voting Classifier** | `86.96%` accuracy (`0.87` macro/weighted F1) | Soft voting ensemble combining Logistic Regression, XGBoost, and Gradient Boosting |

**🏅 Selection Takeaway:** Ensemble and boosting models (`XGBoost`, `Gradient Boosting`, `CatBoost`, and the soft `Voting Classifier`) achieve the strongest balanced performance at **`86.96%` accuracy** on the 184-sample test set.

## ⚙️ How the Application Works Internally 🔧

1. **📦 Startup & Model Loading (`load_models()`):** Loads the 9 pickled model files (`tree.pkl`, `LogisticRegression.pkl`, `RandomForest.pkl`, `SVM.pkl`, `XGBoost.pkl`, `GradientBoosting.pkl`, `LightGBM.pkl`, `CatBoost.pkl`, and `VotingClassifier.pkl`) via `pickle.load` inside `@st.cache_resource`.
2. **🧩 Input Encoding & Alignment (`prepare_for_model()`):**
   * In **Tab 1 (`Predict`)**, UI selections are converted into numerical codes matching the training encoding and assembled into a single-row DataFrame.
   * In **Tab 2 (`Bulk Predict`)**, uploaded CSV files are checked for the presence of all 11 `expected_columns` and the absence of `NaN` values.
   * `prepare_for_model()` selects and orders columns strictly according to `expected_columns` before calling `.predict()`.
3. **🎯 Prediction & Output Generation:**
   * Single-patient mode loops over all 9 models and prints a binary outcome message per model.
   * Bulk mode appends a `Prediction <Model>` column (with `Prediction LR` for Logistic Regression) for each model and renders an HTML download link for `predictions.csv`.

## 📁 Project Structure 🗂️

```text
.
├── app.py                                                                              # Streamlit web application
├── heart.csv                                                                           # Source dataset (918 rows, 12 columns)
├── heart_disease_patients.csv                                                          # Sample patient input CSV for bulk testing (10 rows, 11 features)
├── Heart_Disease_Prediction_Data_Preprocessing_&Data_Visualizatio&Model_Training.ipynb   # Preprocessing, EDA, and model training notebook
├── tree.pkl                                                                            # Pickled Decision Tree model (required by app.py)
├── LogisticRegression.pkl                                                              # Pickled Logistic Regression model (required by app.py)
├── RandomForest.pkl                                                                    # Pickled Random Forest model (required by app.py)
├── SVM.pkl                                                                             # Pickled Support Vector Machine model (required by app.py)
├── XGBoost.pkl                                                                         # Pickled XGBoost model (required by app.py)
├── GradientBoosting.pkl                                                                # Pickled Gradient Boosting model (required by app.py)
├── LightGBM.pkl                                                                        # Pickled LightGBM model (required by app.py)
├── CatBoost.pkl                                                                        # Pickled CatBoost model (required by app.py)
└── VotingClassifier.pkl                                                                # Pickled Voting Classifier model (required by app.py)
```

> **💡 Note:** Ensure all `.pkl` files referenced in `app.py` are present in the working directory when running the app.

## 🚀 Installation & Usage 🛠️

### 1. Install Dependencies 📥

Make sure you have Python installed along with the required packages (`streamlit`, `pandas`, `numpy`, `plotly`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`):

```bash
pip install streamlit pandas numpy plotly scikit-learn xgboost lightgbm catboost
```

### 2. Run the Streamlit App ▶️

```bash
streamlit run app.py
```

## 📌 Input Feature Conventions 📝

When using **Bulk Predict** (`heart_disease_patients.csv` follows this format), provide the exact **11 features** in order with no `NaN` values:

| Feature | Type / Values | Description |
| ----- | ----- | ----- |
| `Age` | Numeric (years) | Patient age in years |
| `Sex` | `0`: Male, `1`: Female | Patient sex |
| `ChestPainType` | `0`: ATA, `1`: NAP, `2`: ASY, `3`: TA | Chest pain type (`Atypical Angina`, `Non-Anginal Pain`, `Asymptomatic`, `Typical Angina`) |
| `RestingBP` | Numeric (mm Hg) | Resting blood pressure |
| `Cholesterol` | Numeric (mm/dl) | Serum cholesterol |
| `FastingBS` | `0` or `1` | `1` if fasting blood sugar `> 120 mg/dl`, `0` otherwise |
| `RestingECG` | `0`: Normal, `1`: ST, `2`: LVH | Resting electrocardiogram results |
| `MaxHR` | Numeric (`60`–`202`) | Maximum heart rate achieved |
| `ExerciseAngina` | `0`: No, `1`: Yes | Exercise-induced angina |
| `Oldpeak` | Float | ST depression induced by exercise relative to rest |
| `ST_Slope` | `0`: Up, `1`: Flat, `2`: Down | Slope of the peak exercise ST segment (`Upsloping`, `Flat`, `Downsloping`) |

## ⚠️ Notes & Disclaimer 🛡️

* **🎓 Educational & Research Use Only:** This application is built for demonstration, learning, and academic/portfolio purposes and is **not** a substitute for professional medical advice, diagnosis, or treatment.
* **🔎 Model & Score Consistency:** A couple of notebook cells saved models under slightly different filenames (`DecisionTree.pkl`, `LogisticR.pkl`) or showed a higher Random Forest score (`87.50%`) than the static comparison array in `app.py` (`84.23%`); verify your final `.pkl` artifacts and metrics if updating the app or repository.
