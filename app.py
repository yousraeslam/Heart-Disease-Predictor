import base64
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def get_binary_file_downloader_html(df):
  csv = df.to_csv(index=False)
  b64 = base64.b64encode(csv.encode()).decode()
  href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Predictions CSV</a>'
  return href


@st.cache_resource
def load_models():
  loaded_models = {}
  model_files = {
      'Decision Trees': 'tree.pkl',
      'Logistic Regression': 'LogisticRegression.pkl',
      'Random Forest': 'RandomForest.pkl',
      'Support Vector Machine': 'SVM.pkl',
      'XGBoost': 'XGBoost.pkl',
      'Gradient Boosting': 'GradientBoosting.pkl',
      'LightGBM': 'LightGBM.pkl',
      'CatBoost': 'CatBoost.pkl',
      'Voting Classifier': 'VotingClassifier.pkl',
  }
  for name, filename in model_files.items():
    with open(filename, 'rb') as f:
      loaded_models[name] = pickle.load(f)

  return loaded_models


models_dict = load_models()
algonames = [
    'Decision Trees',
    'Logistic Regression',
    'Random Forest',
    'Support Vector Machine',
    'XGBoost',
    'Gradient Boosting',
    'LightGBM',
    'CatBoost',
    'Voting Classifier',
]

expected_columns = [
    'Age',
    'Sex',
    'ChestPainType',
    'RestingBP',
    'Cholesterol',
    'FastingBS',
    'RestingECG',
    'MaxHR',
    'ExerciseAngina',
    'Oldpeak',
    'ST_Slope',
]


def prepare_for_model(df: pd.DataFrame) -> pd.DataFrame:
  return df[expected_columns].copy()


st.title('Heart Disease Predictor')
tab1, tab2, tab3 = st.tabs(['Predict', 'Bulk Predict', 'Model Information'])

with tab1:
  age = st.number_input('Age (years)', min_value=0, max_value=150)
  sex = st.selectbox('Sex', ['Male', 'Female'])
  chest_pain = st.selectbox(
      'Chest Pain Type', [
          'Typical Angina',
          'Atypical Angina',
          'Non-Anginal Pain',
          'Asymptomatic',
      ]
  )
  resting_bp = st.number_input(
      'Resting Blood Pressure (mm Hg)', min_value=0, max_value=300
  )
  cholesterol = st.number_input('Serum Cholesterol (mm/dl)', min_value=0)
  fasting_bs = st.selectbox(
      'Fasting Blood Sugar', ['<= 120 mg/dl', '> 120 mg/dl']
  )
  resting_ecg = st.selectbox(
      'Resting ECG Results',
      ['Normal', 'ST-T Wave Abnormality', 'Left Ventricular Hypertrophy'],
  )
  max_hr = st.number_input(
      'Maximum Heart Rate Achieved', min_value=60, max_value=202
  )
  exercise_angina = st.selectbox('Exercise-Induced Angina', ['Yes', 'No'])
  oldpeak = st.number_input(
      'Oldpeak (ST Depression)', min_value=0.0, max_value=10.0
  )
  st_slope = st.selectbox(
      'Slope of Peak Exercise ST Segment', ['Upsloping', 'Flat', 'Downsloping']
  )

  sex = 0 if sex == 'Male' else 1
  chest_pain = [
      'Atypical Angina',
      'Non-Anginal Pain',
      'Asymptomatic',
      'Typical Angina',
  ].index(chest_pain)
  fasting_bs = 1 if fasting_bs == '> 120 mg/dl' else 0
  resting_ecg = [
      'Normal',
      'ST-T Wave Abnormality',
      'Left Ventricular Hypertrophy',
  ].index(resting_ecg)
  exercise_angina = 1 if exercise_angina == 'Yes' else 0
  st_slope = ['Upsloping', 'Flat', 'Downsloping'].index(st_slope)

  input_data = pd.DataFrame({
      'Age': [age],
      'Sex': [sex],
      'ChestPainType': [chest_pain],
      'RestingBP': [resting_bp],
      'Cholesterol': [cholesterol],
      'FastingBS': [fasting_bs],
      'RestingECG': [resting_ecg],
      'MaxHR': [max_hr],
      'ExerciseAngina': [exercise_angina],
      'Oldpeak': [oldpeak],
      'ST_Slope': [st_slope],
  })

  def predict_heart_disease(data):
    predictions = []
    prepared_data = prepare_for_model(data)
    for algo in algonames:
      model = models_dict[algo]
      prediction = model.predict(prepared_data)
      predictions.append(int(prediction[0]))
    return predictions

  if st.button('Submit'):
    st.subheader('Results....')
    st.markdown('-----------------------------------')

    result = predict_heart_disease(input_data)

    for i in range(len(result)):
      st.subheader(algonames[i])
      if result[i] == 0:
        st.write('No heart disease detected.')
      else:
        st.write('Heart disease detected.')
      st.markdown('-----------------------------------')

with tab2:
  st.title('Upload CSV File')
  st.subheader('Instructions to note before uploading the file:')
  st.info("""
1. No NaN values allowed.
2. Total 11 features in this order ('Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope').

3. Check the spellings of the feature names.
4. Feature values conventions:

- Age: age of the patient [years] 
- Sex: sex of the patient [0: Male, 1: Female] 
- ChestPainType: chest pain type [3: Typical Angina, 0: Atypical Angina, 1: Non-Anginal Pain, 2: Asymptomatic] 
- RestingBP: resting blood pressure [mm Hg] 
- Cholesterol: serum cholesterol [mm/dl] 
- FastingBS: fasting blood sugar [1: if FastingBS > 120 mg/dl, 0: otherwise] 
- RestingECG: resting electrocardiogram results [0: Normal, 1: having ST-T wave abnormality (T wave inversions and/or ST elevation or depression of > 0.05 mV), 2: showing probable or definite left ventricular hypertrophy by Estes' criteria] 
- MaxHR: maximum heart rate achieved [Numeric value between 60 and 202] 
- ExerciseAngina: exercise-induced angina [1: Yes, 0: No] 
- Oldpeak: oldpeak = ST [Numeric value measured in depression] 
- ST_Slope: the slope of the peak exercise ST segment [0: upsloping, 1: flat, 2: downsloping] 
    """)

  uploaded_file = st.file_uploader('Upload a CSV file', type=['csv'])

  if uploaded_file is not None:
    bulk_df = pd.read_csv(uploaded_file)

    if not set(expected_columns).issubset(bulk_df.columns):
      st.warning(
          'Please make sure the uploaded CSV file has the correct columns.'
      )
    elif bulk_df[expected_columns].isna().any().any():
      st.error(
          'NaN values detected in the uploaded file. Please remove missing'
          ' values and try again.'
      )
    else:
      output_df = bulk_df.copy()
      prepared_bulk = prepare_for_model(bulk_df)

      for algo in algonames:
        model = models_dict[algo]
        col_label = (
            'Prediction LR'
            if algo == 'Logistic Regression'
            else f'Prediction {algo}'
        )
        output_df[col_label] = model.predict(prepared_bulk).astype(int)

      st.subheader('Predictions:')
      st.write(output_df)

      st.markdown(
          get_binary_file_downloader_html(output_df), unsafe_allow_html=True
      )
  else:
    st.info('Upload a CSV file to get predictions.')

with tab3:
  data = {
      'Decision Trees': 80.97,
      'Support Vector Machine': 84.22,
      'Random Forest': 84.23,
      'LightGBM': 84.78,
      'Logistic Regression': 85.86,
      'XGBoost': 86.96,
      'Gradient Boosting': 86.96,
      'CatBoost': 86.96,
      'Voting Classifier': 86.96,
  }
  Models = list(data.keys())
  Accuracies = list(data.values())
  df = pd.DataFrame({'Models': Models, 'Accuracies': Accuracies})
  fig = px.bar(
      df,
      x='Models',
      y='Accuracies',
      text='Accuracies',
      category_orders={'Models': Models},
  )
  fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
  fig.update_layout(yaxis_range=[75, 90])
  st.plotly_chart(fig)


st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Alex+Brush&display=swap" rel="stylesheet">
    <div style="
        display: flex;
        justify-content: flex-end;
        margin-top: 20px;
    ">
        <span style="
            color: #f472b6;
            font-size: 18px;
            font-family: 'Alex Brush', cursive;
            letter-spacing: 0.5px;
        ">
            <span style="color: #f472b6;">
                By Eng. Yousra Elmaandy
            </span>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
