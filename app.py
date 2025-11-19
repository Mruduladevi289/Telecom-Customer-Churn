import os
import warnings
import pickle
import pandas as pd
import logging
from log_code import Logger
log_obj = Logger()
logger = log_obj.get_logs('app')
from flask import Flask, render_template, request, url_for
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

# basic diagnostics: ensure no local file shadows flask.request
proj_root = os.path.dirname(__file__)
if os.path.exists(os.path.join(proj_root, "request.py")):
    raise RuntimeError("Rename or remove local request.py which shadows flask.request")

app = Flask(__name__)

# model assets
MODEL_PATH = os.path.join("output", "Gradient.pkl")
SCALER_PATH = os.path.join("output", "scaler.pkl")

# load model & scaler (guard with helpful error)
try:
    model = pickle.load(open(MODEL_PATH, "rb"))
except Exception as e:
    raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {e}")

try:
    scaler = pickle.load(open(SCALER_PATH, "rb"))
except Exception:
    scaler = None  # allow app to run even if scaler missing

model_features = list(getattr(model, "feature_names_in_", []))

# preprocessing helpers
nominal_cols = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies',
    'PaperlessBilling', 'PaymentMethod'
]
contract_order = [['Month-to-month', 'One year', 'Two year']]
sim_map = {'Jio': 0, 'Airtel': 1, 'Vi': 2, 'BSNL': 3}
ordinal_encoder = OrdinalEncoder(categories=contract_order, handle_unknown='use_encoded_value', unknown_value=-1)

def preprocess_input(form_dict):
    df = pd.DataFrame([form_dict])
    # coerce numeric fields
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='ignore')
    # map sim
    if 'sim' in df.columns:
        df['sim'] = df['sim'].map(sim_map).fillna(0)
    # Contract -> ordinal
    if 'Contract' in df.columns:
        try:
            df['Contract'] = ordinal_encoder.transform(df[['Contract']])
        except Exception:
            df['Contract'] = df['Contract'].apply(lambda x: -1)
    # dummies for nominal cols present
    df = pd.get_dummies(df, columns=[col for col in nominal_cols if col in df.columns], drop_first=False)
    # prepare scaled columns
    df['MonthlyCharges_qt_outl'] = df.get('MonthlyCharges', df.get('MonthlyCharges_qt_outl', 0))
    df['TotalCharges_qt_outl'] = df.get('TotalCharges', df.get('TotalCharges_qt_outl', 0))
    scale_cols = ['MonthlyCharges_qt_outl', 'TotalCharges_qt_outl']
    for c in scale_cols:
        if c not in df.columns:
            df[c] = 0.0
    df[scale_cols] = df[scale_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    # apply scaler if available
    if scaler is not None:
        try:
            df[scale_cols] = scaler.transform(df[scale_cols])
        except Exception:
            pass
    # ensure model features exist
    for col in model_features:
        if col not in df.columns:
            df[col] = 0
    if model_features:
        df_final = df.reindex(columns=model_features, fill_value=0)
    else:
        df_final = df.copy()
    return df_final
@app.route('/test', methods=['GET', 'POST'])
def test():
    if request.method == 'POST':
        return "POST request received!"
    return "GET request working fine!"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/developer')
def developer():
    return render_template('developer.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        form_data = request.form.to_dict()
        logger.info(form_data)
        if not form_data:
            raise ValueError("No form data received; ensure the form method is POST and fields have name attributes.")
        X = preprocess_input(form_data)
        if X.shape[1] == 0:
            raise ValueError("No features available after preprocessing.")
        pred = model.predict(X)[0]
        prob = None
        if hasattr(model, "predict_proba"):
            try:
                prob = float(model.predict_proba(X)[0][1])
            except Exception:
                prob = None
        if pred == 1:
            text = f"Customer likely to CHURN (prob={prob:.2f})" if prob is not None else "Customer likely to CHURN"
        else:
            text = f"Customer likely to STAY (prob={prob:.2f})" if prob is not None else "Customer likely to STAY"
        return render_template('result.html', prediction_text=text)
    except Exception as e:
        return render_template('result.html', prediction_text=f"Error in prediction: {e}")

if __name__ == "__main__":
    app.run(debug=True)
