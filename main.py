"""
African NeuroHealth Intelligence — FastAPI Backend
Loads your trained .pkl models and serves predictions to the HTML frontend.
Deploy on Render (free tier) at: https://africanneurohealth-api-jhke.onrender.com
"""

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd
import numpy as np
import os
import logging
import re
import json
import uuid
import time
import hmac
import hashlib
import base64
import secrets
import smtplib
from email.message import EmailMessage
import urllib.request
import urllib.error
from urllib.parse import urlencode, urlparse
from datetime import date, datetime, timezone

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="African NeuroHealth Intelligence API",
    description="African NeuroHealth risk screening, ANHRL research data and secure researcher access",
    version="2.2.0"
)

# ── CORS — allow your Vercel site and HF space ──
# NOTE: "*" was removed. Per the CORS spec, a wildcard origin cannot be
# combined with allow_credentials=True — browsers will reject credentialed
# requests against a wildcard response. List every real origin explicitly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://african-neurohealth-dashboard.vercel.app",
        "https://ademideola-african-neurohealth.hf.space",
        "https://neuromatrixbiosystems.com",
        "https://www.neuromatrixbiosystems.com",
        "https://neurohealth.neuromatrixbiosystems.com",
        "http://localhost:3000",
        "http://localhost:5500",
        "http://localhost:8080",
    ],
    # Any other subdomain of neuromatrixbiosystems.com is allowed too
    allow_origin_regex=r"https://([a-z0-9-]+\.)?neuromatrixbiosystems\.com",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models once at startup ──
stroke_model = None
dementia_model = None
stroke_model_path = None
dementia_model_path = None


@app.on_event("startup")
def load_models():
    global stroke_model, dementia_model, stroke_model_path, dementia_model_path

    stroke_paths = [
        "stroke_REAL_model.pkl",
        "stroke_model.pkl",
        "stroke_pipeline.joblib",
    ]
    for path in stroke_paths:
        if os.path.exists(path):
            try:
                candidate = joblib.load(path)
                if not hasattr(candidate, "predict_proba"):
                    raise TypeError("Loaded stroke artifact does not expose predict_proba")
                stroke_model = candidate
                stroke_model_path = path
                logger.info("Stroke model loaded from %s", path)
                break
            except Exception as e:
                logger.error(f"Failed to load stroke model from {path}: {e}")

    dementia_paths = [
        "african_neurohealth_hgb.pkl",
        "best_model_HistGradientBoosting.pkl",
        "alzheimers_pipeline.joblib",
    ]
    for path in dementia_paths:
        if os.path.exists(path):
            try:
                candidate = joblib.load(path)
                if not hasattr(candidate, "predict_proba"):
                    raise TypeError("Loaded dementia artifact does not expose predict_proba")
                expected_features = [
                    'Age', 'Gender', 'EducationLevel', 'BMI', 'Smoking',
                    'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 'SleepQuality',
                    'FamilyHistoryAlzheimers', 'CardiovascularDisease', 'Diabetes', 'Depression',
                    'HeadInjury', 'Hypertension', 'SystolicBP', 'DiastolicBP',
                    'CholesterolTotal', 'CholesterolLDL', 'CholesterolHDL', 'CholesterolTriglycerides',
                    'MMSE', 'FunctionalAssessment', 'MemoryComplaints', 'BehavioralProblems', 'ADL',
                    'Confusion', 'Disorientation', 'PersonalityChanges',
                    'DifficultyCompletingTasks', 'Forgetfulness'
                ]
                actual_features = list(getattr(candidate, "feature_names_in_", []))
                if actual_features and actual_features != expected_features:
                    raise ValueError("Dementia model feature names/order do not match the 31-feature API contract")
                dementia_model = candidate
                dementia_model_path = path
                logger.info("Dementia model loaded from %s", path)
                break
            except Exception as e:
                logger.error(f"Failed to load dementia model from {path}: {e}")

    if not stroke_model:
        logger.error("Stroke model unavailable. /predict/stroke will return HTTP 503; no demo score is permitted.")
    if not dementia_model:
        logger.error("Dementia model unavailable. /predict/dementia will return HTTP 503; no demo score is permitted.")




# ── Health check ──
@app.get("/")
def root():
    return {
        "service": "African NeuroHealth Intelligence API",
        "status": "running",
        "stroke_model": "loaded" if stroke_model is not None else "unavailable",
        "stroke_model_file": stroke_model_path,
        "dementia_model": "loaded" if dementia_model is not None else "unavailable",
        "dementia_model_file": dementia_model_path,
        "prediction_mode": "trained_models_only",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health")
def health():
    return {"status": "ok", "models": {
        "stroke": stroke_model is not None,
        "dementia": dementia_model is not None,
        "stroke_model_file": stroke_model_path,
        "dementia_model_file": dementia_model_path,
        "prediction_mode": "trained_models_only"
    }}


# ════════════════════════════════════════════
#  STROKE PREDICTION
# ════════════════════════════════════════════

class StrokeInput(BaseModel):
    # Numeric
    age:               float
    avg_glucose_level: float = 100.0
    bmi:               float = 25.0
    stress_level:      float = 0.0
    ptsd:              float = 0.0
    depression_level:  float = 0.0
    diabetes_type:     float = 0.0
    sleep_hours:       float = 7.0
    height:            float = 170.0
    weight:            float = 70.0
    systolic_bp:       float = 120.0
    diastolic_bp:      float = 80.0
    # Categorical
    gender:            str   = "Male"
    ever_married:      str   = "No"
    work_type:         str   = "Private"
    Residence_type:    str   = "Urban"
    smoking_status:    str   = "Never smoked"
    blood_group:       str   = "O+"
    genotype:          str   = "AA"
    # Boolean
    hypertension:      int   = 0
    heart_disease:     int   = 0
    chronic_pain_None:          int = 1
    chronic_pain_Rheumatism:    int = 0
    chronic_pain_Osteoarthritis:int = 0
    chronic_pain_Others:        int = 0
    salt_intake_High:     int = 0
    salt_intake_Little:   int = 0
    salt_intake_Moderate: int = 0
    salt_intake_None:     int = 1
    hypertension_treatment_Drugs:  int = 0
    hypertension_treatment_Herbal: int = 0
    hypertension_treatment_None:   int = 1
    nutritional_lifestyle_Fast_Foods:          int = 0
    nutritional_lifestyle_Homemade_Food:       int = 0
    nutritional_lifestyle_Junk_Food:           int = 0
    nutritional_lifestyle_Local_Bukka:         int = 0
    noise_sources_Block_Industry:  int = 0
    noise_sources_Church:          int = 0
    noise_sources_Club_House:      int = 0
    noise_sources_Generator:       int = 0
    noise_sources_Grinding_Machine:int = 0
    noise_sources_Market:          int = 0
    noise_sources_Mosque:          int = 0
    noise_sources_None:            int = 1
    noise_sources_Welder:          int = 0
    # Location
    country:   Optional[str] = ""
    province:  Optional[str] = ""
    region:    Optional[str] = ""
    ethnicity: Optional[str] = ""


def safe_float(val, default=0.0):
    try:
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default


def build_stroke_df(data: StrokeInput) -> pd.DataFrame:
    """
    Build the exact DataFrame the stroke model expects.
    Columns/order here match model.feature_names_in_ exactly — do not add,
    remove, or reorder without re-checking feature_names_in_ on the .pkl.
    """
    expected = [
        'gender', 'age', 'hypertension', 'heart_disease', 'ever_married',
        'work_type', 'Residence_type', 'avg_glucose_level', 'bmi',
        'smoking_status', 'stress_level', 'ptsd', 'depression_level',
        'diabetes_type', 'sleep_hours',
        'chronic_pain_None', 'chronic_pain_Osteoarthritis',
        'chronic_pain_Others', 'chronic_pain_Rheumatism',
        'salt_intake_High', 'salt_intake_Little',
        'salt_intake_Moderate', 'salt_intake_None',
        'hypertension_treatment_Drugs', 'hypertension_treatment_Herbal',
        'hypertension_treatment_None',
        'nutritional_lifestyle_Fast Foods',
        'nutritional_lifestyle_Homemade Food',
        'nutritional_lifestyle_Junk Food',
        'nutritional_lifestyle_Local Bukka/Street Food',
        'noise_sources_Block-Industry', 'noise_sources_Church',
        'noise_sources_Club-House', 'noise_sources_Generator',
        'noise_sources_Grinding-Machine', 'noise_sources_Market',
        'noise_sources_Mosque', 'noise_sources_None', 'noise_sources_Welder'
    ]

    # Exact codes confirmed from the trained LabelEncoders (le.classes_) on the
    # real training CSV — not guesses. Do not change without re-verifying
    # against the training data.
    def encode(value, mapping, default_key):
        key = str(value).strip().lower().replace(' ', '_')
        return mapping.get(key, mapping[default_key])

    gender_map = {'female': 0, 'male': 1}
    ever_married_map = {'no': 0, 'yes': 1, 'married': 1, 'divorced': 1, 'widowed': 1, 'single': 0}
    # NOTE: the training data never contained a "Never_worked" case, so there
    # is no learned code for it. Mapping it to 'children' (both represent a
    # non-working population) as the closest available proxy.
    work_type_map = {
        'govt_job': 0, 'private': 1, 'self-employed': 2,
        'children': 3, 'child': 3, 'never_worked': 3,
    }
    residence_type_map = {'rural': 0, 'urban': 1}
    smoking_status_map = {
        'unknown': 0, 'formerly_smoked': 1, 'never_smoked': 2, 'smokes': 3,
    }

    d = data.dict()
    row = {
        'gender': encode(d.get('gender', 'Male'), gender_map, 'male'),
        'age': safe_float(d.get('age', 0)),
        'hypertension': int(d.get('hypertension', 0) or 0),
        'heart_disease': int(d.get('heart_disease', 0) or 0),
        'ever_married': encode(d.get('ever_married', 'No'), ever_married_map, 'no'),
        'work_type': encode(d.get('work_type', 'Private'), work_type_map, 'private'),
        'Residence_type': encode(d.get('Residence_type', 'Urban'), residence_type_map, 'urban'),
        'avg_glucose_level': safe_float(d.get('avg_glucose_level', 100)),
        'bmi': safe_float(d.get('bmi', 25)),
        'smoking_status': encode(d.get('smoking_status', 'Never smoked'), smoking_status_map, 'never_smoked'),
        'stress_level': safe_float(d.get('stress_level', 0)),
        'ptsd': safe_float(d.get('ptsd', 0)),
        'depression_level': safe_float(d.get('depression_level', 0)),
        'diabetes_type': safe_float(d.get('diabetes_type', 0)),
        'sleep_hours': safe_float(d.get('sleep_hours', 7)),
        'chronic_pain_None': d.get('chronic_pain_None', 1),
        'chronic_pain_Osteoarthritis': d.get('chronic_pain_Osteoarthritis', 0),
        'chronic_pain_Others': d.get('chronic_pain_Others', 0),
        'chronic_pain_Rheumatism': d.get('chronic_pain_Rheumatism', 0),
        'salt_intake_High': d.get('salt_intake_High', 0),
        'salt_intake_Little': d.get('salt_intake_Little', 0),
        'salt_intake_Moderate': d.get('salt_intake_Moderate', 0),
        'salt_intake_None': d.get('salt_intake_None', 1),
        'hypertension_treatment_Drugs': d.get('hypertension_treatment_Drugs', 0),
        'hypertension_treatment_Herbal': d.get('hypertension_treatment_Herbal', 0),
        'hypertension_treatment_None': d.get('hypertension_treatment_None', 1),
        'nutritional_lifestyle_Fast Foods': d.get('nutritional_lifestyle_Fast_Foods', 0),
        'nutritional_lifestyle_Homemade Food': d.get('nutritional_lifestyle_Homemade_Food', 0),
        'nutritional_lifestyle_Junk Food': d.get('nutritional_lifestyle_Junk_Food', 0),
        'nutritional_lifestyle_Local Bukka/Street Food': d.get('nutritional_lifestyle_Local_Bukka', 0),
        'noise_sources_Block-Industry': d.get('noise_sources_Block_Industry', 0),
        'noise_sources_Church': d.get('noise_sources_Church', 0),
        'noise_sources_Club-House': d.get('noise_sources_Club_House', 0),
        'noise_sources_Generator': d.get('noise_sources_Generator', 0),
        'noise_sources_Grinding-Machine': d.get('noise_sources_Grinding_Machine', 0),
        'noise_sources_Market': d.get('noise_sources_Market', 0),
        'noise_sources_Mosque': d.get('noise_sources_Mosque', 0),
        'noise_sources_None': d.get('noise_sources_None', 1),
        'noise_sources_Welder': d.get('noise_sources_Welder', 0),
    }
    return pd.DataFrame([row])[expected]


@app.post("/predict/stroke")
def predict_stroke(data: StrokeInput):
    try:
        df = build_stroke_df(data)

        if stroke_model is None:
            raise HTTPException(status_code=503, detail="The trained stroke model is unavailable. No risk estimate was generated.")
        model = stroke_model.get('model') if isinstance(stroke_model, dict) else stroke_model
        if not hasattr(model, "predict_proba"):
            raise HTTPException(status_code=503, detail="The trained stroke model cannot produce class probabilities.")
        proba = model.predict_proba(df)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 not in classes:
            raise HTTPException(status_code=503, detail="The trained stroke model does not contain the expected positive class.")
        risk_score = float(proba[classes.index(1)])

        risk_pct   = round(risk_score * 100, 1)
        risk_level = "HIGH" if risk_score > 0.65 else "MEDIUM" if risk_score > 0.30 else "LOW"

        factors = _stroke_risk_factors(data)
        recos   = _stroke_recommendations(data, risk_level)

        return {
            "risk_score":  risk_score,
            "risk_pct":    risk_pct,
            "risk_level":  risk_level,
            "risk_factors": factors,
            "recommendations": recos,
            "model_used": "trained",
            "model_file": stroke_model_path,
            "timestamp":   datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Stroke prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _stroke_risk_factors(d: StrokeInput) -> list:
    f = []
    if d.age > 60:            f.append("Age above 60 years")
    if d.hypertension:        f.append("Hypertension")
    if d.heart_disease:       f.append("Heart disease")
    if d.avg_glucose_level > 200: f.append(f"High blood glucose ({d.avg_glucose_level} mg/dL)")
    if d.systolic_bp > 140:   f.append(f"Elevated systolic BP ({d.systolic_bp} mmHg)")
    if d.smoking_status == "Smokes": f.append("Current smoker")
    if d.bmi > 30:            f.append(f"Obesity (BMI {d.bmi:.1f})")
    if d.stress_level >= 2:   f.append("High stress level")
    if d.ptsd:                f.append("PTSD")
    if d.salt_intake_High:    f.append("High salt intake")
    return f if f else ["No major risk factors identified"]


def _stroke_recommendations(d: StrokeInput, level: str) -> list:
    r = []
    if d.hypertension:        r.append("Strict BP control — target <130/80 mmHg")
    if d.smoking_status == "Smokes": r.append("Smoking cessation programme")
    if d.bmi > 30:            r.append("Weight management — target BMI <25")
    if d.avg_glucose_level > 126: r.append("HbA1c monitoring and glycaemic control")
    r.append("Mediterranean-style diet — vegetables, fish, olive oil, low salt")
    r.append("At least 150 min moderate physical activity per week")
    r.append("Annual neurological health check-up")
    if level == "HIGH": r.append("Immediate consultation with a physician or neurologist")
    return r


# ════════════════════════════════════════════
#  DEMENTIA PREDICTION
# ════════════════════════════════════════════

class DementiaInput(BaseModel):
    # Numeric (exact names from prepare_alzheimers_input_numeric)
    Age:                     float
    BMI:                     float = 25.0
    EducationLevel:          float = 12.0
    AlcoholConsumption:      float = 0.0
    PhysicalActivity:        float = 3.0
    DietQuality:              float = 5.0
    SleepQuality:            float = 6.0
    SystolicBP:              float = 120.0
    DiastolicBP:              float = 80.0
    CholesterolTotal: Optional[float] = None
    CholesterolLDL: Optional[float] = None
    CholesterolHDL: Optional[float] = None
    CholesterolTriglycerides: Optional[float] = None
    FunctionalAssessment:    float = 8.0
    ADL:                     float = 8.0
    HeadInjury:              float = 0.0
    MMSE:                    float = 27.0
    Height:                  float = 170.0
    Weight:                  float = 70.0
    PollutionScore:          float = 20.0
    Ethnicity:               float = 0.0
    Country:                 float = 0.0
    Province_Option:         float = 0.0
    MemoryScore:             float = 0.0
    CustomStressScore:       float = 0.0
    # Categorical
    Gender:                  str = "Male"
    Smoking:                 str = "No"
    FamilyHistoryAlzheimers: str = "No"
    CardiovascularDisease:   str = "No"
    Diabetes:                str = "No"
    Depression:              str = "No"
    Hypertension:            str = "No"
    BehavioralProblems:      str = "No"
    Genotype:                str = "AA"
    BloodGroup:              str = "O+"
    # Boolean
    Confusion:                  int = 0
    Disorientation:             int = 0
    PersonalityChanges:         int = 0
    DifficultyCompletingTasks:  int = 0
    Forgetfulness:              int = 0
    MemoryComplaints:           int = 0
    PollutionCategoryLow:       int = 1
    PollutionCategoryModerate:  int = 0
    PollutionCategoryHigh:      int = 0
    # Extra
    country_name:  Optional[str] = ""
    province_name: Optional[str] = ""
    region_name:   Optional[str] = ""
    ethnicity_name:Optional[str] = ""


def build_dementia_df(data: DementiaInput) -> pd.DataFrame:
    """
    Build the exact DataFrame the dementia model expects.
    Columns/order here match model.feature_names_in_ exactly — do not add,
    remove, or reorder without re-checking feature_names_in_ on the .pkl.
    """
    expected = [
        'Age', 'Gender', 'EducationLevel', 'BMI', 'Smoking',
        'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 'SleepQuality',
        'FamilyHistoryAlzheimers', 'CardiovascularDisease', 'Diabetes', 'Depression',
        'HeadInjury', 'Hypertension', 'SystolicBP', 'DiastolicBP',
        'CholesterolTotal', 'CholesterolLDL', 'CholesterolHDL', 'CholesterolTriglycerides',
        'MMSE', 'FunctionalAssessment', 'MemoryComplaints', 'BehavioralProblems', 'ADL',
        'Confusion', 'Disorientation', 'PersonalityChanges',
        'DifficultyCompletingTasks', 'Forgetfulness'
    ]

    numeric_cols = [
        'Age', 'BMI', 'EducationLevel', 'AlcoholConsumption',
        'PhysicalActivity', 'DietQuality', 'SleepQuality',
        'SystolicBP', 'DiastolicBP', 'CholesterolTotal',
        'CholesterolLDL', 'CholesterolHDL', 'CholesterolTriglycerides',
        'FunctionalAssessment', 'ADL', 'MMSE'
    ]
    # These read as Yes/No or Male/Female in the UI, but — same pattern as
    # stroke's gender/ever_married — the model expects them pre-encoded 0/1,
    # not as strings, since they were label-encoded (not one-hot) at training time.
    binary_cols = [
        'Gender', 'FamilyHistoryAlzheimers', 'CardiovascularDisease',
        'Diabetes', 'Depression', 'Hypertension', 'BehavioralProblems'
    ]
    boolean_cols = [
        'Confusion', 'Disorientation', 'PersonalityChanges',
        'DifficultyCompletingTasks', 'Forgetfulness', 'MemoryComplaints'
    ]

    def to_binary(v):
        s = str(v).strip().lower()
        return 1 if s in ('yes', 'male', 'true', '1') else 0

    d = data.dict()
    row = {}
    for col in numeric_cols:
        value = d.get(col)
        if col in {"CholesterolTotal", "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides"}:
            if value is None or (isinstance(value, str) and not value.strip()):
                row[col] = np.nan
            else:
                try:
                    row[col] = float(value)
                except (TypeError, ValueError):
                    raise HTTPException(status_code=422, detail=f"{col} must be a numeric laboratory value or left blank.")
        else:
            row[col] = safe_float(value, 0.0)
    for col in binary_cols:
        row[col] = to_binary(d.get(col, "No"))
    for col in boolean_cols:
        row[col] = int(d.get(col, 0) or 0)

    # Smoking: the model was trained on a BINARY smoking feature (only 2
    # unique values seen), but the UI collects 3 levels (never/formerly/
    # smokes). Collapsing: treat any smoking history (past or present) as 1.
    # If you'd rather only count *current* smokers as 1, change the check to
    # `== 'smokes'` only.
    smoking_raw = str(d.get('Smoking', 'No') or 'No').strip().lower()
    row['Smoking'] = 1 if smoking_raw in ('smokes', 'formerly smoked', 'formerly_smoked', 'yes', '1') else 0

    # HeadInjury: the model was trained on a BINARY head-injury feature, but
    # the UI collects a type (None/Accident/Violence) or a count. Collapsing
    # to Yes/No — any recorded injury type/count > 0 becomes 1.
    head_raw = d.get('HeadInjury', 0)
    try:
        row['HeadInjury'] = 1 if float(head_raw) > 0 else 0
    except (ValueError, TypeError):
        row['HeadInjury'] = 0 if str(head_raw).strip().lower() in ('none', 'no', '') else 1

    return pd.DataFrame([row])[expected]


@app.post("/predict/dementia")
def predict_dementia(data: DementiaInput):
    try:
        df = build_dementia_df(data)

        if dementia_model is None:
            raise HTTPException(status_code=503, detail="The trained dementia risk model is unavailable. No risk estimate was generated.")
        model = dementia_model.get('model') if isinstance(dementia_model, dict) else dementia_model
        if not hasattr(model, "predict_proba"):
            raise HTTPException(status_code=503, detail="The trained dementia model cannot produce class probabilities.")
        probabilities = model.predict_proba(df)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 not in classes:
            raise HTTPException(status_code=503, detail="The trained dementia model does not contain the expected positive class.")
        risk_score = float(probabilities[classes.index(1)])
        if not np.isfinite(risk_score) or not 0 <= risk_score <= 1:
            raise HTTPException(status_code=500, detail="The trained dementia model returned an invalid probability.")

        risk_pct   = round(risk_score * 100, 1)
        risk_level = "HIGH" if risk_score > 0.60 else "MEDIUM" if risk_score > 0.30 else "LOW"

        # MMSE interpretation
        mmse = data.MMSE
        if mmse >= 27:   mmse_label = "Normal cognition"
        elif mmse >= 24: mmse_label = "Mild cognitive impairment"
        elif mmse >= 19: mmse_label = "Moderate cognitive impairment"
        else:            mmse_label = "Severe cognitive impairment — urgent referral recommended"

        factors = _dementia_risk_factors(data)
        recos   = _dementia_recommendations(data, risk_level)

        return {
            "risk_score":  risk_score,
            "risk_pct":    risk_pct,
            "risk_level":  risk_level,
            "mmse":        mmse,
            "mmse_label":  mmse_label,
            "risk_factors": factors,
            "recommendations": recos,
            "model_used": "trained",
            "model_file": dementia_model_path,
            "timestamp":   datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Dementia prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _dementia_risk_factors(d: DementiaInput) -> list:
    f = []
    if d.Age > 65:             f.append(f"Age above 65 years ({d.Age:.0f})")
    if d.MMSE < 24:            f.append(f"MMSE score {d.MMSE:.0f}/30 — cognitive impairment")
    if d.FamilyHistoryAlzheimers == "Yes": f.append("Family history of Alzheimer's")
    if d.Depression == "Yes":  f.append("Depression")
    if d.CardiovascularDisease == "Yes": f.append("Cardiovascular disease")
    if d.Hypertension == "Yes":f.append("Hypertension")
    if d.HeadInjury > 0:       f.append("History of head injury")
    if d.CholesterolTotal is not None and d.CholesterolTotal > 240: f.append(f"High cholesterol ({d.CholesterolTotal:.0f} mg/dL)")
    if d.PhysicalActivity < 2: f.append("Physical inactivity")
    if d.SleepQuality < 4:     f.append("Poor sleep quality")
    return f if f else ["No major risk factors identified"]


def _dementia_recommendations(d: DementiaInput, level: str) -> list:
    r = []
    if d.FamilyHistoryAlzheimers == "Yes": r.append("Genetic counselling recommended")
    if d.Depression == "Yes":   r.append("Mental health support and therapy")
    if d.Hypertension == "Yes": r.append("Blood pressure management — target <130/80")
    if d.PhysicalActivity < 2:  r.append("150 min/week aerobic exercise")
    if d.DietQuality < 5:       r.append("Mediterranean or MIND diet")
    r.append("Omega-3 fatty acids and antioxidant-rich foods")
    r.append("Social engagement and cognitively stimulating activities")
    r.append("Regular cognitive screening every 6–12 months")
    if level == "HIGH":          r.append("Urgent referral to a neurologist")
    return r


# ═══════════════════════════════════════════════════════════════════════
# PRIVACY-FIRST RESEARCH DATA + SERVER-SIDE AUTHENTICATION
# Required Render environment variables:
# SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, AUTH_SECRET,
# ADMIN_PASSWORD (researchers use individually approved database accounts)
# Never put the service-role key or access passwords in the HTML.
# ═══════════════════════════════════════════════════════════════════════

ALLOWED_RESEARCH_RECORD_TYPES = {
    "stroke_predictions", "alzheimer_predictions",
    "nutrition_tracker", "stress_assessments", "pain_stroke_study"
}
IDENTITY_KEYS = {
    "name", "full_name", "patient_name", "participant_name", "email", "phone",
    "phone_number", "address", "hospital_number", "national_id", "passport_number",
    "date_of_birth", "contact_details", "notes", "comment", "comments", "free_text", "narrative", "custom_notes", "created_at", "submitted_at", "registered_at"
}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _auth_secret() -> bytes:
    secret = os.getenv("AUTH_SECRET", "")
    if len(secret) < 32:
        raise HTTPException(status_code=503, detail="Authentication is not configured. Set AUTH_SECRET (at least 32 characters) in the backend environment.")
    return secret.encode("utf-8")


def _make_token(claims: dict, expires_seconds: int = 43200) -> str:
    now = int(time.time())
    payload = {**claims, "ver": 2, "iat": now, "exp": now + expires_seconds}
    encoded = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = _b64url(hmac.new(_auth_secret(), encoded.encode("ascii"), hashlib.sha256).digest())
    return encoded + "." + signature


def _read_token(token: str) -> dict:
    try:
        encoded, supplied_sig = token.split(".", 1)
        expected_sig = _b64url(hmac.new(_auth_secret(), encoded.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(supplied_sig, expected_sig):
            raise ValueError("bad signature")
        padding = "=" * (-len(encoded) % 4)
        claims = json.loads(base64.urlsafe_b64decode(encoded + padding))
        if int(claims.get("exp", 0)) < int(time.time()):
            raise ValueError("expired")
        if claims.get("role") not in {"participant", "researcher", "admin"}:
            raise ValueError("bad role")
        if claims.get("ver") != 2:
            raise ValueError("obsolete session version")
        return claims
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Session is invalid or expired. Please sign in again.")


def _claims_from_request(authorization: Optional[str]) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")
    return _read_token(authorization.split(" ", 1)[1].strip())


def _require_researcher(authorization: Optional[str]) -> dict:
    claims = _claims_from_request(authorization)
    if claims.get("role") not in {"researcher", "admin"}:
        raise HTTPException(status_code=403, detail="Researcher or administrator access required.")
    if claims.get("role") == "researcher" and claims.get("must_change_password"):
        raise HTTPException(status_code=403, detail="Change your temporary password before using the researcher portal.")
    return claims


def _require_admin(authorization: Optional[str]) -> dict:
    claims = _claims_from_request(authorization)
    if claims.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return claims


def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310000)
    return "pbkdf2_sha256$310000$" + _b64url(salt) + "$" + _b64url(digest)


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt_text, digest_text = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_text + "=" * (-len(salt_text) % 4))
        expected = base64.urlsafe_b64decode(digest_text + "=" * (-len(digest_text) % 4))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(rounds))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _send_anhrl_email(to_email: str, subject: str, body: str) -> bool:
    """Send mail through a configured SMTP account; never log credentials or message bodies."""
    host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
    port = int(os.getenv("SMTP_PORT", "465"))
    username = os.getenv("SMTP_USER", "").strip()
    app_password = os.getenv("SMTP_APP_PASSWORD", "").strip()
    sender = os.getenv("SMTP_FROM", username).strip()
    if not (username and app_password and sender):
        logger.warning("ANHRL email not sent: SMTP environment variables are not configured.")
        return False
    message = EmailMessage()
    message["From"] = sender
    message["To"] = to_email
    message["Subject"] = subject
    message.set_content(body)
    try:
        with smtplib.SMTP_SSL(host, port, timeout=20) as server:
            server.login(username, app_password)
            server.send_message(message)
        return True
    except Exception as exc:
        logger.error("ANHRL email delivery failed: %s", type(exc).__name__)
        return False


def _fetch_all_supabase_rows(table: str, select: str, filters: str = "", page_size: int = 1000, max_rows: int = 100000) -> list:
    """Page through PostgREST results so Supabase's row cap does not silently truncate totals."""
    rows, offset = [], 0
    while offset < max_rows:
        parts = [f"select={select}"]
        if filters:
            parts.append(filters.lstrip("&"))
        parts.extend([f"limit={page_size}", f"offset={offset}"])
        page = _supabase_rest(table, "GET", query="&".join(parts), prefer="return=representation") or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    return rows




def _supabase_rest(
    table: str,
    method: str = "POST",
    payload=None,
    query: str = "",
    prefer: str = "return=minimal",
):
    base_url = os.getenv("SUPABASE_URL", "").rstrip("/")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

    if not base_url or not service_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "Research storage is not configured. Set SUPABASE_URL "
                "and SUPABASE_SERVICE_ROLE_KEY on the backend."
            ),
        )

    url = f"{base_url}/rest/v1/{table}"
    if query:
        url += f"?{query}"

    body = (
        None
        if payload is None
        else json.dumps(payload, allow_nan=False).encode("utf-8")
    )

   
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Prefer": prefer,
    }

# Explicitly target the public schema, where our tables exist.
    if method.upper() in ("GET", "HEAD"):
        headers["Accept-Profile"] = "public"
    else:
        headers["Content-Profile"] = "public"

    # Log request details without exposing credentials or participant data.
    logger.info(
        "Supabase request: method=%s table=%s host=%s key_present=%s",
        method,
        table,
        urlparse(url).netloc,
        bool(service_key),
    )

    req = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else None

    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1500]

        logger.error(
            "SUPABASE DIAGNOSTIC | method=%s | url=%s | "
            "status=%s | reason=%s | response_body=%r | "
            "response_headers=%r",
            method,
            url,
            exc.code,
            exc.reason,
            detail or "<empty response body>",
            dict(exc.headers) if exc.headers else {},
        )

        raise HTTPException(
            status_code=502,
            detail=(
                f"Research database operation failed "
                f"(Supabase HTTP {exc.code}). Check backend logs."
            ),
        ) from exc

    except (urllib.error.URLError, TimeoutError) as exc:
        logger.error(
            "Supabase connection failure: method=%s table=%s error=%r",
            method,
            table,
            exc,
        )
        raise HTTPException(
            status_code=502,
            detail="Research database is temporarily unavailable.",
        ) from exc

    except (ValueError, TypeError) as exc:
        logger.error(
            "Supabase request preparation or response parsing failed: "
            "table=%s error=%r",
            table,
            exc,
        )
        raise HTTPException(
            status_code=500,
            detail="Research request could not be processed.",
        ) from exc


class ResearchParticipantCreate(BaseModel):
    age: Optional[int] = None
    gender: Optional[str] = None
    country: str
    province: Optional[str] = None
    region: Optional[str] = None
    study_site: Optional[str] = None
    geopolitical_zone: Optional[str] = None


class ResearchRecordCreate(BaseModel):
    record_type: str
    payload: dict
    model_name: Optional[str] = None
    model_version: Optional[str] = None


class ResearchOutcomeCreate(BaseModel):
    research_id: str
    outcome_type: str
    outcome_value: str
    assessed_at: Optional[datetime] = None
    label_source: Optional[str] = None
    verified_by_code: Optional[str] = None


class LoginRequest(BaseModel):
    username: str
    password: str
    role: str = "researcher"


class ResearcherAccessRequest(BaseModel):
    full_name: str
    email: str
    institution: str
    requested_role: str = "Researcher"
    research_purpose: str
    agreement_accepted: bool
    typed_signature: str


class AccessDecision(BaseModel):
    decision_note: Optional[str] = None


class ChangePasswordRequest(BaseModel):
    new_password: str


@app.post("/auth/request-access")
def request_researcher_access(payload: ResearcherAccessRequest):
    full_name = payload.full_name.strip()[:160]
    email = payload.email.strip().lower()[:254]
    institution = payload.institution.strip()[:180]
    purpose = payload.research_purpose.strip()[:2000]
    signature = payload.typed_signature.strip()[:160]
    if not full_name or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=422, detail="Enter your full name and a valid institutional email address.")
    if not institution or len(purpose) < 20:
        raise HTTPException(status_code=422, detail="Institution and a clear research purpose are required.")
    if not payload.agreement_accepted or signature.casefold() != full_name.casefold():
        raise HTTPException(status_code=422, detail="Read and accept the researcher agreement, then type your full name as your signature.")
    exists = _supabase_rest("neurohealth_researcher_accounts", "GET", query=urlencode({"select":"email","email":f"eq.{email}","limit":"1"}), prefer="return=representation") or []
    if exists:
        raise HTTPException(status_code=409, detail="An approved researcher account already exists for this email. Use the researcher login or contact ANHRL for account assistance.")
    pending = _supabase_rest("neurohealth_access_requests", "GET", query=urlencode({"select":"id,status","email":f"eq.{email}","status":"eq.pending","limit":"1"}), prefer="return=representation") or []
    if pending:
        raise HTTPException(status_code=409, detail="An access application for this email is already awaiting review.")
    request_id = str(uuid.uuid4())
    row = {"id":request_id,"full_name":full_name,"email":email,"institution":institution,"requested_role":payload.requested_role.strip()[:80] or "Researcher","research_purpose":purpose,"agreement_accepted":True,"agreement_version":"ANHRL-Researcher-Access-v1","typed_signature":signature,"status":"pending"}
    _supabase_rest("neurohealth_access_requests", "POST", [row], prefer="return=minimal")
    admin_email = os.getenv("ANHRL_ACCESS_EMAIL", "africanneurohealth@gmail.com").strip()
    admin_sent = _send_anhrl_email(admin_email, "New ANHRL researcher access application", f"A new researcher access application is awaiting review.\n\nName: {full_name}\nEmail: {email}\nInstitution: {institution}\nRequested role: {row['requested_role']}\nPurpose: {purpose}\nApplication ID: {request_id}\n\nSign in to the ANHRL Admin Portal to approve or reject this request.")
    applicant_sent = _send_anhrl_email(email, "ANHRL researcher access application received", "Your ANHRL researcher portal application has been received and is pending administrative review. Portal access is not active until ANHRL approves the application and issues individual credentials.")
    return {"submitted":True,"status":"pending","application_id":request_id,"admin_email_notification_sent":admin_sent,"applicant_confirmation_sent":applicant_sent,"message":"Your application has been recorded and is awaiting ANHRL approval."}


@app.post("/auth/login")
def auth_login(payload: LoginRequest):
    requested_role = payload.role.lower().strip()
    username = payload.username.strip()[:254]
    password = payload.password
    if requested_role not in {"researcher", "admin"}:
        raise HTTPException(status_code=400, detail="Unsupported account role.")
    if requested_role == "admin":
        expected = os.getenv("ADMIN_PASSWORD", "")
        if len(expected) < 12:
            raise HTTPException(status_code=503, detail="ADMIN_PASSWORD is not configured securely on the backend.")
        if not username or not hmac.compare_digest(password, expected):
            raise HTTPException(status_code=401, detail="Invalid administrator credentials.")
        claims = {"sub": username, "role": "admin"}
    else:
        email = username.lower()
        rows = _supabase_rest("neurohealth_researcher_accounts", "GET", query=urlencode({"select":"id,email,full_name,password_hash,is_active,must_change_password","email":f"eq.{email}","limit":"1"}), prefer="return=representation") or []
        if not rows or not rows[0].get("is_active") or not _verify_password(password, rows[0].get("password_hash", "")):
            raise HTTPException(status_code=401, detail="Invalid researcher credentials. Access is available only to individually approved accounts.")
        account = rows[0]
        claims = {"sub": email, "role": "researcher", "account_id": account.get("id"), "must_change_password": bool(account.get("must_change_password", False))}
        username = email
    token = _make_token(claims, expires_seconds=28800)
    return {"access_token": token, "token_type": "bearer", "role": requested_role, "username": username, "must_change_password": bool(claims.get("must_change_password", False)), "expires_in": 28800}


@app.post("/auth/change-password")
def change_researcher_password(payload: ChangePasswordRequest, authorization: Optional[str] = Header(default=None)):
    claims = _claims_from_request(authorization)
    if claims.get("role") != "researcher" or not claims.get("must_change_password"):
        raise HTTPException(status_code=403, detail="A first-login password change is not pending for this account.")
    new_password = payload.new_password
    if len(new_password) < 12 or len(new_password) > 200:
        raise HTTPException(status_code=422, detail="Choose a password between 12 and 200 characters.")
    email = str(claims.get("sub", "")).lower()
    _supabase_rest("neurohealth_researcher_accounts", "PATCH", {"password_hash":_hash_password(new_password),"must_change_password":False}, query=urlencode({"email":f"eq.{email}"}), prefer="return=minimal")
    token = _make_token({"sub":email,"role":"researcher","account_id":claims.get("account_id"),"must_change_password":False}, expires_seconds=28800)
    return {"access_token":token,"role":"researcher","username":email,"must_change_password":False,"expires_in":28800}


@app.get("/admin/access-requests")
def admin_access_requests(authorization: Optional[str] = Header(default=None), status: str = "pending"):
    _require_admin(authorization)
    safe_status = status if status in {"pending", "approved", "rejected"} else "pending"
    rows = _supabase_rest("neurohealth_access_requests", "GET", query=urlencode({"select":"id,full_name,email,institution,requested_role,research_purpose,agreement_accepted,agreement_version,typed_signature,status,created_at","status":f"eq.{safe_status}","order":"created_at.desc","limit":"200"}), prefer="return=representation") or []
    return {"requests":rows,"count":len(rows)}


@app.post("/admin/access-requests/{request_id}/approve")
def approve_researcher_access(request_id: str, payload: AccessDecision = AccessDecision(), authorization: Optional[str] = Header(default=None)):
    admin = _require_admin(authorization)
    rows = _supabase_rest("neurohealth_access_requests", "GET", query=urlencode({"select":"id,full_name,email,institution,requested_role,status","id":f"eq.{request_id}","limit":"1"}), prefer="return=representation") or []
    if not rows or rows[0].get("status") != "pending":
        raise HTTPException(status_code=404, detail="Pending access application not found.")
    request = rows[0]
    existing = _supabase_rest("neurohealth_researcher_accounts", "GET", query=urlencode({"select":"id","email":f"eq.{request['email']}","limit":"1"}), prefer="return=representation") or []
    if existing:
        raise HTTPException(status_code=409, detail="A researcher account already exists for this email.")
    temporary_password = secrets.token_urlsafe(18)
    account = {"id":str(uuid.uuid4()),"full_name":request["full_name"],"email":request["email"],"institution":request["institution"],"account_role":"researcher","password_hash":_hash_password(temporary_password),"must_change_password":True,"is_active":True,"approved_by":str(admin.get("sub","admin"))}
    _supabase_rest("neurohealth_researcher_accounts", "POST", [account], prefer="return=minimal")
    sent = _send_anhrl_email(request["email"], "Your ANHRL researcher portal access is approved", f"Dear {request['full_name']},\n\nYour ANHRL researcher portal application has been approved.\n\nLogin email: {request['email']}\nTemporary password: {temporary_password}\n\nYou will be required to create your own password at first login. Please keep these credentials confidential. The researcher portal is restricted to approved research activities and the signed ANHRL data-use agreement.\n\nANHRL Administration")
    if not sent:
        _supabase_rest("neurohealth_researcher_accounts", "DELETE", query=urlencode({"email":f"eq.{request['email']}"}), prefer="return=minimal")
        raise HTTPException(status_code=503, detail="The researcher account was not activated because the credentials email could not be delivered. Configure SMTP and try approval again.")
    _supabase_rest("neurohealth_access_requests", "PATCH", {"status":"approved","reviewed_by":str(admin.get("sub","admin")),"reviewed_at":datetime.now(timezone.utc).isoformat(),"decision_note":(payload.decision_note or "")[:1000]}, query=urlencode({"id":f"eq.{request_id}"}), prefer="return=minimal")
    return {"approved":True,"email_sent":True,"message":"Researcher account created and temporary credentials emailed. The researcher must set a new password at first login."}


@app.post("/admin/access-requests/{request_id}/reject")
def reject_researcher_access(request_id: str, payload: AccessDecision = AccessDecision(), authorization: Optional[str] = Header(default=None)):
    admin = _require_admin(authorization)
    rows = _supabase_rest("neurohealth_access_requests", "GET", query=urlencode({"select":"id,full_name,email,status","id":f"eq.{request_id}","limit":"1"}), prefer="return=representation") or []
    if not rows or rows[0].get("status") != "pending":
        raise HTTPException(status_code=404, detail="Pending access application not found.")
    request = rows[0]
    _supabase_rest("neurohealth_access_requests", "PATCH", {"status":"rejected","reviewed_by":str(admin.get("sub","admin")),"reviewed_at":datetime.now(timezone.utc).isoformat(),"decision_note":(payload.decision_note or "")[:1000]}, query=urlencode({"id":f"eq.{request_id}"}), prefer="return=minimal")
    sent = _send_anhrl_email(request["email"], "Update on your ANHRL researcher access application", f"Dear {request['full_name']},\n\nThank you for your interest in the ANHRL research portal. Your application has not been approved at this time. You may contact africanneurohealth@gmail.com for clarification.\n\nANHRL Administration")
    return {"rejected":True,"email_sent":sent}


@app.get("/auth/verify")
def auth_verify(authorization: Optional[str] = Header(default=None)):
    claims = _claims_from_request(authorization)
    return {"authenticated": True, "role": claims["role"], "subject": claims.get("sub")}


# Public anonymous application storage, separate from secondary research records.
PUBLIC_ASSESSMENT_TYPES = {"stroke_predictions", "alzheimer_predictions", "nutrition_tracker", "stress_assessments", "pain_assessments"}
PUBLIC_IDENTITY_KEYS = {"name", "fullname", "patientname", "participantname", "email", "emailaddress", "phone", "phonenumber", "address", "street", "hospitalnumber", "nationalid", "passportnumber", "dateofbirth", "dob", "contactdetails", "notes", "comments", "freetext", "narrative", "customnotes", "userid", "researchid", "participantid", "sessionid", "assessmentdate", "createdat", "timestamp", "datetime", "date", "ip", "ipaddress", "latitude", "longitude", "lat", "lng", "coordinates", "gps", "exactlocation", "studysite", "districtlga", "lga"}

class PublicAssessmentCreate(BaseModel):
    record_type: str
    payload: dict
    model_name: Optional[str] = None
    model_version: Optional[str] = None

def _public_clean_value(value, depth=0):
    """Recursively remove identity/contact/precise-location keys before storage."""
    if depth > 6:
        return None
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
            if normalized in PUBLIC_IDENTITY_KEYS or item is None or callable(item):
                continue
            safe = _public_clean_value(item, depth + 1)
            if safe is not None:
                cleaned[str(key)[:80]] = safe
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_public_clean_value(item, depth + 1) for item in value[:200]]
    if isinstance(value, str):
        return value[:500]
    if isinstance(value, (bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    return None

@app.post("/public/assessments")
def save_public_assessment(payload: PublicAssessmentCreate):
    """Store a non-identifying application assessment without a participant account."""
    record_type = (payload.record_type or "").strip()
    if record_type not in PUBLIC_ASSESSMENT_TYPES:
        raise HTTPException(status_code=400, detail="This assessment type is not enabled for anonymous application storage.")
    clean = _public_clean_value(payload.payload)
    if not isinstance(clean, dict) or not clean:
        raise HTTPException(status_code=422, detail="No eligible non-identifying assessment fields were supplied.")
    if len(json.dumps(clean, allow_nan=False, default=str)) > 20000:
        raise HTTPException(status_code=413, detail="Assessment payload is too large.")
    country = str(payload.payload.get("country", "")).strip()[:80] or None
    province = str(payload.payload.get("province", payload.payload.get("state_province", ""))).strip()[:80] or None
    zone = str(payload.payload.get("geopolitical_zone", payload.payload.get("nigeria_geopolitical_zone", ""))).strip()[:40] or None
    allowed_countries = {"Nigeria", "Ghana", "Kenya", "South Africa", "Uganda", "Tanzania", "Ethiopia", "Egypt", "Morocco", "Cameroon", "Zimbabwe", "Zambia", "Rwanda", "Algeria"}
    if country not in allowed_countries:
        country = province = zone = None
    if country != "Nigeria":
        zone = None
    row = {"assessment_type": record_type, "country": country, "state_province": province, "nigeria_geopolitical_zone": zone, "data_json": clean, "model_name": (payload.model_name or "")[:120] or None, "model_version": (payload.model_version or "")[:80] or None}
    _supabase_rest("neurohealth_public_assessments", "POST", [row], prefer="return=minimal")
    return {"saved": True, "record_type": record_type, "identity_fields_stored": False}

NIGERIA_STATE_TO_ZONE = {
    "Benue":"North Central","Kogi":"North Central","Kwara":"North Central","Nasarawa":"North Central","Niger":"North Central","Plateau":"North Central","FCT":"North Central","FCT (Abuja)":"North Central",
    "Adamawa":"North East","Bauchi":"North East","Borno":"North East","Gombe":"North East","Taraba":"North East","Yobe":"North East",
    "Jigawa":"North West","Kaduna":"North West","Kano":"North West","Katsina":"North West","Kebbi":"North West","Sokoto":"North West","Zamfara":"North West",
    "Abia":"South East","Anambra":"South East","Ebonyi":"South East","Enugu":"South East","Imo":"South East",
    "Akwa Ibom":"South South","Bayelsa":"South South","Cross River":"South South","Delta":"South South","Edo":"South South","Rivers":"South South",
    "Ekiti":"South West","Lagos":"South West","Ogun":"South West","Ondo":"South West","Osun":"South West","Oyo":"South West"
}

LEGACY_ANHRL_TABLES = {
    "stroke_predictions": "stroke",
    "alzheimer_predictions": "dementia",
    "nutrition_tracker": "nutrition",
    "stress_assessments": "stress",
    "pain_stroke_study": "pain",
    "anhrl_survey_data": "all",
}


ANHRL_SOURCE_ERRORS = {}


def _legacy_table_rows(table: str) -> list:
    try:
        rows = _fetch_all_supabase_rows(table, "*", page_size=1000, max_rows=100000)
        ANHRL_SOURCE_ERRORS.pop(table, None)
        return rows
    except HTTPException as exc:
        # A table not yet created or not readable in this Supabase project is
        # skipped and reported explicitly instead of looking like a true zero.
        ANHRL_SOURCE_ERRORS[table] = exc.status_code
        logger.warning("ANHRL aggregate source unavailable: table=%s status=%s", table, exc.status_code)
        return []


def _row_value(row: dict, *keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _geography_value(row: dict, *keys) -> str:
    """Read geographic fields across legacy CSV headers and nested assessment payloads."""
    wanted = {
        "".join(ch for ch in str(key).casefold() if ch.isalnum())
        for key in keys
    }
    containers = [row]
    for nested_key in ("data_json", "raw_inputs", "assessment_data", "response_data", "responses", "metadata"):
        nested = row.get(nested_key) if isinstance(row, dict) else None
        if isinstance(nested, dict):
            containers.append(nested)

    for container in containers:
        for field, value in container.items():
            normalized_field = "".join(ch for ch in str(field).casefold() if ch.isalnum())
            if normalized_field in wanted and value is not None and not isinstance(value, (dict, list)):
                text_value = str(value).strip()
                if text_value:
                    return text_value
    return ""


def _record_geography(row: dict, source_table: str) -> dict:
    """Resolve only recorded geography or a documented dataset-level study location."""
    country = _geography_value(
        row, "country", "country_name", "country_of_residence", "country_of_origin",
        "respondent_country", "participant_country", "nation"
    )
    province = _geography_value(
        row, "state_province", "province", "province_option", "state", "state_name",
        "state_of_residence", "respondent_state", "participant_state", "location_state"
    )
    subregion = _geography_value(
        row, "african_subregion", "subregion", "africa_region", "african_region", "region"
    )
    zone = _geography_value(
        row, "nigeria_geopolitical_zone", "geopolitical_zone", "geopolitical_zone_name", "zone"
    )
    basis = "recorded_fields"

    state_text = province.strip() if province else ""
    if state_text.casefold().endswith(" state"):
        state_text = state_text[:-6].strip()
    canonical_state = next(
        (state_name for state_name in NIGERIA_STATE_TO_ZONE if state_name.casefold() == state_text.casefold()),
        ""
    )
    if canonical_state:
        province = canonical_state
    known_zone = NIGERIA_STATE_TO_ZONE.get(canonical_state)
    if not country and known_zone:
        country = "Nigeria"
        basis = "country_inferred_from_nigerian_state"
    if country.casefold() == "nigeria" and not zone and known_zone:
        zone = known_zone

    # The ANHRL survey is explicitly described in the project as the 4,000-record
    # Ogun State cohort. Use this source-level location only when a row has no
    # conflicting recorded country/state. Do not apply it to other legacy tables.
    if source_table == "anhrl_survey_data":
        if not country:
            country = "Nigeria"
            basis = "documented_dataset_site"
        if country.casefold() == "nigeria" and not province:
            province = "Ogun"
            basis = "documented_dataset_site"
        if country.casefold() == "nigeria" and province.casefold() == "ogun" and not zone:
            zone = "South West"
        if country.casefold() == "nigeria" and not subregion:
            subregion = "West Africa"

    return {
        "country": country,
        "province": province,
        "subregion": subregion,
        "zone": zone,
        "basis": basis,
    }


@app.get("/public/neuromap/aggregates")
def public_neuromap_aggregates(layer: str = "all"):
    """Return privacy-protected aggregates from ANHRL cohort and legacy data tables."""
    layer = (layer or "all").strip().lower()
    allowed_layers = {"all", "stroke", "dementia", "nutrition", "stress", "pain"}
    if layer not in allowed_layers:
        raise HTTPException(status_code=400, detail="Unsupported NeuroMap data layer.")

    ANHRL_SOURCE_ERRORS.clear()
    sources = []
    # New pseudonymous research cohort: geography is carried with each research record.
    try:
        research_rows = _fetch_all_supabase_rows(
            "neurohealth_research_records",
            "research_id,country,african_subregion,nigeria_geopolitical_zone,state_province,assessment_type,data_json",
            "assessment_type=not.in.(participant_registration,verified_outcome)",
        )
        sources.append(("neurohealth_research_records", "research", research_rows))
    except HTTPException as exc:
        ANHRL_SOURCE_ERRORS["neurohealth_research_records"] = exc.status_code
        logger.warning("ANHRL research cohort map source unavailable: status=%s", exc.status_code)

    for table, table_layer in LEGACY_ANHRL_TABLES.items():
        if layer != "all" and table_layer != layer:
            continue
        rows = _legacy_table_rows(table)
        if rows:
            sources.append((table, table_layer, rows))

    grouped = {}
    source_counts = {}
    for table, table_layer, rows in sources:
        source_counts[table] = len(rows)
        for row in rows:
            record_type = str(row.get("assessment_type") or table)
            if layer != "all" and table_layer not in {layer, "research"}:
                continue
            if layer == "stroke" and table_layer == "research" and record_type != "stroke_predictions":
                continue
            if layer == "dementia" and table_layer == "research" and record_type != "alzheimer_predictions":
                continue
            if layer == "nutrition" and table_layer == "research" and record_type != "nutrition_tracker":
                continue
            if layer == "stress" and table_layer == "research" and record_type != "stress_assessments":
                continue
            if layer == "pain" and table_layer == "research" and record_type != "pain_stroke_study":
                continue
            geography = _record_geography(row, table)
            country = geography["country"]
            if not country:
                continue
            province = geography["province"]
            subregion = geography["subregion"]
            zone = geography["zone"]
            area = province if country.casefold() == "nigeria" and province else country
            key = (country, area)
            group = grouped.setdefault(key, {
                "country":country,"province":province or None,"region":subregion or None,
                "geopolitical_zone":zone or None,"area":area,"records":0,
                "high_risk_records":0,"record_types":set(),"sources":set(),
                "geography_basis":set()
            })
            group["records"] += 1
            group["record_types"].add(record_type)
            group["sources"].add(table)
            group["geography_basis"].add(geography["basis"])
            data = row.get("data_json") or row.get("raw_inputs") or {}
            if not isinstance(data, dict):
                data = {}
            risk = _row_value(row, "risk_level", "risk_category") or str(data.get("risk_level") or data.get("risk_category") or ((data.get("model_response") or {}).get("risk_level", "")))
            if risk.upper() == "HIGH":
                group["high_risk_records"] += 1

    aggregates = []
    for group in grouped.values():
        n = group["records"]
        if n < 10:
            continue
        aggregates.append({
            "country":group["country"],"province":group["province"],"region":group["region"],
            "geopolitical_zone":group["geopolitical_zone"],"area":group["area"],"n":n,
            "records_n":n,
            "high_risk_pct":round(100*group["high_risk_records"]/n,1) if layer in {"stroke","dementia"} else None,
            "record_types":sorted(group["record_types"]),"sources":sorted(group["sources"]),
            "geography_basis":sorted(group["geography_basis"])
        })
    return {"aggregates":aggregates,"min_group_size":10,"source":"ANHRL research and legacy datasets",
            "source_counts":source_counts,"source_errors":sorted(ANHRL_SOURCE_ERRORS.keys()),"layer":layer,
            "note":"Aggregated records only. Groups below 10 are suppressed. Record totals may include repeat assessments by the same participant; they are not unique participant counts or disease-prevalence estimates."}


@app.get("/public/neuromap/summary")
def public_neuromap_summary():
    """Public aggregate record totals from the configured ANHRL data tables."""
    ANHRL_SOURCE_ERRORS.clear()
    counts = {}
    total = 0
    countries = set()
    mapped_records = 0
    unmapped_records = 0
    mapped_by_source = {}
    geography_basis_by_source = {}

    for table in ["neurohealth_research_records", *LEGACY_ANHRL_TABLES.keys()]:
        rows = _legacy_table_rows(table)
        # Registration rows and verified outcomes are tracked separately from assessments.
        if table == "neurohealth_research_records":
            assessment_rows = [r for r in rows if r.get("assessment_type") not in {"participant_registration", "verified_outcome"}]
        else:
            assessment_rows = rows

        source_mapped = 0
        source_basis = {}
        for row in assessment_rows:
            geography = _record_geography(row, table)
            country = geography["country"]
            if country:
                countries.add(country)
                mapped_records += 1
                source_mapped += 1
                source_basis[geography["basis"]] = source_basis.get(geography["basis"], 0) + 1
            else:
                unmapped_records += 1

        counts[table] = len(assessment_rows)
        mapped_by_source[table] = source_mapped
        geography_basis_by_source[table] = source_basis
        total += counts[table]

    coverage = round(100 * mapped_records / total, 1) if total else 0
    return {
        "anhrl_records_total": total,
        "records_by_source": counts,
        "countries_represented": len(countries),
        "records_with_geography": mapped_records,
        "records_without_geography": unmapped_records,
        "geographic_coverage_pct": coverage,
        "records_mapped_by_source": mapped_by_source,
        "geography_basis_by_source": geography_basis_by_source,
        "sources_available": len(counts) - len(ANHRL_SOURCE_ERRORS),
        "sources_unavailable": sorted(ANHRL_SOURCE_ERRORS.keys()),
        "source_error_status": dict(ANHRL_SOURCE_ERRORS),
        "note": "Live aggregate row counts from ANHRL research and legacy assessment tables. The Ogun State ANHRL survey source uses its documented study-site location only when row-level geography is absent. A participant may contribute more than one record; counts are not unique participant counts or disease-prevalence estimates."
    }

def _protocol_collection_status() -> dict:
    """Fail closed unless study approval and protocol configuration are explicitly verified."""
    required = {
        "collection_enabled": os.getenv("RESEARCH_COLLECTION_ENABLED", "").strip().lower() == "true",
        "ethics_approval_status": os.getenv("STUDY_ETHICS_APPROVAL_STATUS", "").strip().lower() == "approved",
        "ethics_approval_reference": bool(os.getenv("STUDY_ETHICS_APPROVAL_REFERENCE", "").strip()),
        "protocol_version": bool(os.getenv("STUDY_PROTOCOL_VERSION", "").strip()),
        "consent_version": bool(os.getenv("STUDY_CONSENT_VERSION", "").strip()),
        "administrative_permission": os.getenv("STUDY_ADMIN_PERMISSION_CONFIRMED", "").strip().lower() == "true",
        "community_permission": os.getenv("STUDY_COMMUNITY_PERMISSION_CONFIRMED", "").strip().lower() == "true",
    }
    enabled = all(required.values())
    return {
        "collection_enabled": enabled,
        "status": "enabled" if enabled else "blocked_pending_protocol_verification",
        "required_checks": required,
        "message": (
            "Research collection is enabled by backend configuration. Confirm that the configured approval and versions match the current approved documents."
            if enabled else
            "Research data collection is disabled until ethics approval, protocol and consent versions, administrative permission, community permission, and explicit activation are configured on the backend. Synthetic model testing may continue."
        ),
    }


@app.get("/research/protocol-status")
def research_protocol_status():
    """Expose only whether the server-side protocol gate is open, not confidential approval documents."""
    status = _protocol_collection_status()
    return {
        "collection_enabled": status["collection_enabled"],
        "status": status["status"],
        "message": status["message"],
    }


@app.post("/research/participants")
def create_research_participant(
    payload: ResearchParticipantCreate,
    authorization: Optional[str] = Header(default=None),
):
    """Create a pseudonymous field participant ID for authenticated research staff.

    Paper consent is handled outside this application under the approved study SOP.
    The app does not collect consent forms, signatures, witness details or consent answers.
    The server-side ethics/protocol gate remains mandatory.
    """
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])
    researcher = _require_researcher(authorization)

    configured_protocol_version = os.getenv("STUDY_PROTOCOL_VERSION", "").strip()
    country = payload.country.strip()
    if not country or len(country) > 100:
        raise HTTPException(status_code=422, detail="A valid country is required.")
    if payload.age is not None and not 1 <= payload.age <= 120:
        raise HTTPException(status_code=422, detail="Age must be between 1 and 120, or left blank.")

    research_id = "ANH-" + uuid.uuid4().hex.upper()
    registration = {
        "research_id": research_id,
        "country": country,
        "african_subregion": (payload.region or "")[:100] or None,
        "nigeria_geopolitical_zone": (payload.geopolitical_zone or "")[:100] or None,
        "state_province": (payload.province or "")[:100] or None,
        "district_lga": None,
        "study_site": (payload.study_site or "")[:150] or None,
        "assessment_type": "participant_registration",
        "data_json": {
            "age": payload.age,
            "gender": (payload.gender or "")[:30] or None,
            "registration_source": "researcher_field_mode",
            "registered_by": str(researcher.get("sub", "researcher"))[:120],
            "protocol_version": configured_protocol_version,
            "ethics_approval_reference": os.getenv("STUDY_ETHICS_APPROVAL_REFERENCE", "").strip()[:120],
            "paper_consent_workflow": "managed_outside_application_under_approved_protocol",
        },
    }
    _supabase_rest("neurohealth_research_records", "POST", [registration], prefer="return=minimal")
    token = _make_token({"sub": research_id, "role": "participant"}, expires_seconds=43200)
    return {"research_id": research_id, "participant_token": token, "protocol_version": configured_protocol_version}


def _participant_registration(research_id: str) -> dict:
    """Fetch the minimal registration metadata needed for a research record."""
    query = urlencode({
        "select": (
            "research_id,country,african_subregion,nigeria_geopolitical_zone,"
            "state_province,district_lga,study_site"
        ),
        "research_id": f"eq.{research_id}",
        "assessment_type": "eq.participant_registration",
        "limit": "1",
    })
    rows = _supabase_rest(
        "neurohealth_research_records",
        "GET",
        query=query,
        prefer="return=representation",
    ) or []
    return rows[0] if rows else {}


@app.post("/research/records")
def save_research_record(
    payload: ResearchRecordCreate,
    authorization: Optional[str] = Header(default=None),
):
    """Store de-identified assessments in the privacy-first research table."""
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])
    claims = _claims_from_request(authorization)
    record_type = payload.record_type.strip()
    if record_type not in ALLOWED_RESEARCH_RECORD_TYPES:
        raise HTTPException(
            status_code=400,
            detail="This record type is not approved for the research dataset.",
        )

    if claims.get("role") == "participant":
        research_id = str(claims.get("sub", "")).strip()
    elif claims.get("role") in {"researcher", "admin"}:
        research_id = str(payload.payload.get("research_id", "")).strip()
    else:
        raise HTTPException(
            status_code=403,
            detail="This session cannot save research records.",
        )

    if not research_id.startswith("ANH-") or len(research_id) > 80:
        raise HTTPException(status_code=400, detail="A valid research ID is required.")
    if len(json.dumps(payload.payload, default=str)) > 100_000:
        raise HTTPException(status_code=413, detail="Research record is too large.")

    normalized_identity_keys = {
        "name", "fullname", "patientname", "participantname", "email", "emailaddress",
        "phone", "phonenumber", "address", "hospitalnumber", "nationalid", "passportnumber",
        "dateofbirth", "contactdetails", "notes", "comment", "comments", "freetext",
        "narrative", "customnotes", "createdat", "submittedat", "registeredat", "userid", "researchid",
    }

    def scrub(value):
        if isinstance(value, dict):
            cleaned = {}
            for key, nested_value in value.items():
                key_text = str(key)[:100]
                normalized = re.sub(r"[^a-z0-9]", "", key_text.lower())
                if normalized in normalized_identity_keys or any(
                    term in normalized
                    for term in ("patientname", "participantname", "emailaddress", "phonenumber")
                ):
                    continue
                cleaned[key_text] = scrub(nested_value)
            return cleaned
        if isinstance(value, list):
            return [scrub(item) for item in value[:500]]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return None

    safe_payload = scrub(payload.payload)
    registration = _participant_registration(research_id)
    if not registration:
        raise HTTPException(
            status_code=404,
            detail="No participant registration was found for this research ID.",
        )
    row = {
        "research_id": research_id,
        "country": registration["country"],
        "african_subregion": registration.get("african_subregion"),
        "nigeria_geopolitical_zone": registration.get("nigeria_geopolitical_zone"),
        "state_province": registration.get("state_province"),
        "district_lga": registration.get("district_lga"),
        "study_site": registration.get("study_site"),
        "assessment_type": record_type,
        "data_json": safe_payload,
        "model_name": (payload.model_name or "")[:120] or None,
        "model_version": (payload.model_version or "")[:80] or None,
    }
    _supabase_rest(
        "neurohealth_research_records", "POST", [row], prefer="return=minimal"
    )
    return {"saved": True, "research_id": research_id, "record_type": record_type}


@app.get("/research/records")
def get_research_records(
    authorization: Optional[str] = Header(default=None),
    limit: int = 500,
):
    _require_researcher(authorization)
    limit = max(1, min(int(limit), 2000))
    query = urlencode({
        "select": (
            "id,research_id,assessment_type,data_json,model_name,model_version,created_at"
        ),
        "assessment_type": "not.in.(participant_registration,verified_outcome)",
        "order": "created_at.desc",
        "limit": str(limit),
    })
    rows = _supabase_rest(
        "neurohealth_research_records", "GET", query=query,
        prefer="return=representation",
    ) or []
    # Keep the previous API response keys for existing frontend compatibility.
    records = [
        {
            "id": row.get("id"),
            "research_id": row.get("research_id"),
            "record_type": row.get("assessment_type"),
            "payload": row.get("data_json") or {},
            "model_name": row.get("model_name"),
            "model_version": row.get("model_version"),
            "created_at": row.get("created_at"),
        }
        for row in rows
    ]
    return {"count": len(records), "records": records}


@app.get("/research/participants/summary")
def research_participant_summary(authorization: Optional[str] = Header(default=None)):
    _require_researcher(authorization)
    rows = _fetch_all_supabase_rows(
        "neurohealth_research_records",
        "research_id,assessment_type,observed_outcome_json",
        "order=created_at.desc",
    )

    participants = {
        row.get("research_id") for row in rows
        if row.get("assessment_type") == "participant_registration" and row.get("research_id")
    }
    record_counts = {}
    outcome_counts = {}
    record_total = 0
    outcome_total = 0
    for row in rows:
        assessment_type = row.get("assessment_type", "unknown")
        if assessment_type == "participant_registration":
            continue
        if assessment_type == "verified_outcome":
            outcome_total += 1
            outcome = row.get("observed_outcome_json") or {}
            outcome_type = outcome.get("outcome_type", "unknown") if isinstance(outcome, dict) else "unknown"
            outcome_counts[outcome_type] = outcome_counts.get(outcome_type, 0) + 1
            continue
        record_total += 1
        record_counts[assessment_type] = record_counts.get(assessment_type, 0) + 1

    ANHRL_SOURCE_ERRORS.clear()
    legacy_counts = {}
    for table in LEGACY_ANHRL_TABLES:
        legacy_counts[table] = len(_legacy_table_rows(table))
    return {
        "participants_returned": len(participants),
        "records_returned": record_total,
        "total_rows_scanned": len(rows),
        "legacy_records_by_table": legacy_counts,
        "legacy_sources_unavailable": sorted(ANHRL_SOURCE_ERRORS.keys()),
        "all_anhrl_records_returned": record_total + sum(legacy_counts.values()),
        "dataset_source": "ANHRL research and legacy tables",
        "records_by_type": record_counts,
        "outcomes_returned": outcome_total,
        "outcomes_by_type": outcome_counts,
        "note": "Counts include all fetched pages up to the configured safety cap; legacy rows are counted as records, not unique participants.",
    }


@app.get("/research/map/aggregates")
def research_map_aggregates(
    layer: str = "stroke",
    authorization: Optional[str] = Header(default=None),
):
    """Return grouped aggregates only; suppress groups smaller than ten records."""
    _require_researcher(authorization)
    layer = (layer or "stroke").lower().strip()
    allowed_types = {
        "stroke": {"stroke_predictions"},
        "dementia": {"alzheimer_predictions"},
    }
    if layer not in allowed_types:
        return {
            "aggregates": [],
            "min_group_size": 10,
            "note": "No configured aggregate layer exists for this request.",
        }

    query = urlencode({
        "select": (
            "research_id,country,african_subregion,nigeria_geopolitical_zone,"
            "state_province,assessment_type,data_json"
        ),
        "assessment_type": "in.({})".format(",".join(sorted(allowed_types[layer]))),
        "limit": "5000",
        "order": "created_at.desc",
    })
    rows = _supabase_rest(
        "neurohealth_research_records", "GET", query=query,
        prefer="return=representation",
    ) or []

    grouped = {}
    for record in rows:
        country = str(record.get("country") or "").strip()
        province = str(record.get("state_province") or "").strip()
        area = province if country.lower() == "nigeria" and province else country
        if not area:
            continue
        record_type = record.get("assessment_type", "unknown")
        key = (country, area, record_type)
        group = grouped.setdefault(key, {
            "country": country,
            "province": province or None if country.lower() == "nigeria" else None,
            "region": record.get("african_subregion"),
            "geopolitical_zone": record.get("nigeria_geopolitical_zone"),
            "area": area,
            "record_type": record_type,
            "n": 0,
            "high_risk_n": 0,
        })
        group["n"] += 1
        data = record.get("data_json") or {}
        if isinstance(data, dict) and str(data.get("risk_level", "")).upper() == "HIGH":
            group["high_risk_n"] += 1

    min_group_size = 10
    aggregates = []
    for group in grouped.values():
        if group["n"] < min_group_size:
            continue
        group["high_risk_pct"] = round(100 * group["high_risk_n"] / group["n"], 1)
        group.pop("high_risk_n", None)
        aggregates.append(group)
    return {
        "aggregates": aggregates,
        "min_group_size": min_group_size,
        "note": "Aggregates only. Groups smaller than 10 records are suppressed. Model outputs are not disease prevalence estimates.",
    }


@app.post("/research/outcomes")
def save_research_outcome(
    payload: ResearchOutcomeCreate,
    authorization: Optional[str] = Header(default=None),
):
    """Store a verified outcome in the shared privacy-first research table."""
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])
    _require_researcher(authorization)
    research_id = payload.research_id.strip()
    outcome_type = payload.outcome_type.strip().lower()
    outcome_value = payload.outcome_value.strip()
    if not research_id.startswith("ANH-") or len(research_id) > 80:
        raise HTTPException(status_code=422, detail="A valid research ID is required.")
    if not outcome_type or len(outcome_type) > 80 or not outcome_value or len(outcome_value) > 100:
        raise HTTPException(
            status_code=422,
            detail="Outcome type and categorical outcome value are required.",
        )

    registration = _participant_registration(research_id)
    if not registration:
        raise HTTPException(
            status_code=404,
            detail="No participant registration was found for this research ID.",
        )
    row = {
        "research_id": research_id,
        "country": registration["country"],
        "african_subregion": registration.get("african_subregion"),
        "nigeria_geopolitical_zone": registration.get("nigeria_geopolitical_zone"),
        "state_province": registration.get("state_province"),
        "district_lga": registration.get("district_lga"),
        "study_site": registration.get("study_site"),
        "assessment_type": "verified_outcome",
        "data_json": {},
        "observed_outcome_json": {
            "outcome_type": outcome_type,
            "outcome_value": outcome_value,
            "assessed_at": payload.assessed_at.isoformat() if payload.assessed_at else None,
            "label_source": (payload.label_source or "")[:100] or None,
            "verified_by_code": (payload.verified_by_code or "")[:80] or None,
        },
    }
    _supabase_rest(
        "neurohealth_research_records", "POST", [row], prefer="return=minimal"
    )
    return {
        "saved": True,
        "research_id": research_id,
        "outcome_type": outcome_type,
        "note": "Use verified study outcomes for model evaluation; do not treat model predictions as ground-truth labels.",
    }



# ═══════════════════════════════════════════════════════════════════════
# LONGITUDINAL NEUROHEALTH FOLLOW-UP
# Additive research workflow. Existing stroke and cognitive prediction
# endpoints above are intentionally unchanged.
# ═══════════════════════════════════════════════════════════════════════

LONGITUDINAL_ENROLMENT_STATUSES = {
    "active", "paused", "withdrawn", "completed", "lost_to_follow_up", "deceased"
}
LONGITUDINAL_VISIT_TYPES = {"baseline", "follow_up", "unscheduled"}
LONGITUDINAL_VISIT_STATUSES = {"completed", "partial", "missed", "rescheduled"}
LONGITUDINAL_MODULES = {"general", "stroke", "cognitive", "caregiver"}
LONGITUDINAL_CLINICAL_REVIEW_STATUSES = {
    "not_started", "pending", "reviewed", "referral_made", "urgent_referral"
}
LONGITUDINAL_EVENT_TYPES = {
    "incident_stroke", "recurrent_stroke", "transient_ischaemic_attack",
    "hospitalisation", "mild_cognitive_impairment_diagnosis",
    "dementia_syndrome_diagnosis", "other_clinical_diagnosis",
    "medication_change", "functional_decline", "functional_improvement",
    "death", "other"
}
LONGITUDINAL_VERIFICATION_STATUSES = {
    "self_reported", "caregiver_reported", "documented",
    "clinician_verified", "adjudicated"
}
LONGITUDINAL_EVENT_SOURCES = {
    "participant_report", "caregiver_report", "medical_record",
    "facility_clinician", "adjudication_panel", "health_registry", "other"
}
LONGITUDINAL_RESTRICTED_KEYS = {
    "name", "fullname", "patientname", "participantname", "email",
    "emailaddress", "phone", "phonenumber", "address", "street",
    "hospitalnumber", "nationalid", "passportnumber", "dateofbirth",
    "dob", "contactdetails", "userid", "researchid", "participantid",
    "patientid", "freetext", "narrative", "notes", "comments",
    "customnotes", "signature", "nextofkinname", "caregivername"
}


class LongitudinalEnrolmentCreate(BaseModel):
    research_id: str
    followup_consent_confirmed: bool
    followup_consent_version: str
    consent_documented_date: date
    follow_up_interval_months: int = 6


class LongitudinalVisitCreate(BaseModel):
    research_id: str
    visit_type: str
    visit_date: date
    visit_status: str = "completed"
    modules_completed: Optional[list[str]] = None
    clinical_review_status: str = "pending"
    next_followup_due_date: Optional[date] = None
    data_json: Optional[dict] = None


class LongitudinalEventCreate(BaseModel):
    research_id: str
    event_type: str
    event_date: date
    event_value: str
    verification_status: str = "self_reported"
    event_source: str = "participant_report"
    visit_id: Optional[str] = None
    verified_by_code: Optional[str] = None
    data_json: Optional[dict] = None


class LongitudinalEnrolmentStatusUpdate(BaseModel):
    follow_up_status: str


def _longitudinal_protocol_gate():
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])


def _longitudinal_validate_research_id(research_id: str) -> str:
    value = str(research_id or "").strip()
    if not value.startswith("ANH-") or len(value) > 80:
        raise HTTPException(status_code=422, detail="A valid ANHRL research ID is required.")
    return value


def _longitudinal_enrolment(research_id: str) -> dict:
    query = urlencode({
        "select": (
            "id,research_id,country,african_subregion,nigeria_geopolitical_zone,"
            "state_province,study_site,follow_up_interval_months,follow_up_status,"
            "followup_consent_confirmed,followup_consent_version,created_at,"
            "next_followup_due_date"
        ),
        "research_id": f"eq.{research_id}",
        "limit": "1",
    })
    rows = _supabase_rest(
        "neurohealth_longitudinal_enrolments", "GET",
        query=query, prefer="return=representation"
    ) or []
    return rows[0] if rows else {}


def _longitudinal_clean_json(value, depth=0):
    """Remove direct identifiers and free-text fields before longitudinal storage."""
    if depth > 8:
        return None
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            key_text = str(key)[:100]
            normalized = re.sub(r"[^a-z0-9]", "", key_text.casefold())
            if normalized in LONGITUDINAL_RESTRICTED_KEYS or item is None:
                continue
            safe = _longitudinal_clean_json(item, depth + 1)
            if safe is not None:
                cleaned[key_text] = safe
        return cleaned
    if isinstance(value, (list, tuple)):
        return [
            _longitudinal_clean_json(item, depth + 1)
            for item in value[:500]
        ]
    if isinstance(value, str):
        return value[:500]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return None


def _longitudinal_staff(authorization: Optional[str]) -> dict:
    return _require_researcher(authorization)


@app.post("/research/longitudinal/enrolments")
def create_longitudinal_enrolment(
    payload: LongitudinalEnrolmentCreate,
    authorization: Optional[str] = Header(default=None),
):
    """Enrol an existing pseudonymous ANHRL participant for longitudinal follow-up."""
    _longitudinal_protocol_gate()
    staff = _longitudinal_staff(authorization)
    research_id = _longitudinal_validate_research_id(payload.research_id)

    if payload.followup_consent_confirmed is not True:
        raise HTTPException(
            status_code=422,
            detail="Longitudinal follow-up can only be activated after follow-up consent is documented under the approved protocol.",
        )
    consent_version = (payload.followup_consent_version or "").strip()[:80]
    if not consent_version:
        raise HTTPException(status_code=422, detail="The documented follow-up consent version is required.")
    if payload.consent_documented_date > date.today():
        raise HTTPException(status_code=422, detail="The consent documentation date cannot be in the future.")
    if not 1 <= payload.follow_up_interval_months <= 24:
        raise HTTPException(status_code=422, detail="Follow-up interval must be between 1 and 24 months.")

    registration = _participant_registration(research_id)
    if not registration:
        raise HTTPException(status_code=404, detail="No ANHRL participant registration was found for this research ID.")
    if _longitudinal_enrolment(research_id):
        raise HTTPException(status_code=409, detail="This participant is already enrolled for longitudinal follow-up.")

    row = {
        "research_id": research_id,
        "country": registration.get("country"),
        "african_subregion": registration.get("african_subregion"),
        "nigeria_geopolitical_zone": registration.get("nigeria_geopolitical_zone"),
        "state_province": registration.get("state_province"),
        "study_site": registration.get("study_site"),
        "follow_up_interval_months": payload.follow_up_interval_months,
        "follow_up_status": "active",
        "followup_consent_confirmed": True,
        "followup_consent_version": consent_version,
        "consent_documented_date": payload.consent_documented_date.isoformat(),
        "consent_confirmed_by": str(staff.get("sub", "researcher"))[:120],
        "consent_confirmed_at": datetime.now(timezone.utc).isoformat(),
        "enrolled_by": str(staff.get("sub", "researcher"))[:120],
    }
    _supabase_rest(
        "neurohealth_longitudinal_enrolments", "POST", [row],
        prefer="return=minimal"
    )
    return {
        "enrolled": True,
        "research_id": research_id,
        "follow_up_status": "active",
        "follow_up_interval_months": payload.follow_up_interval_months,
        "message": "Participant enrolled. Record each subsequent assessment as a dated visit.",
    }


@app.get("/research/longitudinal/enrolments")
def list_longitudinal_enrolments(
    authorization: Optional[str] = Header(default=None),
    follow_up_status: Optional[str] = None,
    limit: int = 500,
):
    _longitudinal_staff(authorization)
    limit = max(1, min(int(limit), 2000))
    query_parts = {
        "select": (
            "research_id,country,african_subregion,state_province,study_site,"
            "follow_up_interval_months,follow_up_status,created_at,next_followup_due_date"
        ),
        "order": "created_at.desc",
        "limit": str(limit),
    }
    if follow_up_status:
        if follow_up_status not in LONGITUDINAL_ENROLMENT_STATUSES:
            raise HTTPException(status_code=422, detail="Unsupported follow-up status.")
        query_parts["follow_up_status"] = f"eq.{follow_up_status}"
    rows = _supabase_rest(
        "neurohealth_longitudinal_enrolments", "GET",
        query=urlencode(query_parts), prefer="return=representation"
    ) or []
    return {"count": len(rows), "enrolments": rows}


@app.patch("/research/longitudinal/enrolments/{research_id}/status")
def update_longitudinal_enrolment_status(
    research_id: str,
    payload: LongitudinalEnrolmentStatusUpdate,
    authorization: Optional[str] = Header(default=None),
):
    _longitudinal_protocol_gate()
    staff = _longitudinal_staff(authorization)
    research_id = _longitudinal_validate_research_id(research_id)
    new_status = (payload.follow_up_status or "").strip().lower()
    if new_status not in LONGITUDINAL_ENROLMENT_STATUSES:
        raise HTTPException(status_code=422, detail="Unsupported follow-up status.")
    if not _longitudinal_enrolment(research_id):
        raise HTTPException(status_code=404, detail="Longitudinal enrolment was not found.")
    _supabase_rest(
        "neurohealth_longitudinal_enrolments", "PATCH",
        {
            "follow_up_status": new_status,
            "status_updated_by": str(staff.get("sub", "researcher"))[:120],
            "status_updated_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        query=urlencode({"research_id": f"eq.{research_id}"}),
        prefer="return=minimal",
    )
    return {"updated": True, "research_id": research_id, "follow_up_status": new_status}


@app.post("/research/longitudinal/visits")
def create_longitudinal_visit(
    payload: LongitudinalVisitCreate,
    authorization: Optional[str] = Header(default=None),
):
    """Store one dated visit for an enrolled participant; never overwrite prior visits."""
    _longitudinal_protocol_gate()
    staff = _longitudinal_staff(authorization)
    research_id = _longitudinal_validate_research_id(payload.research_id)
    enrolment = _longitudinal_enrolment(research_id)
    if not enrolment:
        raise HTTPException(status_code=404, detail="Participant is not enrolled for longitudinal follow-up.")
    if enrolment.get("follow_up_status") != "active":
        raise HTTPException(status_code=409, detail="This follow-up record is not active. Review the participant's follow-up status first.")
    if payload.visit_date > date.today():
        raise HTTPException(status_code=422, detail="A completed or missed visit date cannot be in the future.")

    visit_type = (payload.visit_type or "").strip().lower()
    visit_status = (payload.visit_status or "").strip().lower()
    review_status = (payload.clinical_review_status or "").strip().lower()
    if visit_type not in LONGITUDINAL_VISIT_TYPES:
        raise HTTPException(status_code=422, detail="Unsupported visit type.")
    if visit_status not in LONGITUDINAL_VISIT_STATUSES:
        raise HTTPException(status_code=422, detail="Unsupported visit status.")
    if review_status not in LONGITUDINAL_CLINICAL_REVIEW_STATUSES:
        raise HTTPException(status_code=422, detail="Unsupported clinical review status.")

    modules = sorted(set(payload.modules_completed or []))
    if any(module not in LONGITUDINAL_MODULES for module in modules):
        raise HTTPException(status_code=422, detail="Unsupported assessment module.")
    if visit_status == "completed" and not modules:
        raise HTTPException(status_code=422, detail="Select at least one completed assessment module.")
    if visit_status in {"missed", "rescheduled"} and modules:
        raise HTTPException(status_code=422, detail="Missed or rescheduled visits cannot be marked as completed modules.")
    if visit_type == "baseline" and visit_status in {"missed", "rescheduled"}:
        raise HTTPException(status_code=422, detail="A missed or rescheduled appointment cannot be the baseline assessment.")

    prior_query = urlencode({
        "select": "id,visit_type,visit_date,visit_status",
        "research_id": f"eq.{research_id}",
        "order": "visit_date.asc",
        "limit": "2000",
    })
    prior_visits = _supabase_rest(
        "neurohealth_longitudinal_visits", "GET",
        query=prior_query, prefer="return=representation"
    ) or []
    has_baseline = any(v.get("visit_type") == "baseline" and v.get("visit_status") in {"completed", "partial"} for v in prior_visits)
    if visit_type == "baseline" and has_baseline:
        raise HTTPException(status_code=409, detail="A baseline visit already exists. Add a follow-up or unscheduled visit instead.")
    if visit_type == "follow_up" and not has_baseline:
        raise HTTPException(status_code=409, detail="Record a baseline visit before adding a scheduled follow-up.")
    if visit_type == "unscheduled" and not has_baseline:
        raise HTTPException(status_code=409, detail="Record a baseline visit before adding an unscheduled follow-up.")

    next_due = payload.next_followup_due_date
    if next_due and next_due <= payload.visit_date:
        raise HTTPException(status_code=422, detail="The next follow-up date must be after this visit.")
    if next_due and (next_due - payload.visit_date).days > 730:
        raise HTTPException(status_code=422, detail="The next follow-up date cannot be more than two years after this visit.")

    clean_data = _longitudinal_clean_json(payload.data_json or {})
    if len(json.dumps(clean_data, allow_nan=False, default=str)) > 100_000:
        raise HTTPException(status_code=413, detail="Longitudinal visit data is too large.")

    visit_code = "ANHV-" + uuid.uuid4().hex.upper()
    row = {
        "visit_code": visit_code,
        "research_id": research_id,
        "visit_type": visit_type,
        "visit_date": payload.visit_date.isoformat(),
        "visit_status": visit_status,
        "modules_completed": modules,
        "clinical_review_status": review_status,
        "next_followup_due_date": next_due.isoformat() if next_due else None,
        "data_json": clean_data,
        "created_by": str(staff.get("sub", "researcher"))[:120],
    }
    _supabase_rest(
        "neurohealth_longitudinal_visits", "POST", [row],
        prefer="return=minimal"
    )
    return {
        "saved": True,
        "research_id": research_id,
        "visit_code": visit_code,
        "visit_type": visit_type,
        "visit_date": payload.visit_date.isoformat(),
        "modules_completed": modules,
        "next_followup_due_date": next_due.isoformat() if next_due else None,
    }


@app.post("/research/longitudinal/events")
def create_longitudinal_event(
    payload: LongitudinalEventCreate,
    authorization: Optional[str] = Header(default=None),
):
    """Record an event between visits with an explicit evidence/verification level."""
    _longitudinal_protocol_gate()
    staff = _longitudinal_staff(authorization)
    research_id = _longitudinal_validate_research_id(payload.research_id)
    enrolment = _longitudinal_enrolment(research_id)
    if not enrolment:
        raise HTTPException(status_code=404, detail="Participant is not enrolled for longitudinal follow-up.")
    if enrolment.get("follow_up_status") in {"withdrawn", "completed", "deceased"}:
        raise HTTPException(status_code=409, detail="New clinical events cannot be added to a closed follow-up record.")
    if payload.event_date > date.today():
        raise HTTPException(status_code=422, detail="An observed event date cannot be in the future.")

    event_type = (payload.event_type or "").strip().lower()
    event_value = (payload.event_value or "").strip()[:100]
    verification = (payload.verification_status or "").strip().lower()
    source = (payload.event_source or "").strip().lower()
    if event_type not in LONGITUDINAL_EVENT_TYPES:
        raise HTTPException(status_code=422, detail="Unsupported longitudinal event type.")
    if not event_value:
        raise HTTPException(status_code=422, detail="A short categorical event value is required.")
    if verification not in LONGITUDINAL_VERIFICATION_STATUSES:
        raise HTTPException(status_code=422, detail="Unsupported event verification status.")
    if source not in LONGITUDINAL_EVENT_SOURCES:
        raise HTTPException(status_code=422, detail="Unsupported event source.")
    verified_by = (payload.verified_by_code or "").strip()[:80] or None
    if verification in {"clinician_verified", "adjudicated"} and not verified_by:
        raise HTTPException(status_code=422, detail="A coded reviewer identifier is required for verified or adjudicated events.")

    visit_id = None
    if payload.visit_id:
        visit_id = payload.visit_id.strip()
        visit_query = urlencode({
            "select": "id",
            "id": f"eq.{visit_id}",
            "research_id": f"eq.{research_id}",
            "limit": "1",
        })
        linked = _supabase_rest(
            "neurohealth_longitudinal_visits", "GET",
            query=visit_query, prefer="return=representation"
        ) or []
        if not linked:
            raise HTTPException(status_code=404, detail="The linked visit was not found for this participant.")

    clean_data = _longitudinal_clean_json(payload.data_json or {})
    if len(json.dumps(clean_data, allow_nan=False, default=str)) > 50_000:
        raise HTTPException(status_code=413, detail="Longitudinal event data is too large.")

    row = {
        "research_id": research_id,
        "visit_id": visit_id,
        "event_type": event_type,
        "event_date": payload.event_date.isoformat(),
        "event_value": event_value,
        "verification_status": verification,
        "event_source": source,
        "verified_by_code": verified_by,
        "data_json": clean_data,
        "created_by": str(staff.get("sub", "researcher"))[:120],
    }
    _supabase_rest(
        "neurohealth_longitudinal_events", "POST", [row],
        prefer="return=minimal"
    )
    if event_type == "death" and verification in {"clinician_verified", "adjudicated"}:
        _supabase_rest(
            "neurohealth_longitudinal_enrolments", "PATCH",
            {
                "follow_up_status": "deceased",
                "status_updated_by": str(staff.get("sub", "researcher"))[:120],
                "status_updated_at": datetime.now(timezone.utc).isoformat(),
            },
            query=urlencode({"research_id": f"eq.{research_id}"}),
            prefer="return=minimal",
        )
    return {
        "saved": True,
        "research_id": research_id,
        "event_type": event_type,
        "event_date": payload.event_date.isoformat(),
        "verification_status": verification,
    }


@app.get("/research/longitudinal/timeline/{research_id}")
def get_longitudinal_timeline(
    research_id: str,
    authorization: Optional[str] = Header(default=None),
):
    _longitudinal_staff(authorization)
    research_id = _longitudinal_validate_research_id(research_id)
    enrolment = _longitudinal_enrolment(research_id)
    if not enrolment:
        raise HTTPException(status_code=404, detail="Longitudinal enrolment was not found.")

    visits = _supabase_rest(
        "neurohealth_longitudinal_visits", "GET",
        query=urlencode({
            "select": (
                "id,visit_code,visit_type,visit_date,visit_status,modules_completed,"
                "clinical_review_status,next_followup_due_date,data_json,created_at"
            ),
            "research_id": f"eq.{research_id}",
            "order": "visit_date.asc,created_at.asc",
            "limit": "2000",
        }),
        prefer="return=representation",
    ) or []
    events = _supabase_rest(
        "neurohealth_longitudinal_events", "GET",
        query=urlencode({
            "select": (
                "id,visit_id,event_type,event_date,event_value,verification_status,"
                "event_source,verified_by_code,data_json,created_at"
            ),
            "research_id": f"eq.{research_id}",
            "order": "event_date.asc,created_at.asc",
            "limit": "2000",
        }),
        prefer="return=representation",
    ) or []
    return {
        "enrolment": enrolment,
        "visit_count": len(visits),
        "event_count": len(events),
        "visits": visits,
        "events": events,
    }


@app.get("/research/longitudinal/summary")
def get_longitudinal_summary(authorization: Optional[str] = Header(default=None)):
    _longitudinal_staff(authorization)
    enrolments = _fetch_all_supabase_rows(
        "neurohealth_longitudinal_enrolments",
        "research_id,follow_up_status,follow_up_interval_months,country",
        page_size=1000,
        max_rows=100000,
    )
    visits = _fetch_all_supabase_rows(
        "neurohealth_longitudinal_visits",
        "research_id,visit_type,visit_status,modules_completed,visit_date",
        page_size=1000,
        max_rows=100000,
    )
    events = _fetch_all_supabase_rows(
        "neurohealth_longitudinal_events",
        "research_id,event_type,verification_status,event_date",
        page_size=1000,
        max_rows=100000,
    )
    enrolment_status_counts = {}
    visit_type_counts = {}
    visit_status_counts = {}
    event_type_counts = {}
    for row in enrolments:
        key = row.get("follow_up_status", "unknown")
        enrolment_status_counts[key] = enrolment_status_counts.get(key, 0) + 1
    for row in visits:
        visit_type = row.get("visit_type", "unknown")
        visit_type_counts[visit_type] = visit_type_counts.get(visit_type, 0) + 1
        visit_status = row.get("visit_status", "unknown")
        visit_status_counts[visit_status] = visit_status_counts.get(visit_status, 0) + 1
    for row in events:
        key = row.get("event_type", "unknown")
        event_type_counts[key] = event_type_counts.get(key, 0) + 1
    return {
        "unique_longitudinal_participants": len({r.get("research_id") for r in enrolments if r.get("research_id")}),
        "visit_records": len(visits),
        "event_records": len(events),
        "enrolments_by_status": enrolment_status_counts,
        "visits_by_type": visit_type_counts,
        "visits_by_status": visit_status_counts,
        "events_by_type": event_type_counts,
        "note": "Counts distinguish unique enrolled participants from repeated visit and event records. They are not disease prevalence estimates.",
    }



# ═══════════════════════════════════════════════════════════════════════
# PUBLIC SELF-SERVICE FOLLOW-UP
# A returning individual can resume their own screening history without
# creating a named patient record or joining the restricted ANHRL cohort.
# A high-entropy bearer key is issued once and stored only as an HMAC.
# ═══════════════════════════════════════════════════════════════════════

PUBLIC_FOLLOWUP_ASSESSMENT_TYPES = {"stroke", "cognitive", "combined"}
PUBLIC_FOLLOWUP_STATUSES = {"active", "withdrawn"}


class PublicFollowupEnrolmentCreate(BaseModel):
    followup_consent_confirmed: bool
    privacy_notice_version: str
    country: str
    african_subregion: Optional[str] = None
    state_province: Optional[str] = None
    preferred_language: Optional[str] = None


class PublicFollowupVisitCreate(BaseModel):
    assessment_type: str
    visit_date: Optional[date] = None
    screening_data: dict
    result_data: Optional[dict] = None
    instrument_name: Optional[str] = None
    instrument_version: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    submission_id: Optional[str] = None


def _public_followup_token_digest(token: str) -> str:
    secret = os.getenv("AUTH_SECRET", "").strip()
    if len(secret) < 32:
        raise HTTPException(
            status_code=503,
            detail="Secure return access is not configured. Please contact the platform administrator.",
        )
    return hmac.new(
        secret.encode("utf-8"),
        token.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _public_followup_profile_from_request(authorization: Optional[str]) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail="Your private return code is required to open your previous screening record.",
        )
    token = authorization.split(" ", 1)[1].strip()
    if len(token) < 40 or len(token) > 200:
        raise HTTPException(status_code=401, detail="The return code is invalid.")
    digest = _public_followup_token_digest(token)
    rows = _supabase_rest(
        "neurohealth_public_followup_profiles",
        "GET",
        query=urlencode({
            "select": (
                "id,public_code,country,african_subregion,state_province,"
                "preferred_language,follow_up_status,created_at,last_visit_at"
            ),
            "access_token_hash": f"eq.{digest}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not rows:
        raise HTTPException(
            status_code=401,
            detail="The return code was not recognised. Check the code saved after your first assessment.",
        )
    profile = rows[0]
    if profile.get("follow_up_status") != "active":
        raise HTTPException(
            status_code=403,
            detail="This follow-up record is no longer active.",
        )
    return profile


@app.post("/public/followup/enrol")
def create_public_followup_profile(payload: PublicFollowupEnrolmentCreate):
    """Create a private, pseudonymous self-service record for future public screening."""
    if payload.followup_consent_confirmed is not True:
        raise HTTPException(
            status_code=422,
            detail="Please confirm that you understand and agree to the follow-up privacy notice.",
        )
    notice_version = (payload.privacy_notice_version or "").strip()[:80]
    country = (payload.country or "").strip()[:100]
    if not notice_version:
        raise HTTPException(status_code=422, detail="The current privacy notice version is required.")
    if not country:
        raise HTTPException(status_code=422, detail="Select your country.")
    if payload.state_province and len(payload.state_province) > 100:
        raise HTTPException(status_code=422, detail="State or province is too long.")
    if payload.african_subregion and len(payload.african_subregion) > 100:
        raise HTTPException(status_code=422, detail="African subregion is too long.")

    # The bearer token contains 256 bits of random entropy. Only its keyed
    # digest is stored in Supabase; the raw token is returned once.
    access_token = secrets.token_urlsafe(32)
    token_digest = _public_followup_token_digest(access_token)
    public_code = "ANHI-" + secrets.token_hex(5).upper()
    row = {
        "public_code": public_code,
        "access_token_hash": token_digest,
        "country": country,
        "african_subregion": (payload.african_subregion or "").strip()[:100] or None,
        "state_province": (payload.state_province or "").strip()[:100] or None,
        "preferred_language": (payload.preferred_language or "").strip()[:40] or None,
        "follow_up_status": "active",
        "followup_consent_confirmed": True,
        "privacy_notice_version": notice_version,
    }
    _supabase_rest(
        "neurohealth_public_followup_profiles",
        "POST",
        [row],
        prefer="return=minimal",
    )
    return {
        "created": True,
        "public_code": public_code,
        "return_access_token": access_token,
        "token_delivery": "shown_once_to_user",
        "message": (
            "Save your private return code securely. On this device, the application can "
            "remember it only after you choose that option. You will need it to retrieve "
            "your previous screening history on another device. ANHI does not need your name "
            "or phone number for this private follow-up record."
        ),
    }


@app.get("/public/followup/me")
def get_public_followup_profile(authorization: Optional[str] = Header(default=None)):
    profile = _public_followup_profile_from_request(authorization)
    return {
        "public_code": profile.get("public_code"),
        "country": profile.get("country"),
        "african_subregion": profile.get("african_subregion"),
        "state_province": profile.get("state_province"),
        "preferred_language": profile.get("preferred_language"),
        "follow_up_status": profile.get("follow_up_status"),
        "created_at": profile.get("created_at"),
        "last_visit_at": profile.get("last_visit_at"),
    }


@app.post("/public/followup/visits")
def create_public_followup_visit(
    payload: PublicFollowupVisitCreate,
    authorization: Optional[str] = Header(default=None),
):
    """Save one module assessment into a visit; multiple modules can share one encounter."""
    profile = _public_followup_profile_from_request(authorization)
    assessment_type = (payload.assessment_type or "").strip().lower()
    if assessment_type not in {"stroke", "cognitive"}:
        raise HTTPException(status_code=422, detail="Choose stroke or cognitive screening.")
    visit_date = payload.visit_date or date.today()
    if visit_date > date.today():
        raise HTTPException(status_code=422, detail="The assessment date cannot be in the future.")

    clean_screening = _public_clean_value(payload.screening_data or {})
    clean_result = _public_clean_value(payload.result_data or {})
    if not isinstance(clean_screening, dict) or not clean_screening:
        raise HTTPException(status_code=422, detail="Screening responses are required.")
    body_size = len(json.dumps(
        {"screening": clean_screening, "result": clean_result},
        allow_nan=False, default=str,
    ))
    if body_size > 30000:
        raise HTTPException(status_code=413, detail="The screening record is too large.")

    submission_id = (payload.submission_id or "").strip()
    if submission_id:
        try:
            submission_id = str(uuid.UUID(submission_id))
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(status_code=422, detail="Submission ID must be a valid UUID.")
        prior_submission = _supabase_rest(
            "neurohealth_public_followup_assessments",
            "GET",
            query=urlencode({
                "select": "assessment_code,visit_id,visit_number,visit_type,visit_date,assessment_type,attempt_number",
                "public_profile_id": f"eq.{profile['id']}",
                "submission_id": f"eq.{submission_id}",
                "limit": "1",
            }),
            prefer="return=representation",
        ) or []
        if prior_submission:
            return {
                "saved": True,
                "duplicate_submission": True,
                **prior_submission[0],
                "message": "This assessment was already saved. Your visit history has not been duplicated.",
            }

    prior_visits = _supabase_rest(
        "neurohealth_public_followup_visits",
        "GET",
        query=urlencode({
            "select": "id,visit_code,visit_number,visit_type,visit_date,modules_completed",
            "public_profile_id": f"eq.{profile['id']}",
            "order": "visit_number.desc",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []

    current_visit = None
    if prior_visits:
        latest = prior_visits[0]
        last_date = date.fromisoformat(str(latest.get("visit_date"))[:10])
        if visit_date < last_date:
            raise HTTPException(
                status_code=409,
                detail="This assessment date is earlier than your most recent visit. Contact support if a previous visit needs correction.",
            )
        if visit_date == last_date:
            # A person may complete stroke and cognitive assessments during
            # the same encounter. Add the module to that visit, not a new visit.
            current_visit = latest
            visit_number = int(latest.get("visit_number", 0))
            visit_type = latest.get("visit_type", "follow_up")
        else:
            visit_number = int(latest.get("visit_number", 0)) + 1
            visit_type = "follow_up"
    else:
        visit_number = 1
        visit_type = "baseline"

    if current_visit is None:
        visit_code = "ANHI-V-" + uuid.uuid4().hex[:16].upper()
        created_visits = _supabase_rest(
            "neurohealth_public_followup_visits",
            "POST",
            [{
                "visit_code": visit_code,
                "public_profile_id": profile["id"],
                "visit_number": visit_number,
                "visit_type": visit_type,
                "visit_date": visit_date.isoformat(),
                "modules_completed": [assessment_type],
            }],
            prefer="return=representation",
        ) or []
        if not created_visits:
            raise HTTPException(status_code=502, detail="The visit could not be created.")
        current_visit = created_visits[0]
    else:
        modules = sorted(set(current_visit.get("modules_completed") or []) | {assessment_type})
        _supabase_rest(
            "neurohealth_public_followup_visits",
            "PATCH",
            {"modules_completed": modules},
            query=urlencode({"id": f"eq.{current_visit['id']}"}),
            prefer="return=minimal",
        )

    attempts = _supabase_rest(
        "neurohealth_public_followup_assessments",
        "GET",
        query=urlencode({
            "select": "attempt_number",
            "public_profile_id": f"eq.{profile['id']}",
            "visit_id": f"eq.{current_visit['id']}",
            "assessment_type": f"eq.{assessment_type}",
            "order": "attempt_number.desc",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    attempt_number = int(attempts[0].get("attempt_number", 0)) + 1 if attempts else 1
    assessment_code = "ANHI-A-" + uuid.uuid4().hex[:16].upper()
    assessment_row = {
        "assessment_code": assessment_code,
        "public_profile_id": profile["id"],
        "visit_id": current_visit["id"],
        "visit_number": visit_number,
        "visit_type": visit_type,
        "visit_date": visit_date.isoformat(),
        "assessment_type": assessment_type,
        "attempt_number": attempt_number,
        "screening_data_json": clean_screening,
        "result_data_json": clean_result if isinstance(clean_result, dict) else {},
        "instrument_name": (payload.instrument_name or "").strip()[:120] or None,
        "instrument_version": (payload.instrument_version or "").strip()[:80] or None,
        "model_name": (payload.model_name or "").strip()[:120] or None,
        "model_version": (payload.model_version or "").strip()[:80] or None,
        "submission_id": submission_id or None,
    }
    _supabase_rest(
        "neurohealth_public_followup_assessments",
        "POST",
        [assessment_row],
        prefer="return=minimal",
    )
    _supabase_rest(
        "neurohealth_public_followup_profiles",
        "PATCH",
        {"last_visit_at": visit_date.isoformat()},
        query=urlencode({"id": f"eq.{profile['id']}"}),
        prefer="return=minimal",
    )

    return {
        "saved": True,
        "duplicate_submission": False,
        "public_code": profile.get("public_code"),
        "visit_code": current_visit.get("visit_code"),
        "visit_id": current_visit.get("id"),
        "assessment_code": assessment_code,
        "visit_number": visit_number,
        "visit_type": visit_type,
        "visit_date": visit_date.isoformat(),
        "assessment_type": assessment_type,
        "attempt_number": attempt_number,
        "modules_completed": sorted(set(current_visit.get("modules_completed") or []) | {assessment_type}),
        "message": (
            "Your first screening visit has been saved as your baseline."
            if visit_type == "baseline"
            else "Welcome back. This visit has been saved as a follow-up and linked to your previous record."
        ),
    }


@app.get("/public/followup/timeline")
def get_public_followup_timeline(authorization: Optional[str] = Header(default=None)):
    profile = _public_followup_profile_from_request(authorization)
    visits = _supabase_rest(
        "neurohealth_public_followup_visits",
        "GET",
        query=urlencode({
            "select": "id,visit_code,visit_number,visit_type,visit_date,modules_completed,created_at",
            "public_profile_id": f"eq.{profile['id']}",
            "order": "visit_number.asc",
            "limit": "200",
        }),
        prefer="return=representation",
    ) or []
    assessments = _supabase_rest(
        "neurohealth_public_followup_assessments",
        "GET",
        query=urlencode({
            "select": (
                "assessment_code,visit_id,visit_number,visit_type,visit_date,assessment_type,"
                "attempt_number,screening_data_json,result_data_json,instrument_name,"
                "instrument_version,model_name,model_version,created_at"
            ),
            "public_profile_id": f"eq.{profile['id']}",
            "order": "visit_number.asc,created_at.asc",
            "limit": "500",
        }),
        prefer="return=representation",
    ) or []
    by_visit = {}
    for assessment in assessments:
        by_visit.setdefault(assessment.get("visit_id"), []).append(assessment)
    for visit in visits:
        visit["assessments"] = by_visit.get(visit.get("id"), [])
    return {
        "public_code": profile.get("public_code"),
        "visit_count": len(visits),
        "assessment_count": len(assessments),
        "visits": visits,
        "note": (
            "These are screening records over time, not medical diagnoses. "
            "Stroke and cognitive modules completed during the same encounter are grouped "
            "under one visit. Changes between scores require interpretation in clinical context."
        ),
    }


@app.post("/public/followup/withdraw")
def withdraw_public_followup_record(authorization: Optional[str] = Header(default=None)):
    profile = _public_followup_profile_from_request(authorization)
    _supabase_rest(
        "neurohealth_public_followup_profiles",
        "PATCH",
        {
            "follow_up_status": "withdrawn",
            "access_token_hash": None,
            "withdrawn_at": datetime.now(timezone.utc).isoformat(),
        },
        query=urlencode({"id": f"eq.{profile['id']}"}),
        prefer="return=minimal",
    )
    return {
        "withdrawn": True,
        "message": (
            "Further self-service follow-up has been disabled. Previously stored records "
            "remain subject to the published retention and deletion policy."
        ),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
