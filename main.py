"""
African NeuroHealth Intelligence — FastAPI Backend
Loads your trained .pkl models and serves predictions to the HTML frontend.
Deploy on Render (free tier) at: https://africanneurohealth-api-jhke.onrender.com
"""

from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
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
from datetime import datetime, timezone, timedelta, date
from threading import Lock

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError, InvalidHashError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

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




class ParticipantSelfRegistrationRequest(BaseModel):
    email: str
    requested_pathways: list[str] = Field(default_factory=list)


class ParticipantSelfRegistrationVerify(BaseModel):
    email: str
    verification_code: str


class ParticipantStaffRegistration(BaseModel):
    age: Optional[int] = None
    sex: Optional[str] = None
    site_id: Optional[str] = None
    existing_participant_code: Optional[str] = None
    legacy_research_id: Optional[str] = None
    duplicate_check_completed: bool = False
    requested_pathways: list[str] = Field(default_factory=list)


class ParticipantActivateRequest(BaseModel):
    participant_code: str
    activation_code: str
    password: str


class ParticipantLoginRequest(BaseModel):
    participant_code: str
    password: str


class ParticipantProfileUpdate(BaseModel):
    profile_data: dict
    update_reason: Optional[str] = None


class ParticipantEmailContactRequest(BaseModel):
    email: str


class ParticipantEmailContactVerify(BaseModel):
    contact_id: str
    verification_code: str


class ParticipantRecoveryRequest(BaseModel):
    email: str


class ParticipantRecoveryConfirm(BaseModel):
    email: str
    recovery_code: str
    new_password: str

class ParticipantStaffCredentialIssue(BaseModel):
    identity_verified: bool
    verification_method: str
    reason: str


class ParticipantStaffRecoveryConfirm(BaseModel):
    participant_code: str
    recovery_code: str
    new_password: str



class ParticipantPathwayEnrolmentRequest(BaseModel):
    pathway_code: str
    consent_confirmed: bool
    consent_version: str
    consent_date: Optional[str] = None
    approved_data_use_scopes: list[str] = Field(default_factory=list)
    follow_up_permission: bool = False
    data_sharing_permission: bool = False
    cohort_id: Optional[str] = None


class ParticipantFollowUpScheduleRequest(BaseModel):
    follow_up_sequence: int
    planned_due_date: str




class ParticipantSelfRegistrationRequest(BaseModel):
    email: str
    requested_pathways: list[str] = Field(default_factory=list)


class ParticipantSelfRegistrationVerify(BaseModel):
    email: str
    verification_code: str


class ParticipantStaffRegistration(BaseModel):
    age: Optional[int] = None
    sex: Optional[str] = None
    site_id: Optional[str] = None
    requested_pathways: list[str] = Field(default_factory=list)


class ParticipantActivateRequest(BaseModel):
    participant_code: str
    activation_code: str
    password: str


class ParticipantLoginRequest(BaseModel):
    participant_code: str
    password: str


class ParticipantProfileUpdate(BaseModel):
    profile_data: dict
    update_reason: Optional[str] = None


class ParticipantRecoveryRequest(BaseModel):
    email: str


class ParticipantRecoveryConfirm(BaseModel):
    email: str
    recovery_code: str
    new_password: str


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




# ── Longitudinal ANHI participant accounts ──────────────────────────────
# Participant accounts are separate from researcher/admin authentication.
# Contact encryption and password hashing are backend-only operations.
_PARTICIPANT_PASSWORD_HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2)
_PARTICIPANT_RATE_LIMIT: dict[str, list[float]] = {}
_PARTICIPANT_RATE_LOCK = Lock()
_PARTICIPANT_PROFILE_DENY_KEYS = {
    "name", "fullname", "firstname", "lastname", "patientname", "participantname",
    "email", "emailaddress", "phone", "phonenumber", "mobile", "address", "street",
    "hospitalnumber", "hospitalid", "nationalid", "nationalidnumber", "nin", "passportnumber",
    "dateofbirth", "birthdate", "dob", "phoneno", "mobileno", "telephone", "telephonenumber",
    "residentialaddress", "streetaddress", "contactperson", "contactdetails", "nextofkin",
    "emergencycontact", "password", "activationcode",
    "recoverycode", "token", "participantcode", "participantid", "userid"
}
_PARTICIPANT_ALLOWED_PATHWAYS = {"stroke", "cognitive"}
_PARTICIPANT_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _participant_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _participant_rate_limit(key: str, limit: int = 8, window_seconds: int = 900) -> None:
    now = time.monotonic()
    with _PARTICIPANT_RATE_LOCK:
        attempts = [stamp for stamp in _PARTICIPANT_RATE_LIMIT.get(key, []) if now - stamp < window_seconds]
        if len(attempts) >= limit:
            raise HTTPException(status_code=429, detail="Too many attempts. Please try again later.")
        attempts.append(now)
        _PARTICIPANT_RATE_LIMIT[key] = attempts


def _participant_contact_keys() -> tuple[bytes, bytes]:
    configured = os.getenv("PARTICIPANT_CONTACT_ENCRYPTION_KEY", "").strip()
    if len(configured) < 32:
        raise HTTPException(
            status_code=503,
            detail="Participant contact protection is not configured. Set PARTICIPANT_CONTACT_ENCRYPTION_KEY on the backend.",
        )
    material = configured.encode("utf-8")
    encryption_key = hashlib.sha256(b"ANHI/contact-encryption/v1/" + material).digest()
    lookup_key = hashlib.sha256(b"ANHI/contact-lookup/v1/" + material).digest()
    return encryption_key, lookup_key


def _participant_normalize_email(value: str) -> str:
    email = (value or "").strip().lower()
    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    return email


def _participant_contact_hmac(email: str) -> str:
    _, lookup_key = _participant_contact_keys()
    return _b64url(hmac.new(lookup_key, email.encode("utf-8"), hashlib.sha256).digest())


def _participant_encrypt_contact(email: str) -> str:
    encryption_key, _ = _participant_contact_keys()
    nonce = secrets.token_bytes(12)
    encrypted = AESGCM(encryption_key).encrypt(nonce, email.encode("utf-8"), b"ANHI-contact-v1")
    return "\\x" + (b"ANHI1" + nonce + encrypted).hex()


def _participant_decrypt_contact(value: str) -> str:
    encryption_key, _ = _participant_contact_keys()
    text = str(value or "")
    if text.startswith("\\x"):
        text = text[2:]
    raw = bytes.fromhex(text)
    if not raw.startswith(b"ANHI1") or len(raw) < 34:
        raise ValueError("Unsupported participant contact ciphertext.")
    return AESGCM(encryption_key).decrypt(raw[5:17], raw[17:], b"ANHI-contact-v1").decode("utf-8")


def _participant_secret_hash(purpose: str, value: str, context: str = "") -> str:
    secret = _auth_secret()
    message = f"ANHI/{purpose}/v1/{context}/{value}".encode("utf-8")
    return _b64url(hmac.new(secret, message, hashlib.sha256).digest())


def _participant_new_code() -> str:
    chars = "".join(secrets.choice(_PARTICIPANT_CODE_ALPHABET) for _ in range(12))
    return "ANH-" + "-".join((chars[:4], chars[4:8], chars[8:]))


def _participant_new_activation_code() -> str:
    return secrets.token_urlsafe(12)


def _participant_hash_password(password: str) -> str:
    if not 12 <= len(password) <= 200:
        raise HTTPException(status_code=422, detail="Choose a password between 12 and 200 characters.")
    return _PARTICIPANT_PASSWORD_HASHER.hash(password)


def _participant_verify_password(password: str, encoded: str) -> bool:
    if not encoded or not str(encoded).startswith("$argon2id$"):
        return False
    try:
        return _PARTICIPANT_PASSWORD_HASHER.verify(encoded, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError, ValueError):
        return False


def _participant_event(account_id: str, event_type: str, source_role: str, safe_metadata: Optional[dict] = None) -> None:
    _supabase_rest(
        "anhi_participant_account_events",
        "POST",
        [{
            "account_id": account_id,
            "event_type": event_type,
            "source_role": source_role,
            "safe_metadata": safe_metadata or {},
        }],
        prefer="return=minimal",
    )


def _participant_create_code() -> str:
    # Check before insert to avoid ordinary collisions. The database unique
    # constraint remains the final concurrency-safe guard.
    for _ in range(12):
        code = _participant_new_code()
        rows = _supabase_rest(
            "anhi_participants", "GET",
            query=urlencode({"select": "participant_id", "participant_code": f"eq.{code}", "limit": "1"}),
            prefer="return=representation",
        ) or []
        if not rows:
            return code
    raise HTTPException(status_code=503, detail="A participant identifier could not be generated. Please retry.")


def _participant_profile_scrub(profile: dict) -> dict:
    if not isinstance(profile, dict):
        raise HTTPException(status_code=422, detail="Profile data must be an object.")
    try:
        serialized = json.dumps(profile, allow_nan=False)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Profile data must contain valid JSON values only.")
    if len(serialized.encode("utf-8")) > 20000:
        raise HTTPException(status_code=413, detail="Shared profile is too large.")

    def inspect(value):
        if isinstance(value, dict):
            output = {}
            for key, item in value.items():
                normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
                if normalized in _PARTICIPANT_PROFILE_DENY_KEYS:
                    raise HTTPException(
                        status_code=422,
                        detail="Do not put direct identifiers, contact details, credentials, or account IDs in the shared health profile.",
                    )
                output[str(key)[:100]] = inspect(item)
            return output
        if isinstance(value, list):
            if len(value) > 300:
                raise HTTPException(status_code=422, detail="A profile list contains too many items.")
            return [inspect(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise HTTPException(status_code=422, detail="Profile data contains an unsupported value.")

    return inspect(profile)


def _participant_issue_session(account: dict, participant: dict) -> dict:
    jti = secrets.token_urlsafe(32)
    expires_seconds = 28800
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_seconds)
    _supabase_rest(
        "anhi_participant_sessions",
        "POST",
        [{
            "account_id": account["account_id"],
            "token_jti_hash": _participant_secret_hash("session-jti", jti, account["account_id"]),
            "expires_at": expires_at.isoformat(),
        }],
        prefer="return=minimal",
    )
    token = _make_token({
        "sub": participant["participant_id"],
        "participant_id": participant["participant_id"],
        "participant_code": participant["participant_code"],
        "role": "participant",
        "account_id": account["account_id"],
        "jti": jti,
    }, expires_seconds=expires_seconds)
    return {"access_token": token, "token_type": "bearer", "expires_in": expires_seconds}


def _require_participant(authorization: Optional[str]) -> dict:
    claims = _claims_from_request(authorization)
    if claims.get("role") != "participant" or not claims.get("account_id") or not claims.get("jti"):
        raise HTTPException(status_code=403, detail="A registered participant account is required.")
    session_hash = _participant_secret_hash("session-jti", str(claims["jti"]), str(claims["account_id"]))
    sessions = _supabase_rest(
        "anhi_participant_sessions", "GET",
        query=urlencode({
            "select": "participant_session_id,expires_at",
            "account_id": f"eq.{claims['account_id']}",
            "token_jti_hash": f"eq.{session_hash}",
            "revoked_at": "is.null",
            "expires_at": f"gt.{_participant_now()}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not sessions:
        raise HTTPException(status_code=401, detail="Participant session is expired or has been signed out.")
    accounts = _supabase_rest(
        "anhi_participant_accounts", "GET",
        query=urlencode({
            "select": "account_id,participant_id,account_status",
            "account_id": f"eq.{claims['account_id']}",
            "participant_id": f"eq.{claims['participant_id']}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not accounts or accounts[0].get("account_status") != "active":
        raise HTTPException(status_code=401, detail="Participant account is unavailable.")
    participant = _supabase_rest(
        "anhi_participants", "GET",
        query=urlencode({
            "select": "participant_id,participant_code,registry_status",
            "participant_id": f"eq.{claims['participant_id']}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not participant or participant[0].get("registry_status") in {"deceased", "closed"}:
        raise HTTPException(status_code=403, detail="This participant record is not available for sign-in.")
    return {**claims, "account": accounts[0], "participant": participant[0]}


def _participant_current_profile(participant_id: str) -> dict:
    rows = _supabase_rest(
        "anhi_participant_profile_versions", "GET",
        query=urlencode({
            "select": "profile_version_id,profile_schema_version,profile_data,effective_from,created_at",
            "participant_id": f"eq.{participant_id}",
            "effective_to": "is.null",
            "order": "effective_from.desc",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    return rows[0] if rows else {}


def _participant_pathway_summary(participant_id: str) -> list:
    enrolments = _supabase_rest(
        "anhi_pathway_enrolments", "GET",
        query=urlencode({
            "select": "pathway_enrolment_id,pathway_code,enrolment_date,eligibility_status,participation_status,status_effective_date,protocol_version",
            "participant_id": f"eq.{participant_id}",
            "order": "enrolment_date.asc",
            "limit": "20",
        }),
        prefer="return=representation",
    ) or []
    result = []
    for enrolment in enrolments:
        followups = _supabase_rest(
            "anhi_follow_up_schedule", "GET",
            query=urlencode({
                "select": "follow_up_id,follow_up_sequence,planned_due_date,follow_up_status,completed_visit_pathway_id,status_reason_code",
                "pathway_enrolment_id": f"eq.{enrolment['pathway_enrolment_id']}",
                "order": "planned_due_date.asc",
                "limit": "100",
            }),
            prefer="return=representation",
        ) or []
        result.append({**enrolment, "follow_ups": followups})
    return result


def _participant_insert_account(participant: dict, registration_method: str, staff_code: Optional[str],
                                verification_method: str, verification_status: str,
                                activation_code: str, encrypted_contact: Optional[str] = None,
                                contact_hmac: Optional[str] = None) -> dict:
    account_rows = _supabase_rest(
        "anhi_participant_accounts", "POST",
        [{
            "participant_id": participant["participant_id"],
            "account_status": "pending_activation",
            "registration_method": registration_method,
            "registered_by_staff_code": staff_code,
            "verification_method": verification_method,
            "verification_status": verification_status,
            "activation_code_hash": _participant_secret_hash("activation", activation_code, participant["participant_id"]),
            "activation_expires_at": (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(),
        }],
        prefer="return=representation",
    ) or []
    if not account_rows:
        raise HTTPException(status_code=502, detail="Participant account could not be created.")
    account = account_rows[0]
    if encrypted_contact and contact_hmac:
        try:
            _supabase_rest(
                "anhi_participant_contacts", "POST",
                [{
                    "participant_id": participant["participant_id"],
                    "contact_type": "email",
                    "encrypted_contact_value": encrypted_contact,
                    "contact_lookup_hmac": contact_hmac,
                    "is_primary": True,
                    "verification_status": "verified" if verification_status == "verified" else "pending",
                    "verified_at": _participant_now() if verification_status == "verified" else None,
                }],
                prefer="return=minimal",
            )
        except Exception:
            _supabase_rest(
                "anhi_participant_accounts", "DELETE",
                query=urlencode({"account_id": f"eq.{account['account_id']}"}),
                prefer="return=minimal",
            )
            raise
    _participant_event(account["account_id"], "registration_created", "participant" if registration_method == "self_service" else "researcher",
                       {"registration_method": registration_method, "verification_status": verification_status})
    return account


def _participant_issue_recovery(email: str, contact_row: dict) -> bool:
    matches = _supabase_rest(
        "anhi_participant_accounts", "GET",
        query=urlencode({
            "select": "account_id,participant_id,account_status",
            "participant_id": f"eq.{contact_row['participant_id']}",
            "account_status": "in.(active,locked)",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if len(matches) != 1:
        return False
    account = matches[0]
    code = secrets.token_urlsafe(12)
    _supabase_rest(
        "anhi_participant_accounts", "PATCH",
        {
            "password_reset_code_hash": _participant_secret_hash("password-reset", code, account["account_id"]),
            "password_reset_expires_at": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
            "password_reset_attempts": 0,
        },
        query=urlencode({"account_id": f"eq.{account['account_id']}"}),
        prefer="return=minimal",
    )
    participants = _supabase_rest(
        "anhi_participants", "GET",
        query=urlencode({"select": "participant_code", "participant_id": f"eq.{account['participant_id']}", "limit": "1"}),
        prefer="return=representation",
    ) or []
    if not participants:
        return False
    sent = _send_anhrl_email(
        email,
        "ANHI participant account recovery",
        "A password recovery was requested for your ANHI participant account.\n\n"
        f"Participant ID: {participants[0]['participant_code']}\n"
        f"One-time recovery code: {code}\n\n"
        "This code expires in 30 minutes and can be used once. If you did not request this, you can ignore this message.",
    )
    if not sent:
        _supabase_rest(
            "anhi_participant_accounts", "PATCH",
            {"password_reset_code_hash": None, "password_reset_expires_at": None},
            query=urlencode({"account_id": f"eq.{account['account_id']}"}),
            prefer="return=minimal",
        )
    else:
        _participant_event(account["account_id"], "password_reset_requested", "system")
    return sent




# ── Participant self-service and staff-assisted account lifecycle ───────

@app.post("/participants/register/self")
def participant_self_register(payload: ParticipantSelfRegistrationRequest):
    email = _participant_normalize_email(payload.email)
    pathways = sorted(set(str(x).strip().lower() for x in payload.requested_pathways))
    if any(x not in _PARTICIPANT_ALLOWED_PATHWAYS for x in pathways):
        raise HTTPException(status_code=422, detail="Choose Stroke Health, Cognitive Health, or both.")
    contact_hmac = _participant_contact_hmac(email)
    _participant_rate_limit("self-register:" + contact_hmac, limit=4)

    existing = _supabase_rest(
        "anhi_participant_contacts", "GET",
        query=urlencode({
            "select": "participant_id",
            "contact_type": "eq.email",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "verification_status": "eq.verified",
            "limit": "2",
        }),
        prefer="return=representation",
    ) or []
    if existing:
        # Avoid revealing account existence to the browser. Send guidance only
        # to the mailbox that already passed verification.
        _send_anhrl_email(
            email,
            "ANHI account already exists",
            "An ANHI participant account is already associated with this email address. "
            "Please sign in using your ANHI Participant ID or use the password recovery option. "
            "Do not create a second participant record.",
        )
        return {"accepted": True, "message": "If this email can be used for ANHI registration, instructions have been sent."}

    pending = _supabase_rest(
        "anhi_participant_registration_requests", "GET",
        query=urlencode({
            "select": "registration_request_id,verification_expires_at",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "request_status": "eq.pending_verification",
            "expires_at": f"gt.{_participant_now()}",
            "verification_expires_at": f"gt.{_participant_now()}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if pending:
        return {"accepted": True, "message": "A verification code has already been sent. Check your email or try again after it expires."}

    request_id = str(uuid.uuid4())
    code = f"{secrets.randbelow(1000000):06d}"
    encrypted_contact = _participant_encrypt_contact(email)
    request_row = {
        "registration_request_id": request_id,
        "registration_method": "self_service",
        "verification_method": "email_otp",
        "verification_status": "pending",
        "duplicate_review_status": "pending",
        "request_status": "pending_verification",
        "contact_type": "email",
        "encrypted_contact_value": encrypted_contact,
        "contact_lookup_hmac": contact_hmac,
        "verification_code_hash": _participant_secret_hash("registration-otp", code, request_id),
        "verification_expires_at": (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
        "requested_pathways": pathways,
        "expires_at": (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(),
    }
    _supabase_rest("anhi_participant_registration_requests", "POST", [request_row], prefer="return=minimal")
    sent = _send_anhrl_email(
        email,
        "Verify your ANHI participant registration",
        "Your ANHI registration verification code is: "
        f"{code}\n\nThis code expires in 15 minutes and can be used once. "
        "Do not share it with anyone. Registration does not itself enrol you in a research study.",
    )
    if not sent:
        _supabase_rest(
            "anhi_participant_registration_requests", "DELETE",
            query=urlencode({"registration_request_id": f"eq.{request_id}"}),
            prefer="return=minimal",
        )
        raise HTTPException(status_code=503, detail="Verification email could not be sent. Please try again later.")
    return {"accepted": True, "message": "Check your email for a one-time verification code."}


@app.post("/participants/register/self/verify")
def participant_self_register_verify(payload: ParticipantSelfRegistrationVerify):
    email = _participant_normalize_email(payload.email)
    if not re.fullmatch(r"\d{6}", payload.verification_code or ""):
        raise HTTPException(status_code=422, detail="Enter the six-digit verification code.")
    contact_hmac = _participant_contact_hmac(email)
    _participant_rate_limit("self-verify:" + contact_hmac, limit=8)
    requests = _supabase_rest(
        "anhi_participant_registration_requests", "GET",
        query=urlencode({
            "select": "registration_request_id,encrypted_contact_value,contact_lookup_hmac,verification_code_hash,verification_expires_at,verification_attempts,request_status,requested_pathways,site_id",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "request_status": "eq.pending_verification",
            "expires_at": f"gt.{_participant_now()}",
            "verification_expires_at": f"gt.{_participant_now()}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not requests:
        raise HTTPException(status_code=400, detail="The verification request is invalid or expired. Start registration again.")
    request_row = requests[0]
    attempts = int(request_row.get("verification_attempts") or 0) + 1
    request_id = request_row["registration_request_id"]
    _supabase_rest(
        "anhi_participant_registration_requests", "PATCH",
        {"verification_attempts": attempts},
        query=urlencode({"registration_request_id": f"eq.{request_id}", "request_status": "eq.pending_verification"}),
        prefer="return=minimal",
    )
    expected = _participant_secret_hash("registration-otp", payload.verification_code, request_id)
    if attempts > 6 or not hmac.compare_digest(expected, str(request_row.get("verification_code_hash") or "")):
        if attempts >= 6:
            _supabase_rest(
                "anhi_participant_registration_requests", "PATCH",
                {"request_status": "expired", "verification_code_hash": None},
                query=urlencode({"registration_request_id": f"eq.{request_id}"}),
                prefer="return=minimal",
            )
        raise HTTPException(status_code=400, detail="The verification code is invalid or expired.")

    # A concurrent or legacy registration may have claimed this email after
    # the initial request. Do not create a duplicate person.
    existing = _supabase_rest(
        "anhi_participant_contacts", "GET",
        query=urlencode({
            "select": "participant_id",
            "contact_type": "eq.email",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "verification_status": "eq.verified",
            "limit": "2",
        }),
        prefer="return=representation",
    ) or []
    if existing:
        _supabase_rest(
            "anhi_participant_registration_requests", "PATCH",
            {"request_status": "rejected", "verification_code_hash": None},
            query=urlencode({"registration_request_id": f"eq.{request_id}"}),
            prefer="return=minimal",
        )
        return {"registered": False, "message": "An account already exists for this verified email. Please sign in or use password recovery."}

    participant_code = _participant_create_code()
    inserted = _supabase_rest(
        "anhi_participants", "POST",
        [{
            "participant_code": participant_code,
            "registry_status": "active",
            "status_effective_date": datetime.now(timezone.utc).date().isoformat(),
        }],
        prefer="return=representation",
    ) or []
    if not inserted:
        raise HTTPException(status_code=502, detail="Participant registration could not be completed.")
    participant = inserted[0]
    activation_code = _participant_new_activation_code()
    try:
        account = _participant_insert_account(
            participant, "self_service", None, "email_otp", "verified",
            activation_code,
            encrypted_contact=request_row["encrypted_contact_value"],
            contact_hmac=contact_hmac,
        )
        _supabase_rest(
            "anhi_participant_registration_requests", "PATCH",
            {
                "request_status": "converted",
                "verification_status": "verified",
                "verification_code_hash": None,
                "participant_id": participant["participant_id"],
                "reviewed_at": _participant_now(),
            },
            query=urlencode({"registration_request_id": f"eq.{request_id}"}),
            prefer="return=minimal",
        )
    except Exception:
        _supabase_rest(
            "anhi_participants", "DELETE",
            query=urlencode({"participant_id": f"eq.{participant['participant_id']}"}),
            prefer="return=minimal",
        )
        raise

    # The activation code is returned only to the browser session that has
    # just proved control of the email mailbox. It is one-time and short-lived.
    return {
        "registered": True,
        "participant_code": participant_code,
        "activation_code": activation_code,
        "activation_expires_in": 86400,
        "requested_pathways": request_row.get("requested_pathways") or [],
        "message": "Save your ANHI Participant ID. Activate your account and create your password. Research pathway enrolment requires separate consent and approval.",
    }


@app.post("/research/participants/accounts")
def participant_staff_assisted_register(
    payload: ParticipantStaffRegistration,
    authorization: Optional[str] = Header(default=None),
):
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])
    researcher = _require_researcher(authorization)
    if not payload.duplicate_check_completed:
        raise HTTPException(status_code=422, detail="Confirm that the participant has been checked for an existing ANHI Participant ID before creating a new record.")
    if payload.existing_participant_code:
        existing_code = payload.existing_participant_code.strip().upper()
        existing_people = _supabase_rest(
            "anhi_participants", "GET",
            query=urlencode({"select": "participant_id,participant_code", "participant_code": f"eq.{existing_code}", "limit": "1"}),
            prefer="return=representation",
        ) or []
        if existing_people:
            existing_accounts = _supabase_rest(
                "anhi_participant_accounts", "GET",
                query=urlencode({"select": "account_status", "participant_id": f"eq.{existing_people[0]['participant_id']}", "limit": "1"}),
                prefer="return=representation",
            ) or []
            return {
                "existing_account": True,
                "participant_code": existing_people[0]["participant_code"],
                "account_status": existing_accounts[0]["account_status"] if existing_accounts else "not_activated",
                "message": "This participant record already exists. Do not create another participant. Use account activation recovery or password recovery as appropriate.",
            }
        raise HTTPException(status_code=404, detail="The supplied existing ANHI Participant ID was not found.")
    legacy_research_id = (payload.legacy_research_id or "").strip().upper()
    legacy_registration = None
    if legacy_research_id:
        if not legacy_research_id.startswith("ANH-") or len(legacy_research_id) > 80:
            raise HTTPException(status_code=422, detail="Enter a valid legacy ANHRL research ID.")
        legacy_rows = _supabase_rest(
            "neurohealth_research_records", "GET",
            query=urlencode({
                "select": "research_id",
                "research_id": f"eq.{legacy_research_id}",
                "assessment_type": "eq.participant_registration",
                "limit": "1",
            }),
            prefer="return=representation",
        ) or []
        if not legacy_rows:
            raise HTTPException(status_code=404, detail="The legacy research participant record was not found.")
        legacy_registration = legacy_rows[0]
        mappings = _supabase_rest(
            "anhi_participant_source_links", "GET",
            query=urlencode({
                "select": "participant_id",
                "source_dataset_code": "eq.neurohealth_research_records",
                "source_participant_reference": f"eq.{legacy_research_id}",
                "limit": "1",
            }),
            prefer="return=representation",
        ) or []
        if mappings:
            mapped_participants = _supabase_rest(
                "anhi_participants", "GET",
                query=urlencode({"select": "participant_code,participant_id", "participant_id": f"eq.{mappings[0]['participant_id']}", "limit": "1"}),
                prefer="return=representation",
            ) or []
            mapped_accounts = _supabase_rest(
                "anhi_participant_accounts", "GET",
                query=urlencode({"select": "account_status", "participant_id": f"eq.{mappings[0]['participant_id']}", "limit": "1"}),
                prefer="return=representation",
            ) or []
            if mapped_participants:
                return {
                    "existing_account": True,
                    "participant_code": mapped_participants[0]["participant_code"],
                    "account_status": mapped_accounts[0]["account_status"] if mapped_accounts else "not_activated",
                    "legacy_research_id_linked": True,
                    "message": "This legacy participant has already been linked to an ANHI account. Do not create another participant.",
                }
            raise HTTPException(status_code=409, detail="A legacy mapping exists but its ANHI participant record could not be resolved. Contact the ANHI data administrator.")
    if payload.age is not None and not 1 <= payload.age <= 120:
        raise HTTPException(status_code=422, detail="Age must be between 1 and 120.")
    pathways = sorted(set(str(x).strip().lower() for x in payload.requested_pathways))
    if any(x not in _PARTICIPANT_ALLOWED_PATHWAYS for x in pathways):
        raise HTTPException(status_code=422, detail="Pathway choices must be stroke and/or cognitive.")
    participant_code = _participant_create_code()
    participant_rows = _supabase_rest(
        "anhi_participants", "POST",
        [{
            "participant_code": participant_code,
            "registry_status": "active",
            "status_effective_date": datetime.now(timezone.utc).date().isoformat(),
            "age_at_enrolment": payload.age,
            "age_precision": "estimated" if payload.age is not None else "unknown",
            "sex": (payload.sex or "").strip()[:20] or None,
            "enrolment_site_id": payload.site_id,
        }],
        prefer="return=representation",
    ) or []
    if not participant_rows:
        raise HTTPException(status_code=502, detail="Participant registration could not be completed.")
    participant = participant_rows[0]
    activation_code = _participant_new_activation_code()
    account = None
    source_link_created = False
    try:
        if legacy_registration:
            _supabase_rest(
                "anhi_participant_source_links", "POST",
                [{
                    "participant_id": participant["participant_id"],
                    "source_dataset_code": "neurohealth_research_records",
                    "source_participant_reference": legacy_research_id,
                    "source_cohort_reference": "legacy_participant_registration",
                    "mapping_status": "verified",
                    "verified_by_staff_code": str(researcher.get("sub", "researcher"))[:120],
                    "verified_at": _participant_now(),
                }],
                prefer="return=minimal",
            )
            source_link_created = True
        account = _participant_insert_account(
            participant, "staff_assisted", str(researcher.get("sub", "researcher"))[:120],
            "site_worker_verified", "verified", activation_code,
        )
        _participant_event(
            account["account_id"], "activation_sent", "researcher",
            {"delivery_method": "secure_in_person_handover", "requested_pathways": pathways, "duplicate_check_completed": True, "legacy_record_linked": bool(legacy_registration)},
        )
    except Exception:
        rollback_accounts = _supabase_rest(
            "anhi_participant_accounts", "GET",
            query=urlencode({"select": "account_id", "participant_id": f"eq.{participant['participant_id']}", "limit": "5"}),
            prefer="return=representation",
        ) or []
        for rollback_account in rollback_accounts:
            account_id = rollback_account["account_id"]
            _supabase_rest("anhi_participant_sessions", "DELETE", query=urlencode({"account_id": f"eq.{account_id}"}), prefer="return=minimal")
            _supabase_rest("anhi_participant_account_events", "DELETE", query=urlencode({"account_id": f"eq.{account_id}"}), prefer="return=minimal")
            _supabase_rest("anhi_participant_accounts", "DELETE", query=urlencode({"account_id": f"eq.{account_id}"}), prefer="return=minimal")
        _supabase_rest("anhi_participant_contacts", "DELETE", query=urlencode({"participant_id": f"eq.{participant['participant_id']}"}), prefer="return=minimal")
        if source_link_created:
            _supabase_rest(
                "anhi_participant_source_links", "DELETE",
                query=urlencode({"source_dataset_code": "eq.neurohealth_research_records", "source_participant_reference": f"eq.{legacy_research_id}"}),
                prefer="return=minimal",
            )
        _supabase_rest(
            "anhi_participants", "DELETE",
            query=urlencode({"participant_id": f"eq.{participant['participant_id']}"}),
            prefer="return=minimal",
        )
        raise
    return {
        "participant_id": participant["participant_id"],
        "participant_code": participant_code,
        "activation_code": activation_code,
        "activation_expires_in": 86400,
        "requested_pathways": pathways,
        "message": "Give the participant their ID and one-time activation code through the approved private handover process. Do not ask for or record their permanent password.",
    }


@app.post("/participants/activate")
def participant_activate(payload: ParticipantActivateRequest):
    code = payload.participant_code.strip().upper()
    if not re.fullmatch(r"ANH-[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}", code):
        raise HTTPException(status_code=401, detail="Participant ID or activation code is invalid.")
    _participant_rate_limit("activate:" + code, limit=8)
    participants = _supabase_rest(
        "anhi_participants", "GET",
        query=urlencode({"select": "participant_id,participant_code,registry_status", "participant_code": f"eq.{code}", "limit": "1"}),
        prefer="return=representation",
    ) or []
    if not participants:
        raise HTTPException(status_code=401, detail="Participant ID or activation code is invalid.")
    participant = participants[0]
    accounts = _supabase_rest(
        "anhi_participant_accounts", "GET",
        query=urlencode({
            "select": "account_id,participant_id,account_status,activation_code_hash,activation_expires_at",
            "participant_id": f"eq.{participant['participant_id']}",
            "account_status": "eq.pending_activation",
            "activation_expires_at": f"gt.{_participant_now()}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not accounts:
        raise HTTPException(status_code=401, detail="Participant ID or activation code is invalid or expired.")
    account = accounts[0]
    expected = _participant_secret_hash("activation", payload.activation_code, participant["participant_id"])
    if not hmac.compare_digest(expected, str(account.get("activation_code_hash") or "")):
        raise HTTPException(status_code=401, detail="Participant ID or activation code is invalid or expired.")
    password_hash = _participant_hash_password(payload.password)
    activated = _supabase_rest(
        "anhi_participant_accounts", "PATCH",
        {
            "account_status": "active",
            "password_hash": password_hash,
            "password_hash_algorithm": "argon2id",
            "activation_code_hash": None,
            "activation_expires_at": None,
            "activation_used_at": _participant_now(),
            "activated_at": _participant_now(),
            "password_changed_at": _participant_now(),
            "failed_login_attempts": 0,
            "locked_until": None,
        },
        query=urlencode({
            "account_id": f"eq.{account['account_id']}",
            "account_status": "eq.pending_activation",
            "activation_code_hash": f"eq.{account['activation_code_hash']}",
        }),
        prefer="return=representation",
    ) or []
    if not activated:
        raise HTTPException(status_code=409, detail="This activation code has already been used. Please sign in or request a new code.")
    _participant_event(account["account_id"], "activation_succeeded", "participant")
    active_account = {**account, "account_status": "active"}
    session = _participant_issue_session(active_account, participant)
    return {
        **session,
        "participant": {"participant_code": participant["participant_code"]},
        "message": "Your account is active. Your shared profile can now be saved and retrieved at future logins.",
    }


@app.post("/participants/login")
def participant_login(payload: ParticipantLoginRequest):
    code = payload.participant_code.strip().upper()
    rate_key = "login:" + hashlib.sha256(code.encode("utf-8")).hexdigest()
    _participant_rate_limit(rate_key, limit=12)
    participants = _supabase_rest(
        "anhi_participants", "GET",
        query=urlencode({
            "select": "participant_id,participant_code,registry_status",
            "participant_code": f"eq.{code}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not participants:
        raise HTTPException(status_code=401, detail="Invalid Participant ID or password.")
    participant = participants[0]
    accounts = _supabase_rest(
        "anhi_participant_accounts", "GET",
        query=urlencode({
            "select": "account_id,participant_id,account_status,password_hash,password_hash_algorithm,failed_login_attempts,locked_until",
            "participant_id": f"eq.{participant['participant_id']}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not accounts:
        raise HTTPException(status_code=401, detail="Invalid Participant ID or password.")
    account = accounts[0]
    locked_until = account.get("locked_until")
    if account.get("account_status") != "active" or participant.get("registry_status") in {"deceased", "closed"}:
        raise HTTPException(status_code=401, detail="Invalid Participant ID or password.")
    if locked_until:
        try:
            lock_time = datetime.fromisoformat(locked_until.replace("Z", "+00:00"))
            if lock_time > datetime.now(timezone.utc):
                raise HTTPException(status_code=423, detail="This account is temporarily locked. Use password recovery or try again later.")
        except ValueError:
            pass
    valid = (
        account.get("password_hash_algorithm") == "argon2id"
        and _participant_verify_password(payload.password, account.get("password_hash") or "")
    )
    if not valid:
        failures = int(account.get("failed_login_attempts") or 0) + 1
        patch = {"failed_login_attempts": failures}
        if failures >= 8:
            patch["locked_until"] = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()
        _supabase_rest(
            "anhi_participant_accounts", "PATCH", patch,
            query=urlencode({"account_id": f"eq.{account['account_id']}"}),
            prefer="return=minimal",
        )
        _participant_event(account["account_id"], "login_failed", "participant", {"failure_count": failures})
        raise HTTPException(status_code=401, detail="Invalid Participant ID or password.")
    _supabase_rest(
        "anhi_participant_accounts", "PATCH",
        {"failed_login_attempts": 0, "locked_until": None, "last_login_at": _participant_now()},
        query=urlencode({"account_id": f"eq.{account['account_id']}"}),
        prefer="return=minimal",
    )
    _participant_event(account["account_id"], "login_succeeded", "participant")
    session = _participant_issue_session(account, participant)
    return {
        **session,
        "participant": {"participant_code": participant["participant_code"]},
    }


@app.post("/participants/contact/email/request")
def participant_email_contact_request(
    payload: ParticipantEmailContactRequest,
    authorization: Optional[str] = Header(default=None),
):
    claims = _require_participant(authorization)
    participant_id = claims["participant_id"]
    email = _participant_normalize_email(payload.email)
    contact_hmac = _participant_contact_hmac(email)
    _participant_rate_limit("contact-verify:" + contact_hmac, limit=4)
    duplicates = _supabase_rest(
        "anhi_participant_contacts", "GET",
        query=urlencode({
            "select": "contact_id,participant_id,verification_status",
            "contact_type": "eq.email",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "verification_status": "eq.verified",
            "limit": "2",
        }),
        prefer="return=representation",
    ) or []
    if any(row.get("participant_id") != participant_id for row in duplicates):
        raise HTTPException(status_code=409, detail="This email is already linked to another ANHI participant. Contact the ANHI support team for identity review.")
    if any(row.get("participant_id") == participant_id for row in duplicates):
        return {"accepted": True, "message": "This email is already verified on your account."}

    code = f"{secrets.randbelow(1000000):06d}"
    encrypted = _participant_encrypt_contact(email)
    existing_pending = _supabase_rest(
        "anhi_participant_contacts", "GET",
        query=urlencode({
            "select": "contact_id",
            "participant_id": f"eq.{participant_id}",
            "contact_type": "eq.email",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "verification_status": "in.(pending,failed,revoked)",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    verification_fields = {
        "encrypted_contact_value": encrypted,
        "verification_status": "pending",
        "verification_code_hash": _participant_secret_hash("contact-email-otp", code, participant_id),
        "verification_expires_at": (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
        "verification_attempts": 0,
        "is_primary": False,
    }
    if existing_pending:
        contact_id = existing_pending[0]["contact_id"]
        rows = _supabase_rest(
            "anhi_participant_contacts", "PATCH", verification_fields,
            query=urlencode({"contact_id": f"eq.{contact_id}", "participant_id": f"eq.{participant_id}"}),
            prefer="return=representation",
        ) or []
    else:
        rows = _supabase_rest(
            "anhi_participant_contacts", "POST",
            [{
                "participant_id": participant_id,
                "contact_type": "email",
                "contact_lookup_hmac": contact_hmac,
                **verification_fields,
            }],
            prefer="return=representation",
        ) or []
        contact_id = rows[0]["contact_id"] if rows else None
    if not rows:
        raise HTTPException(status_code=502, detail="Email verification could not be started.")
    sent = _send_anhrl_email(
        email,
        "Verify your ANHI account email",
        f"Your ANHI email verification code is: {code}\n\n"
        "This code expires in 15 minutes. Enter it in your signed-in ANHI account to verify this email.",
    )
    if not sent:
        _supabase_rest(
            "anhi_participant_contacts", "DELETE",
            query=urlencode({"contact_id": f"eq.{contact_id}", "participant_id": f"eq.{participant_id}"}),
            prefer="return=minimal",
        )
        raise HTTPException(status_code=503, detail="Verification email could not be sent. Please try again later.")
    return {"accepted": True, "contact_id": contact_id, "message": "A verification code has been sent to that email address."}


@app.post("/participants/contact/email/verify")
def participant_email_contact_verify(
    payload: ParticipantEmailContactVerify,
    authorization: Optional[str] = Header(default=None),
):
    claims = _require_participant(authorization)
    participant_id = claims["participant_id"]
    if not re.fullmatch(r"\d{6}", payload.verification_code or ""):
        raise HTTPException(status_code=422, detail="Enter the six-digit verification code.")
    _participant_rate_limit("contact-confirm:" + participant_id, limit=8)
    contacts = _supabase_rest(
        "anhi_participant_contacts", "GET",
        query=urlencode({
            "select": "contact_id,contact_lookup_hmac,verification_code_hash,verification_expires_at,verification_attempts,verification_status",
            "contact_id": f"eq.{payload.contact_id}",
            "participant_id": f"eq.{participant_id}",
            "verification_status": "eq.pending",
            "verification_expires_at": f"gt.{_participant_now()}",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not contacts:
        raise HTTPException(status_code=400, detail="The verification code is invalid or expired.")
    contact = contacts[0]
    attempts = int(contact.get("verification_attempts") or 0) + 1
    expected = _participant_secret_hash("contact-email-otp", payload.verification_code, participant_id)
    if attempts > 6 or not hmac.compare_digest(expected, str(contact.get("verification_code_hash") or "")):
        _supabase_rest(
            "anhi_participant_contacts", "PATCH",
            {
                "verification_attempts": attempts,
                "verification_status": "failed" if attempts >= 6 else "pending",
                "verification_code_hash": None if attempts >= 6 else contact.get("verification_code_hash"),
            },
            query=urlencode({"contact_id": f"eq.{payload.contact_id}", "participant_id": f"eq.{participant_id}"}),
            prefer="return=minimal",
        )
        raise HTTPException(status_code=400, detail="The verification code is invalid or expired.")
    # Only one verified primary email may exist for an account.
    _supabase_rest(
        "anhi_participant_contacts", "PATCH",
        {"is_primary": False, "verification_status": "revoked"},
        query=urlencode({
            "participant_id": f"eq.{participant_id}",
            "contact_type": "eq.email",
            "verification_status": "eq.verified",
            "is_primary": "eq.true",
        }),
        prefer="return=minimal",
    )
    _supabase_rest(
        "anhi_participant_contacts", "PATCH",
        {
            "verification_status": "verified",
            "verification_code_hash": None,
            "verification_expires_at": None,
            "verified_at": _participant_now(),
            "is_primary": True,
        },
        query=urlencode({
            "contact_id": f"eq.{payload.contact_id}",
            "participant_id": f"eq.{participant_id}",
            "verification_status": "eq.pending",
        }),
        prefer="return=minimal",
    )
    _participant_event(claims["account_id"], "contact_verified", "participant", {"contact_type": "email"})
    return {"verified": True, "message": "Your email is now verified and can be used for account recovery."}


@app.post("/participants/recovery/request")
def participant_recovery_request(payload: ParticipantRecoveryRequest):
    email = _participant_normalize_email(payload.email)
    contact_hmac = _participant_contact_hmac(email)
    _participant_rate_limit("recovery:" + contact_hmac, limit=4)
    contacts = _supabase_rest(
        "anhi_participant_contacts", "GET",
        query=urlencode({
            "select": "participant_id,encrypted_contact_value",
            "contact_type": "eq.email",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "verification_status": "eq.verified",
            "is_primary": "eq.true",
            "limit": "2",
        }),
        prefer="return=representation",
    ) or []
    if len(contacts) == 1:
        _participant_issue_recovery(email, contacts[0])
    # Same response whether or not an account exists, preventing enumeration.
    return {"accepted": True, "message": "If a verified ANHI account is linked to this email, recovery instructions will be sent."}


@app.post("/participants/recovery/confirm")
def participant_recovery_confirm(payload: ParticipantRecoveryConfirm):
    email = _participant_normalize_email(payload.email)
    if len(payload.recovery_code or "") < 8:
        raise HTTPException(status_code=422, detail="Enter the recovery code from your email.")
    contact_hmac = _participant_contact_hmac(email)
    _participant_rate_limit("recovery-confirm:" + contact_hmac, limit=8)
    contacts = _supabase_rest(
        "anhi_participant_contacts", "GET",
        query=urlencode({
            "select": "participant_id",
            "contact_type": "eq.email",
            "contact_lookup_hmac": f"eq.{contact_hmac}",
            "verification_status": "eq.verified",
            "is_primary": "eq.true",
            "limit": "2",
        }),
        prefer="return=representation",
    ) or []
    if len(contacts) != 1:
        raise HTTPException(status_code=400, detail="The recovery code is invalid or expired.")
    accounts = _supabase_rest(
        "anhi_participant_accounts", "GET",
        query=urlencode({
            "select": "account_id,password_reset_code_hash,password_reset_expires_at,password_reset_attempts,account_status",
            "participant_id": f"eq.{contacts[0]['participant_id']}",
            "account_status": "in.(active,locked)",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not accounts:
        raise HTTPException(status_code=400, detail="The recovery code is invalid or expired.")
    account = accounts[0]
    attempts = int(account.get("password_reset_attempts") or 0) + 1
    expected = _participant_secret_hash("password-reset", payload.recovery_code, account["account_id"])
    expiry = account.get("password_reset_expires_at")
    try:
        expires = datetime.fromisoformat(str(expiry).replace("Z", "+00:00"))
    except Exception:
        expires = datetime.fromtimestamp(0, timezone.utc)
    valid = (
        attempts <= 5
        and expires > datetime.now(timezone.utc)
        and bool(account.get("password_reset_code_hash"))
        and hmac.compare_digest(expected, str(account.get("password_reset_code_hash") or ""))
    )
    if not valid:
        _supabase_rest(
            "anhi_participant_accounts", "PATCH",
            {"password_reset_attempts": attempts},
            query=urlencode({"account_id": f"eq.{account['account_id']}"}),
            prefer="return=minimal",
        )
        raise HTTPException(status_code=400, detail="The recovery code is invalid or expired.")
    password_hash = _participant_hash_password(payload.new_password)
    reset = _supabase_rest(
        "anhi_participant_accounts", "PATCH",
        {
            "account_status": "active",
            "password_hash": password_hash,
            "password_hash_algorithm": "argon2id",
            "password_changed_at": _participant_now(),
            "password_reset_code_hash": None,
            "password_reset_expires_at": None,
            "password_reset_attempts": 0,
            "failed_login_attempts": 0,
            "locked_until": None,
        },
        query=urlencode({
            "account_id": f"eq.{account['account_id']}",
            "password_reset_code_hash": f"eq.{account['password_reset_code_hash']}",
            "password_reset_expires_at": f"gt.{_participant_now()}",
        }),
        prefer="return=representation",
    ) or []
    if not reset:
        raise HTTPException(status_code=400, detail="The recovery code has already been used or expired.")
    _supabase_rest(
        "anhi_participant_sessions", "PATCH",
        {"revoked_at": _participant_now(), "revoke_reason": "password_reset"},
        query=urlencode({"account_id": f"eq.{account['account_id']}", "revoked_at": "is.null"}),
        prefer="return=minimal",
    )
    _participant_event(account["account_id"], "password_reset_succeeded", "participant")
    return {"reset": True, "message": "Your password has been changed. Sign in using your ANHI Participant ID and new password."}


@app.get("/participants/me")
def participant_me(authorization: Optional[str] = Header(default=None)):
    participant_claims = _require_participant(authorization)
    participant_id = participant_claims["participant_id"]
    profile = _participant_current_profile(participant_id)
    return {
        "participant": {
            "participant_id": participant_id,
            "participant_code": participant_claims["participant"]["participant_code"],
            "registry_status": participant_claims["participant"]["registry_status"],
            "account_status": participant_claims["account"]["account_status"],
        },
        "profile": profile,
        "pathways": _participant_pathway_summary(participant_id),
    }


@app.get("/participants/profile")
def participant_get_profile(authorization: Optional[str] = Header(default=None)):
    claims = _require_participant(authorization)
    return {"profile": _participant_current_profile(claims["participant_id"])}


@app.put("/participants/profile")
def participant_update_profile(
    payload: ParticipantProfileUpdate,
    authorization: Optional[str] = Header(default=None),
):
    claims = _require_participant(authorization)
    participant_id = claims["participant_id"]
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])
    active_pathways = _supabase_rest(
        "anhi_pathway_enrolments", "GET",
        query=urlencode({
            "select": "pathway_enrolment_id,pathway_code",
            "participant_id": f"eq.{participant_id}",
            "participation_status": "in.(enrolled,active)",
            "limit": "10",
        }),
        prefer="return=representation",
    ) or []
    if not active_pathways:
        raise HTTPException(status_code=403, detail="Complete documented consent and enrolment in at least one ANHI pathway before saving a research health profile.")
    profile_data = _participant_profile_scrub(payload.profile_data)
    current = _participant_current_profile(participant_id)
    now = _participant_now()
    if current:
        _supabase_rest(
            "anhi_participant_profile_versions", "PATCH",
            {"effective_to": now},
            query=urlencode({"profile_version_id": f"eq.{current['profile_version_id']}", "effective_to": "is.null"}),
            prefer="return=minimal",
        )
    new_version = {
        "participant_id": participant_id,
        "profile_schema_version": os.getenv("ANHI_PROFILE_SCHEMA_VERSION", "1.0")[:40],
        "effective_from": now,
        "profile_data": profile_data,
        "updated_by_role": "participant",
        "update_reason": (payload.update_reason or "Participant profile update")[:300],
    }
    try:
        rows = _supabase_rest(
            "anhi_participant_profile_versions", "POST", [new_version],
            prefer="return=representation",
        ) or []
    except Exception:
        if current:
            _supabase_rest(
                "anhi_participant_profile_versions", "PATCH",
                {"effective_to": None},
                query=urlencode({"profile_version_id": f"eq.{current['profile_version_id']}"}),
                prefer="return=minimal",
            )
        raise
    if not rows:
        raise HTTPException(status_code=502, detail="Shared profile could not be saved.")
    _supabase_rest(
        "anhi_audit_events", "POST",
        [{
            "entity_table": "anhi_participant_profile_versions",
            "entity_id": rows[0]["profile_version_id"],
            "action": "insert",
            "actor_role": "participant",
            "actor_code": participant_id,
            "reason": (payload.update_reason or "Participant profile update")[:300],
        }],
        prefer="return=minimal",
    )
    return {"saved": True, "profile": rows[0]}


@app.get("/participants/pathways")
def participant_get_pathways(authorization: Optional[str] = Header(default=None)):
    claims = _require_participant(authorization)
    return {"pathways": _participant_pathway_summary(claims["participant_id"])}


@app.get("/participants/visits")
def participant_get_visits(
    authorization: Optional[str] = Header(default=None),
    limit: int = 50,
):
    claims = _require_participant(authorization)
    safe_limit = max(1, min(int(limit), 100))
    visits = _supabase_rest(
        "anhi_visits", "GET",
        query=urlencode({
            "select": "visit_id,visit_sequence,visit_date,visit_completion_status,site_id,created_at",
            "participant_id": f"eq.{claims['participant_id']}",
            "order": "visit_date.desc",
            "limit": str(safe_limit),
        }),
        prefer="return=representation",
    ) or []
    output = []
    for visit in visits:
        pathways = _supabase_rest(
            "anhi_visit_pathways", "GET",
            query=urlencode({
                "select": "pathway_code,pathway_assessment_type,pathway_completion_status,completed_at",
                "visit_id": f"eq.{visit['visit_id']}",
                "limit": "5",
            }),
            prefer="return=representation",
        ) or []
        output.append({**visit, "pathways": pathways})
    return {"count": len(output), "visits": output}


@app.post("/participants/logout")
def participant_logout(authorization: Optional[str] = Header(default=None)):
    claims = _require_participant(authorization)
    session_hash = _participant_secret_hash("session-jti", str(claims["jti"]), str(claims["account_id"]))
    _supabase_rest(
        "anhi_participant_sessions", "PATCH",
        {"revoked_at": _participant_now(), "revoke_reason": "participant_logout"},
        query=urlencode({
            "account_id": f"eq.{claims['account_id']}",
            "token_jti_hash": f"eq.{session_hash}",
            "revoked_at": "is.null",
        }),
        prefer="return=minimal",
    )
    return {"logged_out": True}


@app.post("/research/participants/{participant_id}/credential-code")
def participant_staff_issue_credential_code(
    participant_id: str,
    payload: ParticipantStaffCredentialIssue,
    authorization: Optional[str] = Header(default=None),
):
    researcher = _require_researcher(authorization)
    _participant_rate_limit("staff-credential-issue:" + participant_id, limit=5)
    if not payload.identity_verified:
        raise HTTPException(status_code=403, detail="The participant's identity must be verified before credential recovery.")
    method = payload.verification_method.strip().lower()
    if method not in {"in_person", "approved_document_check", "existing_site_record", "other_approved"}:
        raise HTTPException(status_code=422, detail="Choose an approved identity-verification method.")
    reason = payload.reason.strip()[:300]
    if len(reason) < 10:
        raise HTTPException(status_code=422, detail="Record a brief reason for the credential issue.")
    participants = _supabase_rest(
        "anhi_participants", "GET",
        query=urlencode({"select": "participant_id,participant_code,registry_status", "participant_id": f"eq.{participant_id}", "limit": "1"}),
        prefer="return=representation",
    ) or []
    accounts = _supabase_rest(
        "anhi_participant_accounts", "GET",
        query=urlencode({"select": "account_id,account_status", "participant_id": f"eq.{participant_id}", "limit": "1"}),
        prefer="return=representation",
    ) or []
    if not participants or not accounts:
        raise HTTPException(status_code=404, detail="Participant account was not found.")
    participant = participants[0]
    account = accounts[0]
    code = _participant_new_activation_code()
    if account["account_status"] == "pending_activation":
        _supabase_rest(
            "anhi_participant_accounts", "PATCH",
            {
                "activation_code_hash": _participant_secret_hash("activation", code, participant_id),
                "activation_expires_at": (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(),
                "activation_used_at": None,
            },
            query=urlencode({"account_id": f"eq.{account['account_id']}", "account_status": "eq.pending_activation"}),
            prefer="return=minimal",
        )
        event_type = "activation_sent"
        action = "activate"
        expires_in = 86400
    elif account["account_status"] in {"active", "locked"}:
        _supabase_rest(
            "anhi_participant_accounts", "PATCH",
            {
                "password_reset_code_hash": _participant_secret_hash("password-reset", code, account["account_id"]),
                "password_reset_expires_at": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
                "password_reset_attempts": 0,
            },
            query=urlencode({"account_id": f"eq.{account['account_id']}", "account_status": "eq.active"}),
            prefer="return=minimal",
        )
        event_type = "password_reset_requested"
        action = "reset_password"
        expires_in = 1800
    else:
        raise HTTPException(status_code=423, detail="This participant account cannot receive a recovery code.")
    _participant_event(
        account["account_id"], event_type, "researcher",
        {
            "identity_verification_method": method,
            "issued_by_staff_code": str(researcher.get("sub", "researcher"))[:120],
            "reason": reason,
            "credential_action": action,
        },
    )
    return {
        "participant_code": participant["participant_code"],
        "credential_action": action,
        "one_time_code": code,
        "expires_in": expires_in,
        "handover_instruction": "Give the code privately to the identity-verified participant. Never ask them to disclose their permanent password.",
    }


@app.post("/participants/recovery/staff-confirm")
def participant_staff_recovery_confirm(payload: ParticipantStaffRecoveryConfirm):
    code = payload.participant_code.strip().upper()
    _participant_rate_limit("staff-recovery:" + hashlib.sha256(code.encode("utf-8")).hexdigest(), limit=8)
    participants = _supabase_rest(
        "anhi_participants", "GET",
        query=urlencode({"select": "participant_id,participant_code", "participant_code": f"eq.{code}", "limit": "1"}),
        prefer="return=representation",
    ) or []
    if not participants:
        raise HTTPException(status_code=400, detail="The participant ID or recovery code is invalid or expired.")
    participant = participants[0]
    accounts = _supabase_rest(
        "anhi_participant_accounts", "GET",
        query=urlencode({
            "select": "account_id,password_reset_code_hash,password_reset_expires_at,password_reset_attempts,account_status",
            "participant_id": f"eq.{participant['participant_id']}",
            "account_status": "in.(active,locked)",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not accounts:
        raise HTTPException(status_code=400, detail="The participant ID or recovery code is invalid or expired.")
    account = accounts[0]
    attempts = int(account.get("password_reset_attempts") or 0) + 1
    expected = _participant_secret_hash("password-reset", payload.recovery_code, account["account_id"])
    try:
        expiry = datetime.fromisoformat(str(account.get("password_reset_expires_at")).replace("Z", "+00:00"))
    except Exception:
        expiry = datetime.fromtimestamp(0, timezone.utc)
    valid = (
        attempts <= 5
        and expiry > datetime.now(timezone.utc)
        and bool(account.get("password_reset_code_hash"))
        and hmac.compare_digest(expected, str(account.get("password_reset_code_hash") or ""))
    )
    if not valid:
        _supabase_rest(
            "anhi_participant_accounts", "PATCH",
            {"password_reset_attempts": attempts},
            query=urlencode({"account_id": f"eq.{account['account_id']}"}),
            prefer="return=minimal",
        )
        raise HTTPException(status_code=400, detail="The participant ID or recovery code is invalid or expired.")
    password_hash = _participant_hash_password(payload.new_password)
    updated = _supabase_rest(
        "anhi_participant_accounts", "PATCH",
        {
            "password_hash": password_hash,
            "password_hash_algorithm": "argon2id",
            "password_changed_at": _participant_now(),
            "password_reset_code_hash": None,
            "password_reset_expires_at": None,
            "password_reset_attempts": 0,
            "failed_login_attempts": 0,
            "locked_until": None,
        },
        query=urlencode({
            "account_id": f"eq.{account['account_id']}",
            "password_reset_code_hash": f"eq.{account['password_reset_code_hash']}",
            "password_reset_expires_at": f"gt.{_participant_now()}",
        }),
        prefer="return=representation",
    ) or []
    if not updated:
        raise HTTPException(status_code=400, detail="The recovery code has already been used or expired.")
    _supabase_rest(
        "anhi_participant_sessions", "PATCH",
        {"revoked_at": _participant_now(), "revoke_reason": "staff_assisted_password_reset"},
        query=urlencode({"account_id": f"eq.{account['account_id']}", "revoked_at": "is.null"}),
        prefer="return=minimal",
    )
    _participant_event(account["account_id"], "password_reset_succeeded", "participant", {"recovery_method": "staff_assisted"})
    return {"reset": True, "message": "Your password has been changed. Sign in with your ANHI Participant ID and new password."}


@app.post("/research/participants/{participant_id}/enrol-pathway")
def participant_research_enrol_pathway(
    participant_id: str,
    payload: ParticipantPathwayEnrolmentRequest,
    authorization: Optional[str] = Header(default=None),
):
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])
    researcher = _require_researcher(authorization)
    pathway = payload.pathway_code.strip().lower()
    if pathway not in _PARTICIPANT_ALLOWED_PATHWAYS:
        raise HTTPException(status_code=422, detail="Pathway must be stroke or cognitive.")
    approved_scopes = sorted(set(str(scope).strip().lower() for scope in payload.approved_data_use_scopes))
    if not approved_scopes or any(scope not in _PARTICIPANT_ALLOWED_PATHWAYS for scope in approved_scopes) or pathway not in approved_scopes:
        raise HTTPException(status_code=403, detail="Documented consent must explicitly cover the selected pathway.")
    if not payload.consent_confirmed:
        raise HTTPException(status_code=403, detail="Documented consent is required before pathway enrolment.")
    expected_consent = os.getenv("STUDY_CONSENT_VERSION", "").strip()
    expected_protocol = os.getenv("STUDY_PROTOCOL_VERSION", "").strip()
    if not expected_consent or payload.consent_version.strip() != expected_consent:
        raise HTTPException(status_code=422, detail="Consent version does not match the approved backend configuration.")
    participant_rows = _supabase_rest(
        "anhi_participants", "GET",
        query=urlencode({"select": "participant_id", "participant_id": f"eq.{participant_id}", "registry_status": "eq.active", "limit": "1"}),
        prefer="return=representation",
    ) or []
    if not participant_rows:
        raise HTTPException(status_code=404, detail="Active participant was not found.")
    existing = _supabase_rest(
        "anhi_pathway_enrolments", "GET",
        query=urlencode({
            "select": "pathway_enrolment_id",
            "participant_id": f"eq.{participant_id}",
            "pathway_code": f"eq.{pathway}",
            "participation_status": "in.(enrolled,active,suspended)",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if existing:
        raise HTTPException(status_code=409, detail="This participant is already enrolled in that pathway.")
    membership_id = None
    if payload.cohort_id:
        membership_rows = _supabase_rest(
            "anhi_participant_cohort_memberships", "GET",
            query=urlencode({
                "select": "membership_id",
                "participant_id": f"eq.{participant_id}",
                "cohort_id": f"eq.{payload.cohort_id}",
                "limit": "1",
            }),
            prefer="return=representation",
        ) or []
        if membership_rows:
            membership_id = membership_rows[0]["membership_id"]
        else:
            members = _supabase_rest(
                "anhi_participant_cohort_memberships", "POST",
                [{
                    "participant_id": participant_id,
                    "cohort_id": payload.cohort_id,
                    "eligibility_status": "eligible",
                    "eligibility_rule_version": expected_protocol,
                    "participation_status": "active",
                    "source_cohort_reference": "staff_enrolment",
                }],
                prefer="return=representation",
            ) or []
            if not members:
                raise HTTPException(status_code=502, detail="Cohort membership could not be created.")
            membership_id = members[0]["membership_id"]
    consent_date = payload.consent_date or datetime.now(timezone.utc).date().isoformat()
    try:
        date.fromisoformat(consent_date)
    except Exception:
        raise HTTPException(status_code=422, detail="Consent date must use YYYY-MM-DD.")
    consent_rows = _supabase_rest(
        "anhi_participant_consents", "POST",
        [{
            "participant_id": participant_id,
            "membership_id": membership_id,
            "consent_type": "initial",
            "consent_version": expected_consent,
            "protocol_version": expected_protocol,
            "consent_date": consent_date,
            "consent_decision": "granted",
            "approved_data_use_scopes": approved_scopes,
            "follow_up_permission": bool(payload.follow_up_permission),
            "data_sharing_permission": bool(payload.data_sharing_permission),
            "staff_witness_code": str(researcher.get("sub", "researcher"))[:120],
        }],
        prefer="return=representation",
    ) or []
    if not consent_rows:
        raise HTTPException(status_code=502, detail="Consent history could not be recorded.")
    enrolments = _supabase_rest(
        "anhi_pathway_enrolments", "POST",
        [{
            "participant_id": participant_id,
            "membership_id": membership_id,
            "pathway_code": pathway,
            "enrolment_date": datetime.now(timezone.utc).date().isoformat(),
            "eligibility_status": "eligible",
            "protocol_version": expected_protocol,
            "participation_status": "active",
            "enrolment_source": "staff_assisted",
        }],
        prefer="return=representation",
    ) or []
    if not enrolments:
        _supabase_rest(
            "anhi_participant_consents", "DELETE",
            query=urlencode({"consent_id": f"eq.{consent_rows[0]['consent_id']}"}),
            prefer="return=minimal",
        )
        raise HTTPException(status_code=502, detail="Pathway enrolment could not be completed.")
    return {"enrolled": True, "pathway": pathway, "pathway_enrolment": enrolments[0]}


@app.post("/research/pathways/{pathway_enrolment_id}/follow-ups")
def participant_schedule_follow_up(
    pathway_enrolment_id: str,
    payload: ParticipantFollowUpScheduleRequest,
    authorization: Optional[str] = Header(default=None),
):
    status = _protocol_collection_status()
    if not status["collection_enabled"]:
        raise HTTPException(status_code=423, detail=status["message"])
    researcher = _require_researcher(authorization)
    if payload.follow_up_sequence < 1 or payload.follow_up_sequence > 100:
        raise HTTPException(status_code=422, detail="Follow-up sequence must be between 1 and 100.")
    try:
        due = date.fromisoformat(payload.planned_due_date)
    except Exception:
        raise HTTPException(status_code=422, detail="Due date must use YYYY-MM-DD.")
    if due < datetime.now(timezone.utc).date():
        raise HTTPException(status_code=422, detail="A new follow-up due date cannot be in the past.")
    enrolments = _supabase_rest(
        "anhi_pathway_enrolments", "GET",
        query=urlencode({
            "select": "pathway_enrolment_id,participation_status,participant_id,membership_id,pathway_code",
            "pathway_enrolment_id": f"eq.{pathway_enrolment_id}",
            "participation_status": "in.(enrolled,active)",
            "limit": "1",
        }),
        prefer="return=representation",
    ) or []
    if not enrolments:
        raise HTTPException(status_code=404, detail="Active Stroke/Cognitive pathway enrolment was not found.")
    enrolment = enrolments[0]
    consent_filters = {
        "select": "consent_id,consent_decision,follow_up_permission,approved_data_use_scopes",
        "order": "consent_date.desc,created_at.desc",
        "limit": "1",
    }
    if enrolment.get("membership_id"):
        consent_filters["membership_id"] = f"eq.{enrolment['membership_id']}"
    else:
        consent_filters["participant_id"] = f"eq.{enrolment['participant_id']}"
    consent_rows = _supabase_rest(
        "anhi_participant_consents", "GET",
        query=urlencode(consent_filters),
        prefer="return=representation",
    ) or []
    if (
        not consent_rows
        or consent_rows[0].get("consent_decision") != "granted"
        or enrolment.get("pathway_code") not in (consent_rows[0].get("approved_data_use_scopes") or [])
        or not consent_rows[0].get("follow_up_permission")
    ):
        raise HTTPException(status_code=403, detail="Documented permission for this pathway's future follow-up is required before scheduling.")
    rows = _supabase_rest(
        "anhi_follow_up_schedule", "POST",
        [{
            "pathway_enrolment_id": pathway_enrolment_id,
            "follow_up_sequence": payload.follow_up_sequence,
            "planned_due_date": due.isoformat(),
            "follow_up_status": "scheduled",
            "recorded_by_staff_code": str(researcher.get("sub", "researcher"))[:120],
        }],
        prefer="return=representation",
    ) or []
    if not rows:
        raise HTTPException(status_code=502, detail="Follow-up could not be scheduled.")
    return {"scheduled": True, "follow_up": rows[0]}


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


# Register the additive ANHI visit API after all shared auth/storage helpers exist.
from anhi_visits import register_anhi_visit_routes
register_anhi_visit_routes(
    app,
    _supabase_rest,
    _require_participant,
    _require_researcher,
    _participant_now,
    _protocol_collection_status,
)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
