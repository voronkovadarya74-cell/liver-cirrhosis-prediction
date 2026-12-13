import json
from pathlib import Path
from typing import Literal, cast

import pandas as pd
import shap
from catboost import CatBoostClassifier
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import create_medical_features, make_catboost_preprocessor

MODELS_DIR = Path("models")
meta = json.loads((MODELS_DIR / "cirrhosis_catboost_meta.json").read_text(encoding="utf-8"))

model = CatBoostClassifier()
model.load_model(str(MODELS_DIR / "cirrhosis_catboost_model.cbm"))
explainer = shap.TreeExplainer(model)

FEATURE_ORDER: list[str] = meta.get("feature_order") or list(model.feature_names_ or [])

_sample_raw = pd.DataFrame([{
    "Drug": "Placebo", "Age": 18000, "Sex": "F", "Ascites": "N",
    "Hepatomegaly": "N", "Spiders": "N", "Edema": "N", "Bilirubin": 1.0,
    "Cholesterol": 200.0, "Albumin": 3.5, "Copper": 50, "Alk_Phos": 1000.0,
    "SGOT": 100.0, "Tryglicerides": 100, "Platelets": 250, "Prothrombin": 10.5,
    "Stage": 2,
}])
_sample_fe = create_medical_features(_sample_raw, **meta["feature_params"])

pipe_catboost = Pipeline([
    ("feat_gen", FunctionTransformer(create_medical_features, kw_args=meta["feature_params"])),
    ("preprocessor", make_catboost_preprocessor(df=_sample_fe)),
    ("clf", model),
])
pipe_catboost[:-1].fit(_sample_raw)


app = FastAPI(title="Cirrhosis Risk CDSS API", version="1.0.0")

class PatientInput(BaseModel):
    Drug: Literal["D-penicillamine", "Placebo"]
    Age: int = Field(..., gt=0, description="Возраст в днях")
    Sex: Literal["M", "F"]
    Ascites: Literal["Y", "N"]
    Hepatomegaly: Literal["Y", "N"]
    Spiders: Literal["Y", "N"]
    Edema: Literal["N", "S", "Y"]
    Bilirubin: float = Field(..., gt=0)
    Cholesterol: float = Field(..., gt=0)
    Albumin: float = Field(..., gt=0)
    Copper: float = Field(..., ge=0)
    Alk_Phos: float = Field(..., gt=0)
    SGOT: float = Field(..., gt=0)
    Tryglicerides: float = Field(..., gt=0)
    Platelets: float = Field(..., gt=0)
    Prothrombin: float = Field(..., gt=0)
    Stage: Literal[1, 2, 3, 4]


class PredictionResponse(BaseModel):
    risk_probability: float
    threshold_f2: float
    high_risk_alert: bool
    mayo_score: float
    albi_score: float
    clinical_recommendation: str
    shap_contributions: dict[str, float]


@app.post("/predict", response_model=PredictionResponse)
def predict_risk(patient: PatientInput) -> PredictionResponse:
    raw_df = pd.DataFrame([patient.model_dump()])

    # Прогноз через Pipeline
    prob = float(pipe_catboost.predict_proba(raw_df)[:, 1][0])
    is_high_risk = prob >= meta["threshold"]

    # Получаем трансформированные признаки для SHAP и вывода шкал 
    processed_df = cast(pd.DataFrame, pipe_catboost[:-1].transform(raw_df))[FEATURE_ORDER]

    sv = explainer.shap_values(processed_df)[0]
    shap_dict = {feat: round(float(val), 4) for feat, val in zip(FEATURE_ORDER, sv)}

    recommendation = (
        "ВЫСОКИЙ РИСК: перевести в группу приоритетного мониторинга и оценить показания к трансплантации."
        if is_high_risk
        else "СТАНДАРТНЫЙ РИСК: продолжить плановую консервативную терапию."
    )

    return PredictionResponse(
        risk_probability=round(prob, 4),
        threshold_f2=round(meta["threshold"], 4),
        high_risk_alert=is_high_risk,
        mayo_score=round(float(processed_df["Mayo_score_cont"].iloc[0]), 2),
        albi_score=round(float(processed_df["Albi_score_cont"].iloc[0]), 2),
        clinical_recommendation=recommendation,
        shap_contributions=shap_dict,
    )
