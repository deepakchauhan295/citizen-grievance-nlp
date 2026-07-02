"""FastAPI service for citizen grievance NLP inference."""

import sys
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import TextPreprocessor  # noqa: E402
from src.priority import compute_priority_score, priority_tier  # noqa: E402

MODEL_DIR = ROOT / "models"
preprocessor = TextPreprocessor()

app = FastAPI(
    title="Citizen Grievance NLP API",
    description="AI-driven department routing and sentiment-based priority scoring",
    version="1.0.0",
)

_department_model = None
_sentiment_model = None


def _load_models():
    global _department_model, _sentiment_model
    dept_path = MODEL_DIR / "department_model.joblib"
    sent_path = MODEL_DIR / "sentiment_model.joblib"
    if not dept_path.exists() or not sent_path.exists():
        raise FileNotFoundError(
            "Trained models not found. Run: python scripts/train_all.py"
        )
    _department_model = joblib.load(dept_path)
    _sentiment_model = joblib.load(sent_path)


class ComplaintRequest(BaseModel):
    text: str = Field(..., min_length=5, description="Raw citizen grievance text")
    municipality: str | None = Field(None, description="Optional municipality label")


class ComplaintResponse(BaseModel):
    department: str
    department_confidence: float
    sentiment: str
    sentiment_confidence: float
    priority_score: float
    priority_tier: str
    cleaned_text: str


class BatchComplaintRequest(BaseModel):
    complaints: list[ComplaintRequest]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool


@app.on_event("startup")
def startup():
    try:
        _load_models()
    except FileNotFoundError:
        pass  # Allow docs to load; predict endpoints will fail gracefully


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        models_loaded=_department_model is not None and _sentiment_model is not None,
    )


def _predict_single(text: str) -> ComplaintResponse:
    if _department_model is None or _sentiment_model is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Run training pipeline first.",
        )

    cleaned = preprocessor.preprocess(text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text could not be processed.")

    dept = _department_model.predict([cleaned])[0]
    sent = _sentiment_model.predict([cleaned])[0]

    dept_proba = _get_confidence(_department_model, cleaned, dept)
    sent_proba = _get_confidence(_sentiment_model, cleaned, sent)
    priority = compute_priority_score(sent, sent_proba)

    return ComplaintResponse(
        department=dept,
        department_confidence=dept_proba,
        sentiment=sent,
        sentiment_confidence=sent_proba,
        priority_score=priority,
        priority_tier=priority_tier(priority),
        cleaned_text=cleaned,
    )


def _get_confidence(model, text: str, prediction: str) -> float:
    """Extract prediction confidence where supported."""
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([text])[0]
            classes = model.classes_
            idx = list(classes).index(prediction)
            return round(float(proba[idx]), 3)
        if hasattr(model.named_steps.get("clf", object()), "decision_function"):
            clf = model.named_steps["clf"]
            vec = model.named_steps["tfidf"].transform([text])
            scores = clf.decision_function(vec)[0]
            if scores.ndim == 0:
                return 0.85
            import numpy as np
            exp = np.exp(scores - scores.max())
            proba = exp / exp.sum()
            idx = list(clf.classes_).index(prediction)
            return round(float(proba[idx]), 3)
    except Exception:
        pass
    return 0.75


@app.post("/predict", response_model=ComplaintResponse)
def predict(request: ComplaintRequest):
    return _predict_single(request.text)


@app.post("/predict/batch", response_model=list[ComplaintResponse])
def predict_batch(request: BatchComplaintRequest):
    return [_predict_single(c.text) for c in request.complaints]


@app.get("/dashboard/summary")
def dashboard_summary():
    """Placeholder aggregate stats for policy-maker persona."""
    import json

    summary = {"department_model": {}, "sentiment_model": {}}
    for name in ("department", "sentiment"):
        path = MODEL_DIR / f"{name}_metrics.json"
        if path.exists():
            with open(path) as f:
                summary[f"{name}_model"] = json.load(f)
    return summary
