# Citizen Grievance NLP System

AI-powered Natural Language Processing platform for government and public sector citizen grievance management. Automatically routes complaints to the correct department and scores urgency via sentiment analysis.

## Features

- **Text preprocessing** — tokenization, lemmatization, stopword removal, URL/email stripping
- **EDA pipeline** — word clouds, n-gram distributions, class balance analysis
- **Department classification** — TF-IDF + baseline models (Naive Bayes, SVM, Logistic Regression, Random Forest)
- **Sentiment / urgency analysis** — Positive, Neutral, Negative, Critical with macro F1 optimization
- **Priority scoring** — mathematical priority score and tier (IMMEDIATE / HIGH / MEDIUM / LOW)
- **REST API** — FastAPI endpoints for real-time inference

## Project Structure

```
├── api/main.py              # FastAPI inference service
├── data/raw/                # Raw grievance CSV
├── data/processed/          # Processed artifacts
├── models/                  # Serialized sklearn pipelines
├── notebooks/               # Jupyter EDA & modeling notebooks
├── scripts/train_all.py     # End-to-end training script
└── src/
    ├── preprocessing.py     # NLP cleaning pipeline
    ├── generate_data.py     # Synthetic 311-style dataset
    ├── train_department.py  # Department classifier training
    ├── train_sentiment.py   # Sentiment classifier training
    └── priority.py          # Priority score logic
```

## Quick Start

### 1. Install dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # optional, for spaCy NER demos
```

### 2. Train models

```bash
python scripts/train_all.py
```

This generates a synthetic dataset (2,500 grievances), trains both classifiers via 5-fold CV, and saves models to `models/`.

### 3. Run the API

```powershell
# Recommended (no endless reloads from .venv)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Optional: auto-reload only when project code changes
python -m uvicorn api.main:app --reload --reload-dir src --reload-dir api --host 127.0.0.1 --port 8000
```

Open http://localhost:8000/docs for interactive Swagger UI.

### 4. Example API call

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"EMERGENCY: Main water line ruptured, entire block flooded!\"}"
```

**Response:**

```json
{
  "department": "Water",
  "department_confidence": 0.92,
  "sentiment": "Critical",
  "sentiment_confidence": 0.88,
  "priority_score": 0.964,
  "priority_tier": "IMMEDIATE",
  "cleaned_text": "emergency main water line ruptured entire block flooded"
}
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health and model load status |
| POST | `/predict` | Classify single complaint |
| POST | `/predict/batch` | Classify multiple complaints |
| GET | `/dashboard/summary` | Model evaluation metrics |

## Notebooks

| Notebook | Week | Content |
|----------|------|---------|
| `01_eda_preprocessing.ipynb` | 1 | Data loading, cleaning, word clouds, n-grams |
| `02_department_classification.ipynb` | 2 | TF-IDF, CV, confusion matrices |
| `03_sentiment_analysis.ipynb` | 3 | Sentiment models, priority scoring |

## Evaluation Metrics

Models are selected by **macro F1-score** on 5-fold cross-validation. Test-set reports and confusion matrices are saved to `models/*_metrics.json`.

Target KPIs:
- High department categorization accuracy
- Optimized macro F1 for sentiment (especially **Critical** minority class)

## Technology Stack

| Component | Technology |
|-----------|------------|
| NLP preprocessing | Python, NLTK, spaCy |
| Modeling | scikit-learn (TF-IDF + ensemble baselines) |
| API | FastAPI, Uvicorn |
| Visualization | Matplotlib, Seaborn, WordCloud |

## Optional: Transformer Upgrade

Uncomment `torch` and `transformers` in `requirements.txt` to fine-tune BERT/RoBERTa for Week 3 advanced sentiment modeling.

## License

MIT — for educational and internship project use.
