# EFL-DSS — Explainable Forensic Linguistic Decision Support System

Production-grade investigator decision-support platform for cybercrime linguistic intelligence.

**This is NOT a chatbot. NOT sentiment analysis. NOT a language detector.**

It produces **probabilistic, evidence-based investigative leads** with full explainability.

---

## Architecture

```
efl-dss/
├── app/
│   ├── main.py                         # FastAPI entry
│   ├── config/                         # Settings & weights
│   ├── core/
│   │   ├── domain/entities.py          # Domain models
│   │   └── pipeline/orchestrator.py    # 10-step pipeline
│   ├── modules/
│   │   ├── language_id/                # Step 1
│   │   ├── dialect_slang/              # Steps 2-3
│   │   ├── code_switching/             # Step 4
│   │   ├── stylometry/                 # Steps 5-6
│   │   ├── similarity/                 # Step 7
│   │   ├── abuse_intelligence/         # Step 8
│   │   ├── evidence/                   # Step 9
│   │   └── decision_engine/            # Step 10
│   ├── api/routes/                     # REST API
│   └── shared/                         # Text utils, knowledge loader
├── knowledge/
│   ├── slang/                          # Extensible slang dictionaries
│   ├── dialect_profiles.json
│   └── abuse_patterns.json
├── tests/
└── run_analysis.py                     # CLI
```

### Design Principles

| Principle | Implementation |
|-----------|----------------|
| No LLM training | Pretrained `langdetect`, `sentence-transformers`, `detoxify` |
| Explainability | Every prediction has evidence, confidence, alternatives |
| No certainty claims | Probabilistic language throughout |
| No protected attributes | Never infers ethnicity, religion, caste, politics |
| Extensibility | Add slang/dialect/rules without changing core pipeline |

---

## 10-Step Pipeline

1. **Language Identification** — script analysis + langdetect fusion
2. **Dialect Identification** — top-3 regional register hypotheses
3. **Slang Detection** — dictionary + context snippets
4. **Code-Switching** — language percentages, switch frequency
5. **Stylometric Analysis** — 15+ forensic writing features
6. **Writing Fingerprint** — stable hash + profiles
7. **Semantic Similarity** — Jaccard + embeddings (optional)
8. **Cyber Abuse Intelligence** — rules + multilingual toxicity model
9. **Evidence Extraction** — highlighted linguistic features
10. **Explainable Decision Engine** — weighted scoring + alternatives

### Decision Weights (configurable via env)

| Module | Weight |
|--------|--------|
| Language | 20% |
| Stylometry | 25% |
| Slang | 20% |
| Similarity | 20% |
| Grammar/Dialect | 10% |
| Code-switching | 5% |

---

## Quick Start

```bash
cd efl-dss
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# Start API
uvicorn app.main:app --reload --port 8100

# CLI analysis
python run_analysis.py "Semma da machan! Vera level scene 🔥" --pretty

# API call
curl -X POST http://localhost:8100/api/v1/efl-dss/analyze \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Dei loosu, po da! This is not okay!!!\", \"source\": \"instagram_comment\"}"
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/efl-dss/analyze` | Full forensic analysis |
| POST | `/api/v1/efl-dss/analyze/batch` | Batch analysis (up to 50) |
| POST | `/api/v1/efl-dss/compare?text_a=&text_b=` | Author similarity |
| GET | `/health` | Health check |

---

## Supported Input Sources

Instagram comments/captions/bios, tweets, Reddit, Facebook, YouTube, Telegram, forums, chat logs.

## Supported Languages

English, Tamil, Kannada, Telugu, Hindi, Malayalam + mixed/code-switched content.

---

## Extending the System

### Add new slang

Create or edit `knowledge/slang/<language>.json`:

```json
{"term": "new_slang", "region": "Urban Tamil", "importance": 0.8, "meaning": "description"}
```

### Add new dialect profile

Edit `knowledge/dialect_profiles.json` — no code changes required.

### Add abuse rules

Edit `knowledge/abuse_patterns.json`.

---

## Integration with Cyber_Samurai Platform

EFL-DSS runs as an external FastAPI ML service, callable from the Node.js backend ML Integration Layer:

```
POST /api/v1/efl-dss/analyze
```

Feed scraped Instagram comments/captions from the OSINT pipeline directly into this service.

---

## Legal & Ethical Disclaimer

This system generates **investigative leads only**. It must not be used to:

- Identify or accuse specific individuals
- Infer protected attributes (ethnicity, religion, caste)
- Make automated enforcement decisions

The investigator always retains final judgment.
