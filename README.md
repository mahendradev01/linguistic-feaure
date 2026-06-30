# A-CPIDE — AI Cross-Platform Identity Discovery Engine

Enterprise-grade **investigator decision-support** platform for ranking public candidate profiles from a suspect photograph.

**This is NOT positive identification.** Every output is probabilistic, evidence-backed, and requires investigator review.

---

## Architecture

```
cpide/
├── app/
│   ├── main.py                         # FastAPI gateway
│   ├── config/settings.py              # Weights, backends, versions
│   ├── core/
│   │   ├── domain/entities.py          # Forensic domain models
│   │   └── pipeline/orchestrator.py    # Full discovery pipeline
│   ├── modules/
│   │   ├── face/                       # M1–M3: Detection, quality, embedding
│   │   ├── vector_db/                  # M4: Qdrant / in-memory
│   │   ├── profile_collector/          # M5: Public profile adapters
│   │   ├── correlation/                # M7–M11: Username, bio, image, linguistic, temporal
│   │   ├── fusion/                     # M12–M14: Multi-signal, explain, rank
│   │   ├── audit/                      # M16: Immutable audit logs
│   │   └── indexing/                   # Profile indexing service
│   └── api/routes/discovery.py         # REST APIs
├── data/audit/                         # Audit log storage
├── docker-compose.yml                  # API + Qdrant + EFL-DSS
├── run_discovery.py                    # CLI
└── tests/
```

### Pipeline

```
UPLOAD PHOTO → FACE DETECTION → QUALITY → EMBEDDING → VECTOR SEARCH
    → MULTI-SIGNAL CORRELATION → EXPLAINABLE SCORING → RANKED CANDIDATES → AUDIT
```

### Fusion Weights (configurable `CPIDE_WEIGHT_*`)

| Signal | Default |
|--------|---------|
| Face similarity | 40% |
| Username | 15% |
| Bio | 10% |
| Linguistic (EFL-DSS) | 15% |
| Profile image | 10% |
| Temporal | 5% |
| Public metadata | 5% |

---

## Quick Start

### Install (Windows)

**Do not cancel mid-install** — the ML packages are large (~50MB).

Uses **ONNX Runtime** for face embeddings (no Visual C++ Build Tools required on Windows).
InsightFace Python package is optional and needs MSVC if you install it separately.

```powershell
cd D:\Cyber_Samurai\cpide
.\install.ps1
```

Or step by step:

```powershell
pip install -r requirements.txt          # includes opencv-python (~30s)
pip install -r requirements-ml.txt       # ONNX Runtime (~1 min)
pip install -r requirements-qdrant.txt   # optional

# If you see "cv2 has no attribute imdecode":
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
pip install --force-reinstall opencv-python
```

Without ML stack, CPIDE still runs using OpenCV Haar fallback (lower accuracy).

# Image-only discovery (no handles or seed required)

```powershell
python run_discovery.py discover "media\Passport_Photo_mahendra.jpeg"
```

Searches automatically across **X, Instagram, Facebook, Reddit, Threads, GitHub, LinkedIn, Gravatar**, and local scraped profiles.

Output example:

```
Possible Match 1
Instagram
Similarity 94%
Confidence High
--------------------------------
```

For web-wide reverse-image search, set `GOOGLE_VISION_API_KEY` in `.env`.

Use `--json` for raw JSON output.

# Start API
uvicorn app.main:app --reload --port 8200
```

### API

```http
POST /api/v1/cpide/discover
Content-Type: multipart/form-data

photo: <image file>
reference_handles: citnc_aquaman,codeballkannada
reference_bio: optional reference bio text
case_id: CASE-001
investigator_id: INV-42
rank_limit: 25
```

```http
POST /api/v1/cpide/index/github/torvalds
GET  /api/v1/cpide/audit
GET  /health
```

---

## Supported Platforms

| Platform | Collector | Status |
|----------|-----------|--------|
| GitHub | Public API | Implemented |
| Gravatar | Public API | Implemented |
| Instagram | Via Cyber_Samurai scraper index | Pluggable adapter |
| X, Reddit, LinkedIn, etc. | — | Adapter interface ready |

---

## Integrations

| Service | Role |
|---------|------|
| **EFL-DSS** (`../efl-dss`) | Module 10 linguistic/stylometric correlation |
| **Qdrant** | Production vector search (millions of profiles) |
| **InsightFace** | RetinaFace + ArcFace 512-d embeddings |
| **Investigator Dashboard** | Consumes JSON APIs (Module 15 — UI separate) |

---

## Security

- SHA-256 hash of every uploaded image (audit trail)
- Immutable audit logs per search
- No private data access
- No authentication bypass
- Public profiles only

---

## Non-Negotiable Rules

- Never identify a suspect with certainty
- Never fabricate evidence or profile data
- Never use private platform information
- Every score must be explainable and reproducible
- Investigator makes the final decision

---

## Docker

```bash
docker compose up -d
# API: http://localhost:8200
# Qdrant: http://localhost:6333
# EFL-DSS: http://localhost:8100
```

---

## Documentation

See `docs/architecture/MODULE_MAP.md` for full module catalog (M1–M17).
