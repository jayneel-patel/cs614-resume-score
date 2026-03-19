## AI Recruiter Assistant (Proof of Concept)

Upload a PDF resume + paste a job description to get:

- **Match score (0–100)** using a Sentence-BERT embedding similarity model
- **Missing keywords** (simple gap list based on job-description keywords not found in the resume)

### Architecture

- **Frontend**: `frontend/index.html` (plain HTML/CSS/JS)
- **Backend**: `backend/main.py` (FastAPI)
- **NLP logic**:
  - `ml/matcher.py` (high-level orchestration)
  - `ml/text_utils.py` (PDF/text normalization + tokenization)
  - `ml/keywords.py` (keyword extraction + filtering)
  - `ml/scoring.py` (embedding model loading + similarity scoring)
  - `ml/keyword_config.py` (keyword/model configuration constants)

### Setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run

Start the API:

```bash
uvicorn backend.main:app --reload
```

Then open the frontend:

```bash
open frontend/index.html
```

### API

- `GET /` health check
- `POST /match-score` multipart form-data:
  - `resume`: PDF file
  - `jobDescription`: text

Swagger docs: `http://127.0.0.1:8000/docs`

### Notes (for your writeup)

- The similarity model is **pretrained**: `sentence-transformers/all-mpnet-base-v2`
- The match score is a **scaled cosine similarity** between resume text and job description text.
- Missing keywords are extracted with a skill-focused heuristic and noise filtering (good for a demo; replace with NER/skills taxonomy if you extend it).

