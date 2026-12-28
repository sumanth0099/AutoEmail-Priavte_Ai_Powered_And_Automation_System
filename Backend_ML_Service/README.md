# AutoEmail – Python FastAPI Machine Learning Service

Single-service **FastAPI** backend for **AutoEmail**. It receives batches of email objects from **n8n** via `POST /process-emails`, executes all five ML operations plus vector embedding generation locally, reads organizational team configurations from PostgreSQL (`teams`), and returns processed JSON back to n8n.

---

## Architecture & Responsibility Split

- **Python FastAPI**: Runs Email Classification, Priority Prediction, Phishing Detection, Sentiment Classification, Vector Embeddings, and read-only `SELECT` queries on `teams` for Team Assignment. Never executes `INSERT` or `UPDATE` on `emails`.
- **n8n**: Orchestrates Gmail fetching, sends batches to `POST /process-emails`, serializes the 384-element `embedding` array into `TEXT`, inserts the 17 finalized columns into PostgreSQL `emails` (omitting `classification_confidence`), and marks emails as read only after database insertion succeeds.
- **PostgreSQL (`email_system`)**: Stores finalized `emails` records (embedding stored as `TEXT`, without `pgvector`) and `teams` configurations (`id`, `team_name`, `categories`, `is_active`, `created_at`).

### Implemented Operations

| Operation | Model / Method | Output Field(s) |
|---|---|---|
| **A. Email Classification** | `TfidfVectorizer` + `LogisticRegression` | `email_category`, `classification_confidence` |
| **B. Priority Prediction** | `TfidfVectorizer` + `RandomForestClassifier` | `priority` (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) |
| **C. Phishing Detection** | `TfidfVectorizer` + `LogisticRegression` | `phishing_score` (`0.0` – `100.0`, probability only) |
| **D. Sentiment Classification** | `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | `sentiment` (`POSITIVE`, `NEGATIVE`, `NEUTRAL`) |
| **E. Team Assignment** | Dynamic `SELECT` on PostgreSQL `teams` | `assigned_team` (or `"Unassigned"`) |
| **F. Vector Embedding** | `sentence-transformers/all-MiniLM-L6-v2` | `embedding` (384-element numerical array) |

> **Note on Phishing Detection:** Text-based classification estimates likelihood from subject and body text only and does not guarantee phishing identification.

---

## Project Structure

```text
Backend_ML_Service/
├── app/
│   ├── main.py                        # FastAPI app + lifespan model & DB initialization
│   ├── config.py                      # Environment configuration (.env)
│   ├── api/
│   │   └── routes.py                  # POST /process-emails & GET /health
│   ├── services/
│   │   ├── sklearn_base.py            # Shared joblib pipeline loader/predictor
│   │   ├── classification.py          # Operation A
│   │   ├── priority_prediction.py     # Operation B
│   │   ├── phishing_detection.py      # Operation C
│   │   ├── sentiment_analysis.py      # Operation D (DistilBERT)
│   │   ├── team_assignment.py         # Operation E (PostgreSQL teams lookup)
│   │   └── embedding.py               # Operation F (all-MiniLM-L6-v2)
│   ├── models/                        # Saved .joblib pipelines
│   ├── database/
│   │   └── connection.py              # PostgreSQL pool via DB_* env vars
│   └── schemas/
│       └── email_schema.py            # Request & response Pydantic models
├── training_data/
│   ├── email_classification.csv       # Columns: subject,body,email_category
│   ├── priority_training.csv          # Columns: subject,body,priority
│   └── phishing_training.csv          # Columns: subject,body,is_phishing
├── training/
│   ├── common.py                      # Shared CSV validation, split, metrics, saving
│   ├── train_classification.py
│   ├── train_priority.py
│   └── train_phishing.py
├── tests/
│   ├── test_api.py
│   └── test_training.py
├── .env.example
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 1. Environment Setup

Create `.env` from `.env.example` and configure your PostgreSQL credentials (never hardcode credentials):

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=email_system
DB_USER=postgres
DB_PASSWORD=your_postgres_password
```

Install dependencies in a Python 3.10+ virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Training Datasets & Model Training

Starter synthetic labelled datasets are provided in `training_data/` and trained `.joblib` pipelines are stored in `app/models/`. Before relying on predictions in production, replace or expand the CSVs with real labelled organizational emails and retrain:

- `training_data/email_classification.csv`: `subject,body,email_category` (`SALES`, `SUPPORT`, `FINANCE`, `HR`, `RECRUITMENT`, `EDUCATION`, `GENERAL`)
- `training_data/priority_training.csv`: `subject,body,priority` (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`)
- `training_data/phishing_training.csv`: `subject,body,is_phishing` (`0` legitimate, `1` phishing)

```bash
python -m training.train_classification
python -m training.train_priority
python -m training.train_phishing
```

---

## 3. PostgreSQL Team Assignment (`teams` Table)

`TeamAssignmentService` queries active teams dynamically using:

```sql
SELECT team_name, categories
FROM teams
WHERE is_active = TRUE
ORDER BY id ASC;
```

- Matches the predicted `email_category` against `categories` (`TEXT[]`).
- Deterministically selects the first active matching team (`ORDER BY id ASC`).
- Returns `"Unassigned"` when no matching active team exists or when the `teams` table is unavailable.

---

## 4. Running the Service

### Locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t autoemail-ml .

docker run -d \
  --name autoemail-ml \
  -p 8000:8000 \
  --env-file .env \
  -v ${PWD}/app/models:/app/app/models \
  -v hf_cache:/root/.cache/huggingface \
  autoemail-ml
```

---

## 5. API Endpoints & Examples

### `GET /health`

```json
{
  "status": "ok",
  "database": "connected",
  "models": {
    "email_classification": true,
    "priority_prediction": true,
    "phishing_detection": true,
    "sentiment_analysis": true,
    "embedding": true
  },
  "team_assignment_status": "postgres_dynamic_lookup"
}
```

### `POST /process-emails`

**Request:**

```json
[
  {
    "message_id": "18f123abc456",
    "sender_name": "John Smith",
    "sender_email": "john@example.com",
    "receiver": "support@company.com",
    "subject": "Issue with my recent order",
    "body": "I received the wrong product in my recent order. Please help me resolve this issue.",
    "received_at": "2026-12-12T10:30:00.000Z",
    "read_status": "UNREAD",
    "category": "PERSONAL"
  }
]
```

**Response (384-element `embedding` abbreviated):**

```json
[
  {
    "message_id": "18f123abc456",
    "sender_name": "John Smith",
    "sender_email": "john@example.com",
    "receiver": "support@company.com",
    "subject": "Issue with my recent order",
    "body": "I received the wrong product in my recent order. Please help me resolve this issue.",
    "received_at": "2026-12-12T10:30:00.000Z",
    "read_status": "UNREAD",
    "category": "PERSONAL",
    "email_category": "SUPPORT",
    "classification_confidence": 0.95,
    "priority": "HIGH",
    "phishing_score": 2.5,
    "sentiment": "NEGATIVE",
    "assigned_team": "Customer Support",
    "embedding": [0.012, -0.034, 0.056]
  }
]
```

---

## 6. Connecting n8n

Follow the workflow:

```text
Gmail Trigger / Get Many Messages -> Edit Fields -> HTTP Request (POST /process-emails) -> Postgres Insert -> Gmail Mark as Read
```

1. In **Edit Fields**, normalize the 9 fields.
2. In **HTTP Request**, set Method `POST`, URL `http://host.docker.internal:8000/process-emails` (when n8n runs in Docker), enable **Execute Once** (or place an **Aggregate** node before it) so 1 batch request is sent instead of repeating per item, and send the JSON array.
3. In **Postgres Insert**, map the finalized `emails` columns and serialize `embedding` to `TEXT` via `JSON.stringify($json.embedding)`. Omit `classification_confidence`.
4. Place **Gmail Mark as Read** after **Postgres Insert** so emails are only marked read after persistence succeeds.

---

## 7. Testing

```bash
pytest -v
```
