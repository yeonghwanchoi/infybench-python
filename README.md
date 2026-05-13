# InfyBench Python Semantic Search Server

FastAPI server that provides semantic search over employee profiles using sentence-transformers. On startup, it automatically seeds test data into the Java backend and loads all profiles into an in-memory vector cache.

## Requirements

- Python 3.10+
- `fastapi`, `uvicorn`, `sentence-transformers`, `numpy`

```bash
pip install fastapi uvicorn sentence-transformers numpy
```

## Running

```bash
python main.py
```

Server listens on `http://0.0.0.0:8001`.

Optional — override the Java backend URL (default: `http://localhost:8080`):

```bash
$env:BACKEND_URL = "http://your-backend-url"
python main.py
```

## Startup Behavior

When the server starts, it does two things automatically:

1. **DB Seed** — logs in as `manager` and calls `POST /api/employees` + `POST /api/employee-profiles` for each entry in the test data files. If the Java backend is not running, this step is skipped silently. Already-existing records (HTTP 400/409) are also skipped.
2. **Vector Embedding** — encodes all profiles from `test_profiles.json` using `all-MiniLM-L6-v2` and stores them in memory for semantic search.

## Data Files

| File | Description |
|---|---|
| `test_data.json` | Employee metadata (jobBand, DU, bench age, location, etc.) |
| `test_profiles.json` | Employee profile data (name, title, skills, projects, etc.) |

Both files share `employeeNo` as the join key.

## API Endpoints

### `GET /health`
Returns server status and number of profiles loaded in cache.

```json
{ "status": "ok", "profiles_in_cache": 20 }
```

### `GET /search-profiles`
Semantic search over employee profiles.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `demand` | string | required | Natural language demand description |
| `topK` | int | `10` | Max number of results to return |
| `minScore` | float | `0.3` | Minimum cosine similarity threshold (0–1) |

**Example:**
```
GET /search-profiles?demand=Python machine learning engineer&topK=5&minScore=0.4
```

**Response:**
```json
[
  {
    "id": 1,
    "profileName": "Python ML Engineer",
    "profileData": "{ ... }",
    "photoData": null,
    "employeeId": 0,
    "active": true,
    "score": 0.8431
  }
]
```

Results are sorted by score descending. Profiles below `minScore` are excluded.

### `POST /embed`
Returns the embedding vector for a given text string.

```json
// Request
{ "text": "React developer with TypeScript experience" }

// Response
{ "vector": [0.021, -0.045, ...] }
```
