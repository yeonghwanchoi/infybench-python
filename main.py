from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import numpy as np
import json
import os
import urllib.request
import urllib.error

profile_cache: list[dict] = []

DATA_DIR       = os.path.dirname(__file__)
PROFILES_FILE  = os.path.join(DATA_DIR, "test_profiles.json")
EMPLOYEES_FILE = os.path.join(DATA_DIR, "test_data.json")
BACKEND_URL    = os.environ.get("BACKEND_URL", "http://localhost:8080")

model = SentenceTransformer("all-MiniLM-L6-v2")


# ── Data loaders ──────────────────────────────────────────────────────────────

def load_profiles() -> list[dict]:
    with open(PROFILES_FILE, encoding="utf-8") as f:
        return json.load(f)

def load_employees() -> list[dict]:
    with open(EMPLOYEES_FILE, encoding="utf-8") as f:
        return json.load(f)


# ── Profile text builder ──────────────────────────────────────────────────────

def build_profile_text(pdata: dict) -> str:
    parts = [
        pdata.get("title", ""),
        *pdata.get("keySkills", []),
        *pdata.get("introduction", []),
        *pdata.get("areasOfBusiness", []),
    ]
    for proj in pdata.get("projects", []):
        parts.append(proj.get("title", ""))
        parts.extend(proj.get("bullets", []))
    return " ".join(p for p in parts if p)


# ── DB seeder ─────────────────────────────────────────────────────────────────

def _get_token() -> str | None:
    body = json.dumps({"username": "manager", "password": "manager123"}).encode()
    req  = urllib.request.Request(
        f"{BACKEND_URL}/api/auth/login",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read()).get("token")
    except Exception as e:
        print(f"[seed] Could not reach backend ({e}) — skipping DB seed")
        return None

def seed_test_profiles():
    token = _get_token()
    if not token:
        return

    headers   = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    profiles  = {p["employeeNo"]: p for p in load_profiles()}
    employees = load_employees()
    created, skipped, failed = 0, 0, 0

    for emp in employees:
        entry = profiles.get(emp["employeeNo"])
        if not entry:
            skipped += 1
            continue
        pdata = entry["profileData"]
        name  = pdata.get("name", "Unknown")

        # Step 1: create Employee
        emp_body = json.dumps({
            "employeeId":  pdata.get("empId", emp["employeeNo"]),
            "name":        name,
            "email":       pdata.get("email", ""),
            "location":    pdata.get("location", ""),
            "jobLevel":    emp.get("jobBand", ""),
            "status":      emp.get("projectType", "Bench"),
            "daysOnBench": emp.get("benchAge", 0),
        }).encode()
        try:
            req = urllib.request.Request(
                f"{BACKEND_URL}/api/employees", data=emp_body, headers=headers, method="POST"
            )
            with urllib.request.urlopen(req) as resp:
                db_employee_id = json.loads(resp.read())["id"]
            print(f"  ✓ Employee created: {name} (DB id={db_employee_id})")
        except urllib.error.HTTPError as e:
            if e.code in (400, 409):
                print(f"  ~ Already exists: {name}, skipping")
                skipped += 1
            else:
                print(f"  ✗ Employee {name} — HTTP {e.code}")
                failed += 1
            continue
        except Exception as e:
            print(f"  ✗ Employee {name} — {e}")
            failed += 1
            continue

        # Step 2: create EmployeeProfile
        prof_body = json.dumps({
            "employeeId":  db_employee_id,
            "profileName": entry["profileName"],
            "profileData": json.dumps(pdata),
            "photoData":   None,
            "active":      entry.get("active", True),
        }).encode()
        try:
            req = urllib.request.Request(
                f"{BACKEND_URL}/api/employee-profiles", data=prof_body, headers=headers, method="POST"
            )
            urllib.request.urlopen(req)
            print(f"    ✓ Profile created: {entry['profileName']}")
            created += 1
        except urllib.error.HTTPError as e:
            if e.code in (400, 409):
                skipped += 1
            else:
                print(f"    ✗ Profile {entry['profileName']} — HTTP {e.code}")
                failed += 1
        except Exception as e:
            print(f"    ✗ Profile {entry['profileName']} — {e}")
            failed += 1

    print(f"[seed] Done: {created} created, {skipped} skipped, {failed} failed.")


# ── Startup ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Seed test employees + profiles into Java backend DB
    seed_test_profiles()

    # 2. Embed profiles into memory cache for semantic search
    entries = load_profiles()
    texts, metas = [], []
    for i, entry in enumerate(entries):
        pdata = entry["profileData"]
        texts.append(build_profile_text(pdata))
        metas.append({
            "id":          i + 1,
            "profileName": entry["profileName"],
            "profileData": json.dumps(pdata),
            "photoData":   None,
            "employeeId":  0,
            "active":      entry.get("active", True),
            "name":        pdata.get("name", ""),
            "title":       pdata.get("title", ""),
        })
    vectors = model.encode(texts)
    for meta, vec in zip(metas, vectors):
        profile_cache.append({**meta, "vector": vec})
    print(f"[startup] {len(profile_cache)} profiles embedded from {PROFILES_FILE}")

    yield


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Endpoints ─────────────────────────────────────────────────────────────────

class EmbedRequest(BaseModel):
    text: str

@app.post("/embed")
def embed(req: EmbedRequest):
    vector = model.encode([req.text])[0].tolist()
    return {"vector": vector}

@app.get("/health")
def health():
    return {"status": "ok", "profiles_in_cache": len(profile_cache)}

@app.get("/search-profiles")
def search_profiles(demand: str, topK: int = 10, minScore: float = 0.3):
    if not profile_cache:
        return []
    query_vec = model.encode([demand])[0]
    scored = []
    for p in profile_cache:
        v     = np.array(p["vector"])
        score = float(np.dot(query_vec, v) / (np.linalg.norm(query_vec) * np.linalg.norm(v) + 1e-9))
        if score < minScore:
            continue
        scored.append({
            "id":          p["id"],
            "profileName": p["profileName"],
            "profileData": p["profileData"],
            "photoData":   p["photoData"],
            "employeeId":  p["employeeId"],
            "active":      p["active"],
            "score":       round(score, 4),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:topK]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)
