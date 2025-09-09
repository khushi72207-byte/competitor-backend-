import os
import json
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# =========================
# Environment & Clients
# =========================
load_dotenv()

APIFY_TOKEN = os.getenv("APIFY_TOKEN", "").strip()
APIFY_ACTOR = os.getenv("APIFY_ACTOR", "dev_fusion~linkedin-profile-scraper").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
try:
    from openai import OpenAI  # type: ignore
    openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
except Exception:
    openai_client = None  # OpenAI is optional; we have a safe fallback summary

# =========================
# FastAPI App
# =========================
app = FastAPI(title="Competitor Backend")

# If you ever call this API directly from a webpage, CORS helps during dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # lock down in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Request Models
# =========================
class AnalyseRequest(BaseModel):
    competitorUrl: str
    # Return only the OpenAI summary by default (matches your “only summary” ask)
    summaryOnly: Optional[bool] = True
    # Optional debugging knobs:
    includeRaw: Optional[bool] = False     # include raw Apify item for debugging
    requireOpenAI: Optional[bool] = False  # error if OpenAI not available

# =========================
# Utility Functions
# =========================
def _get_json_safe(r: requests.Response) -> Any:
    """Return JSON if possible; otherwise capture text for debugging."""
    try:
        return r.json()
    except Exception:
        return {"_text": r.text}

def normalize_profile(p: Dict[str, Any]) -> Dict[str, Any]:
    """Map Apify fields into a consistent schema."""
    full_name = (
        p.get("fullName")
        or (" ".join([x for x in [p.get("firstName", ""), p.get("lastName", "")] if x]).strip())
    )

    exp_list: List[Dict[str, Any]] = []
    for k in ("experiences", "experience"):
        v = p.get(k)
        if isinstance(v, list) and v:
            exp_list = v
            break

    edu_list: List[Dict[str, Any]] = []
    for k in ("educations", "education"):
        v = p.get(k)
        if isinstance(v, list) and v:
            edu_list = v
            break

    return {
        "fullName": full_name or None,
        "headline": p.get("headline"),
        "companyName": p.get("companyName"),
        "companyIndustry": p.get("companyIndustry"),
        "locationName": p.get("locationName") or p.get("addressWithCountry"),
        "connections": p.get("connections"),
        "profileUrl": p.get("linkedinUrl") or p.get("profileUrl"),
        "experiences": exp_list or [],
        "educations": edu_list or [],
        # You can pass through profilePic if you want to show it in WP later:
        "profilePic": p.get("profilePic") or p.get("profilePicHighQuality"),
    }

def build_summary(profile: Dict[str, Any]) -> str:
    """Create a short AI/heuristic summary. If OpenAI is unavailable, use a safe fallback."""
    fallback = (
        f"{profile.get('fullName') or 'This person'} works at "
        f"{profile.get('companyName') or 'an unspecified company'}"
        + (f" ({profile.get('companyIndustry')})." if profile.get("companyIndustry") else ".")
    )

    if not openai_client:
        return fallback

    try:
        prompt = (
            "Write a concise 2–3 sentence summary of this LinkedIn profile for a competitor report.\n\n"
            f"Name: {profile.get('fullName')}\n"
            f"Headline: {profile.get('headline')}\n"
            f"Company: {profile.get('companyName')}\n"
            f"Industry: {profile.get('companyIndustry')}\n"
            f"Location: {profile.get('locationName')}\n"
            f"Connections: {profile.get('connections')}\n"
        )
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return fallback

# =========================
# Routes
# =========================
@app.get("/")
def root() -> Dict[str, Any]:
    return {"message": "FastAPI backend is running!"}

@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "apify_actor": APIFY_ACTOR or None,
        "openai": bool(openai_client),
    }

@app.post("/analyse")
def analyse(req: AnalyseRequest) -> Dict[str, Any]:
    if not APIFY_TOKEN:
        raise HTTPException(status_code=500, detail="APIFY_TOKEN is not set in environment")

    competitor_url = (req.competitorUrl or "").strip()
    if not competitor_url:
        raise HTTPException(status_code=400, detail="competitorUrl is required")

    # ---- 1) Call Apify synchronously (waits for scrape to finish)
    apify_url = (
        f"https://api.apify.com/v2/acts/{APIFY_ACTOR}/run-sync-get-dataset-items"
        f"?token={APIFY_TOKEN}"
    )
    try:
        apify_resp = requests.post(
            apify_url,
            json={"profileUrls": [competitor_url]},
            timeout=(10, 120),  # (connect, read) seconds
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "competitor-backend/1.2",
            },
        )
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Apify request failed: {e}")

    # Treat 200 or 201 as success (Apify often returns 201 Created)
    if apify_resp.status_code not in (200, 201):
        body_preview = apify_resp.text[:1000]
        raise HTTPException(
            status_code=502,
            detail=f"Apify returned {apify_resp.status_code}: {body_preview}",
        )

    data = _get_json_safe(apify_resp)

    # ---- 2) Validate Apify payload
    if isinstance(data, dict) and "error" in data:
        raise HTTPException(status_code=502, detail=f"Apify error: {json.dumps(data)[:1000]}")

    if not isinstance(data, list) or not data:
        raise HTTPException(status_code=502, detail=f"Unexpected Apify format: {json.dumps(data)[:1000]}")

    apify_profile = data[0]
    formatted = normalize_profile(apify_profile)

    # ---- 3) Build summary (OpenAI if available, else fallback)
    if req.requireOpenAI and not openai_client:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set; requireOpenAI=true")
    report_text = build_summary(formatted)

    # ---- 4) Return according to your preference
    if req.summaryOnly:
        # 👍 Your “only want summarized data” mode (default)
        resp: Dict[str, Any] = {"report": report_text}
        if req.includeRaw:
            resp["apifyRaw"] = apify_profile
        return resp

    # Or full payload (kept for flexibility/backward compatibility)
    resp = {"report": report_text, "rawData": [formatted]}
    if req.includeRaw:
        resp["apifyRaw"] = apify_profile
    return resp