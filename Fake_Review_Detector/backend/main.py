# backend/main.py
"""
FastAPI backend for Fake_Review_Detector.

Run with (from project root):
    uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import os
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# local tool imports (these must be present under backend/tools/)
from backend.tools.phase1_stateless import run_text_classifier, run_heuristic_analyzer
from backend.tools.phase2_stateful import (
    run_behavioral_anomaly_tool,
    run_cross_review_similarity_tool,
)
from backend.tools.explain import generate_explanation

# optional Gemini SDK
try:
    import google.generativeai as genai  # type: ignore
except Exception:
    genai = None  # type: ignore

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fake_review_backend")

# Load env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
USE_GEMINI = bool(GEMINI_API_KEY) and (genai is not None)
model = None
if USE_GEMINI:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        GENERATION_CONFIG = {"temperature": 0.2, "top_p": 1, "top_k": 1}
        MODEL_NAME = "gemini-2.5-flash"
        model = genai.GenerativeModel(model_name=MODEL_NAME, generation_config=GENERATION_CONFIG)
        logger.info(f"Gemini configured with model: {MODEL_NAME}")
    except Exception:
        logger.exception("Failed to configure Gemini; continuing without it.")
        USE_GEMINI = False
        model = None
else:
    logger.info("Gemini disabled (no key or SDK).")

# App state & lifespan
app_state: Dict[str, Any] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading historical DB at data/yelp.csv ...")
    db_path = os.path.join("data", "yelp.csv")
    if os.path.exists(db_path):
        try:
            df = pd.read_csv(db_path)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
            app_state["db_context"] = df
            logger.info("Loaded historical DB rows=%d", len(df))
        except Exception:
            logger.exception("Failed to read yelp.csv; using empty DB.")
            app_state["db_context"] = pd.DataFrame()
    else:
        logger.warning("data/yelp.csv not found; using empty DB.")
        app_state["db_context"] = pd.DataFrame()

    yield

    app_state.clear()
    logger.info("Shutdown: cleared app state.")

app = FastAPI(lifespan=lifespan)


# Request models
class NewReviewRequest(BaseModel):
    product_id: str
    user_id: str
    timestamp: str
    text: str


class ChatRequest(BaseModel):
    history: List[Dict[str, Any]]
    question: str


# Gemini helper (same shape as earlier code)
def synthesize_with_gemini(system_prompt: str, user_prompt: str) -> str:
    if not USE_GEMINI or model is None:
        return "(Gemini disabled) Local fallback used. Set GEMINI_API_KEY to enable Gemini.\n\n" + user_prompt
    full_prompt = system_prompt.strip() + "\n\n" + user_prompt.strip()
    try:
        response = model.generate_content(full_prompt)
        return getattr(response, "text", str(response))
    except Exception as e:
        logger.exception("Gemini generation failed.")
        raise RuntimeError(f"Gemini generation failed: {e}") from e


# Normalize incoming history to gemini-compatible 'parts' list
def _normalize_history_for_gemini(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []
    for item in history:
        role_raw = item.get("role", "user")
        role = "assistant" if role_raw == "model" else ("user" if role_raw != "assistant" else "assistant")
        # find text content in common keys
        text = ""
        if "parts" in item:
            p = item["parts"]
            if isinstance(p, str):
                text = p
            elif isinstance(p, list):
                # try list of dicts with 'text' or list of strings
                items_text = []
                for el in p:
                    if isinstance(el, dict) and "text" in el:
                        items_text.append(str(el["text"]))
                    elif isinstance(el, str):
                        items_text.append(el)
                    else:
                        items_text.append(str(el))
                text = "\n".join(items_text)
            elif isinstance(p, dict):
                # try common keys
                for k in ("text", "content"):
                    if k in p:
                        text = str(p[k])
                        break
                if not text:
                    text = str(p)
        elif "content" in item:
            c = item["content"]
            if isinstance(c, str):
                text = c
            elif isinstance(c, list):
                text = "\n".join([x.get("text") if isinstance(x, dict) and "text" in x else str(x) for x in c])
            else:
                text = str(c)
        else:
            # fallback to stringify
            text = str(item)

        normalized.append({"role": role, "parts": [{"type": "text", "text": text}]})
    return normalized


def build_gemini_chat_response(history: List[Dict[str, Any]], question: str) -> str:
    if not USE_GEMINI or model is None:
        return "(Gemini disabled) Local fallback cannot answer follow-ups."
    try:
        history_for_gemini = _normalize_history_for_gemini(history)
        chat = model.start_chat(history=history_for_gemini)
        response = chat.send_message(question)
        return getattr(response, "text", str(response))
    except Exception as e:
        logger.exception("Gemini chat failed.")
        raise RuntimeError(f"Gemini chat failed: {e}") from e


# -------------- Existing endpoints preserved (analyze_review, answer_follow_up) --------------
@app.post("/analyze_review")
async def analyze_review(request: NewReviewRequest):
    logger.info("analyze_review called for product_id=%s", request.product_id)
    db_context: pd.DataFrame = app_state.get("db_context", pd.DataFrame())

    # Phase1
    try:
        evidence1 = run_text_classifier(request.text)
    except Exception:
        logger.exception("text classifier failed")
        evidence1 = {"error": "text classifier failure"}

    try:
        evidence2 = run_heuristic_analyzer(request.text)
    except Exception:
        logger.exception("heuristic analyzer failed")
        evidence2 = {"error": "heuristic analyzer failure"}

    # Phase2
    try:
        if db_context is None or db_context.empty:
            evidence3 = {"anomalies": [], "warning": "historical DB missing or empty"}
            evidence4 = {"anomalies": [], "warning": "historical DB missing or empty"}
        else:
            evidence3 = run_behavioral_anomaly_tool(
                db_context=db_context, product_id=request.product_id, timestamp_str=request.timestamp
            )
            evidence4 = run_cross_review_similarity_tool(
                db_context=db_context, product_id=request.product_id, new_review_text=request.text
            )
    except Exception:
        logger.exception("stateful tools failed")
        evidence3 = {"error": "behavioral tool failure"}
        evidence4 = {"error": "similarity tool failure"}

    # Local explanation
    try:
        ml_prob = None
        if isinstance(evidence1, dict):
            ml_prob = evidence1.get("fake_probability") or evidence1.get("fake_prob") or None

        explanation_text = generate_explanation(
            ml_results={"ensemble_prob": ml_prob, "fake_prob": ml_prob},
            heuristics=evidence2 if isinstance(evidence2, dict) else {"flags": []},
            behavior=evidence3 if isinstance(evidence3, dict) else None,
            similarity=evidence4 if isinstance(evidence4, dict) else None,
            text=request.text,
            model=None,
            vectorizer=None,
        )
    except Exception:
        logger.exception("explain generation failed")
        explanation_text = "(Local explanation generation failed)"

    # Compose prompt and call Gemini (optional)
    system_prompt = (
        "You are a concise Fake Review Analyst. Read the tool evidence and produce a short final decision."
    )
    evidence_prompt = (
        f"1) Text Classifier output: {evidence1}\n\n"
        f"2) Heuristic Analyzer output: {evidence2}\n\n"
        f"3) Behavioral anomalies: {evidence3}\n\n"
        f"4) Cross-review similarity: {evidence4}\n\n"
        f"Local synthesized explanation: {explanation_text}\n\n"
        "Based on the above, produce a short decision and reasoning."
    )
    try:
        gemini_report = synthesize_with_gemini(system_prompt, evidence_prompt)
    except Exception:
        logger.exception("Gemini synthesis failed")
        gemini_report = f"(Gemini failed)\n\nLocal explanation:\n{explanation_text}"

    return {
        "report": gemini_report,
        "local_explanation": explanation_text,
        "evidence": {
            "text_classifier": evidence1,
            "heuristics": evidence2,
            "behavioral": evidence3,
            "similarity": evidence4,
        },
    }


@app.post("/answer_follow_up")
async def answer_follow_up(request: ChatRequest):
    logger.info("answer_follow_up called")
    try:
        if not USE_GEMINI:
            return {"answer": "(Gemini disabled) set GEMINI_API_KEY in .env to enable follow-up chat."}
        answer_text = build_gemini_chat_response(request.history, request.question)
        return {"answer": answer_text}
    except Exception as e:
        logger.exception("answer_follow_up failed")
        raise HTTPException(status_code=500, detail=str(e))


# -------------- NEW: analyze_reviews_file endpoint (file upload, CSV) --------------
@app.post("/analyze_reviews_file")
async def analyze_reviews_file(file: UploadFile = File(...)):
    """
    Accepts a CSV file of reviews and returns per-review results:
    - fake_probability (from the text classifier),
    - heuristic flags,
    - similarity & behavioral indicators (if DB present),
    - local explanation text.
    Expected CSV columns: at minimum 'product_id', 'user_id', 'timestamp', 'text'
    If different, adjust the column names in the frontend or here.
    """
    logger.info("analyze_reviews_file called; filename=%s", getattr(file, "filename", None))
    try:
        # read CSV bytes into pandas
        contents = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(contents))
    except Exception as e:
        logger.exception("failed to read uploaded CSV")
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {e}")

    # required columns handling: try common names; fail if not present
    required = ["product_id", "user_id", "timestamp", "text"]
    lower_cols = {c.lower(): c for c in df.columns}
    # create mapping to normalized names
    col_map = {}
    for rc in required:
        if rc in df.columns:
            col_map[rc] = rc
        elif rc in lower_cols:
            col_map[rc] = lower_cols[rc]
        else:
            # try similar names (e.g., 'review' -> 'text')
            if rc == "text":
                # look for 'review', 'review_text'
                for candidate in ("review", "review_text", "body"):
                    if candidate in lower_cols:
                        col_map[rc] = lower_cols[candidate]
                        break
            # otherwise missing — keep None
            if rc not in col_map:
                raise HTTPException(status_code=400, detail=f"CSV must include a '{rc}' column (case-insensitive).")

    # Now iterate rows and process each review
    db_context: pd.DataFrame = app_state.get("db_context", pd.DataFrame())
    results = []
    # To speed up, we do not call heavy functions that would require batching; process row by row
    for idx, row in df.iterrows():
        try:
            product_id = str(row[col_map["product_id"]])
            user_id = str(row[col_map["user_id"]])
            timestamp = str(row[col_map["timestamp"]])
            text = str(row[col_map["text"]])

            # Phase1
            try:
                ml_out = run_text_classifier(text)
            except Exception:
                logger.exception("text classifier failed for row %d", idx)
                ml_out = {"error": "text classifier failure"}

            try:
                heur_out = run_heuristic_analyzer(text)
            except Exception:
                logger.exception("heuristic analyzer failed for row %d", idx)
                heur_out = {"error": "heuristic analyzer failure"}

            # Phase2
            try:
                if db_context is None or db_context.empty:
                    behavior_out = {"anomalies": [], "warning": "historical DB missing or empty"}
                    similarity_out = {"anomalies": [], "warning": "historical DB missing or empty"}
                else:
                    behavior_out = run_behavioral_anomaly_tool(
                        db_context=db_context, product_id=product_id, timestamp_str=timestamp, user_id=user_id
                    )
                    similarity_out = run_cross_review_similarity_tool(
                        db_context=db_context, product_id=product_id, new_review_text=text
                    )
            except Exception:
                logger.exception("stateful tools failed for row %d", idx)
                behavior_out = {"error": "behavioral tool failure"}
                similarity_out = {"error": "similarity tool failure"}

            # Local explanation
            try:
                ml_prob = None
                if isinstance(ml_out, dict):
                    ml_prob = ml_out.get("fake_probability") or ml_out.get("fake_prob") or None
                explanation_text = generate_explanation(
                    ml_results={"ensemble_prob": ml_prob, "fake_prob": ml_prob},
                    heuristics=heur_out if isinstance(heur_out, dict) else {"flags": []},
                    behavior=behavior_out if isinstance(behavior_out, dict) else None,
                    similarity=similarity_out if isinstance(similarity_out, dict) else None,
                    text=text,
                    model=None,
                    vectorizer=None,
                )
            except Exception:
                logger.exception("explain failed for row %d", idx)
                explanation_text = "(explanation generation failed)"

            # build single-review result
            result = {
                "row_index": int(idx),
                "product_id": product_id,
                "user_id": user_id,
                "timestamp": timestamp,
                "text_snippet": text[:500],
                "ml_output": ml_out,
                "heuristics": heur_out,
                "behavior": behavior_out,
                "similarity": similarity_out,
                "explanation": explanation_text,
            }
            results.append(result)
        except Exception:
            logger.exception("failed processing row %d", idx)
            results.append({"row_index": int(idx), "error": "processing failure"})

    # Identify flagged reviews (simple rule: heuristic flagged or ml prob > threshold)
    flagged = []
    for r in results:
        try:
            raise_reasons = []
            ml_prob = None
            if isinstance(r.get("ml_output"), dict):
                ml_prob = r["ml_output"].get("fake_probability") or r["ml_output"].get("fake_prob") or None
                if ml_prob is not None and float(ml_prob) >= 0.5:
                    raise_reasons.append(f"ml_prob={ml_prob}")
            heur = r.get("heuristics")
            if isinstance(heur, dict):
                flags = heur.get("flags") or heur.get("warnings") or []
                if flags:
                    raise_reasons.append(f"heuristics: {flags}")
            sim = r.get("similarity")
            if isinstance(sim, dict):
                if sim.get("anomalies"):
                    raise_reasons.append(f"similarity: {sim.get('anomalies')}")
            behavior = r.get("behavior")
            if isinstance(behavior, dict):
                if behavior.get("anomalies"):
                    raise_reasons.append(f"behavior: {behavior.get('anomalies')}")
            if raise_reasons:
                flagged.append({"row_index": r.get("row_index"), "reasons": raise_reasons})
        except Exception:
            continue

    return JSONResponse({"results": results, "flagged": flagged})
