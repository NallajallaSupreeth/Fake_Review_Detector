# app.py (Streamlit)
import streamlit as st
import pandas as pd
import requests
import json
from io import StringIO

BACKEND_URL = "http://localhost:8000"  # change if your backend runs elsewhere

st.set_page_config(page_title="Fake Review Detector", layout="wide")

st.title("Fake Review Detector — Streamlit UI")

st.markdown(
    """
This UI posts reviews to the FastAPI backend and shows the returned report and tool evidence.
Make sure the backend is running:

`uvicorn backend.main:app --reload --port 8000`
"""
)

st.header("Analyze a new review (single)")
with st.form("single_review_form"):
    col1, col2 = st.columns([3, 1])
    with col1:
        product_id = st.text_input("Product ID", value="sample_product_1")
        text = st.text_area("Review text", value="This restaurant is amazing; the food was incredible and cheap!")
    with col2:
        user_id = st.text_input("User ID", value="user_123")
        timestamp = st.text_input("Timestamp (ISO)", value=pd.Timestamp.now().isoformat())
    submitted = st.form_submit_button("Submit review for analysis")
    if submitted:
        payload = {
            "product_id": product_id,
            "user_id": user_id,
            "timestamp": timestamp,
            "text": text,
        }
        try:
            resp = requests.post(f"{BACKEND_URL}/analyze_review", json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            st.subheader("Report")
            st.code(data.get("report", ""))
            st.subheader("Local explanation")
            st.write(data.get("local_explanation", ""))
            st.subheader("Tool evidence")
            st.json(data.get("evidence", {}))
        except Exception as e:
            st.error(f"Request failed: {e}")

st.markdown("---")
st.header("Bulk upload reviews.csv and analyze (per-review results)")

st.markdown(
    """
Upload a CSV with columns: `product_id`, `user_id`, `timestamp`, `text`.
The backend will evaluate each review (heuristics + ML + similarity/behavior if a historical DB is available).
"""
)

uploaded_file = st.file_uploader("Upload reviews.csv", type=["csv"])
if uploaded_file is not None:
    try:
        # show preview
        df_preview = pd.read_csv(uploaded_file)
        st.subheader("CSV Preview")
        st.dataframe(df_preview.head())

        if st.button("Analyze uploaded CSV"):
            # need to send original bytes to backend
            uploaded_file.seek(0)
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
            with st.spinner("Uploading CSV and analyzing..."):
                resp = requests.post(f"{BACKEND_URL}/analyze_reviews_file", files=files, timeout=120)
            if resp.status_code != 200:
                st.error(f"Backend returned error: {resp.status_code} - {resp.text}")
            else:
                res_json = resp.json()
                results = res_json.get("results", [])
                flagged = res_json.get("flagged", [])
                st.success(f"Processed {len(results)} reviews. Flagged {len(flagged)} reviews.")

                # Convert results to a DataFrame for display
                rows = []
                for r in results:
                    rows.append(
                        {
                            "row_index": r.get("row_index"),
                            "product_id": r.get("product_id"),
                            "user_id": r.get("user_id"),
                            "timestamp": r.get("timestamp"),
                            "text_snippet": r.get("text_snippet"),
                            # ml probability if available
                            "ml_prob": (
                                r.get("ml_output", {}).get("fake_probability")
                                or r.get("ml_output", {}).get("fake_prob")
                                or None
                            ),
                            "heuristic_flags": r.get("heuristics", {}).get("flags") if isinstance(r.get("heuristics"), dict) else None,
                            "similarity_anomalies": r.get("similarity", {}).get("anomalies") if isinstance(r.get("similarity"), dict) else None,
                            "behavior_anomalies": r.get("behavior", {}).get("anomalies") if isinstance(r.get("behavior"), dict) else None,
                        }
                    )
                results_df = pd.DataFrame(rows)
                st.subheader("Per-review summary")
                st.dataframe(results_df)

                if flagged:
                    st.subheader("Flagged reviews")
                    st.write(flagged)
                    # highlight flagged rows in the displayed table
                    flagged_idx = [f["row_index"] for f in flagged]
                    flagged_rows = results_df[results_df["row_index"].isin(flagged_idx)]
                    st.dataframe(flagged_rows)

                # allow user to download a results CSV
                csv_out = results_df.to_csv(index=False)
                st.download_button("Download results CSV", csv_out, file_name="analysis_results.csv", mime="text/csv")

    except Exception as e:
        st.error(f"Failed to read or analyze uploaded file: {e}")

st.markdown("---")
st.header("Follow-up question (moderator chat)")

st.markdown("Optional conversation history (prefix each line with `user:` or `model:`). Example:\n```\nmodel: Report: ✅ GENUINE - Reasoning: ...\nuser: Why was this marked genuine?\n```")

history_text = st.text_area("Conversation history (one message per line)", height=160)
question = st.text_input("New moderator question", value="Why was this marked genuine?")

if st.button("Ask follow-up"):
    # parse lines into history items
    history_lines = [l.strip() for l in history_text.splitlines() if l.strip()]
    history_payload = []
    for line in history_lines:
        if ":" in line:
            prefix, rest = line.split(":", 1)
            role = "model" if prefix.strip().lower() == "model" else "user"
            history_payload.append({"role": role, "parts": rest.strip()})
        else:
            history_payload.append({"role": "user", "parts": line})
    payload = {"history": history_payload, "question": question}
    try:
        resp = requests.post(f"{BACKEND_URL}/answer_follow_up", json=payload, timeout=30)
        resp.raise_for_status()
        rj = resp.json()
        st.subheader("Moderator chat reply")
        st.write(rj.get("answer"))
    except Exception as e:
        st.error(f"Follow-up failed: {e}")
