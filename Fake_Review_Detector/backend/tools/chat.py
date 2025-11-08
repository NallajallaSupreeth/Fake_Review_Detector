# backend/tools/chat.py
def local_chat_response(question: str, last_report: str) -> str:
    """Simple rule-based fallback for chat interface."""
    q = question.lower()
    if "why" in q:
        return f"The review was flagged because: {last_report}"
    if "probability" in q:
        return f"The model estimated a fake probability of {last_report.split('Probability=')[-1].split('.')[0]}%."
    if "similar" in q or "repetition" in q:
        return "The system detected repeated or semantically similar wording across other reviews."
    return "I'm your analyst assistant — I can explain why reviews were flagged or how the system detected patterns."
