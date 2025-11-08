# backend/tools/ensemble.py
def weighted_ensemble(prob_lr: float, prob_xgb: float, w_lr=0.4, w_xgb=0.6):
    """Weighted combination of two probabilities."""
    final = (prob_lr * w_lr) + (prob_xgb * w_xgb)
    label = "Fake" if final >= 0.5 else "Genuine"
    return {"ensemble_prob": round(final, 4), "label": label}
