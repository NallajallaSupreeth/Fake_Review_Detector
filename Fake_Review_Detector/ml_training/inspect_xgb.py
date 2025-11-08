# ml_training/inspect_xgb.py
import pickle, os, json, sys
from pprint import pprint

MODEL_PATH = "models/xgb_fake_review_model.pkl"

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def main():
    if not os.path.exists(MODEL_PATH):
        print("No model at", MODEL_PATH)
        sys.exit(1)
    model = load(MODEL_PATH)
    print("Model type:", type(model))
    # Try sklearn wrapper attributes
    for attr in ("n_features_in_", "feature_names_in_", "classes_", "booster"):
        if hasattr(model, attr):
            print(f"{attr}: {getattr(model, attr)}")

    # If sklearn wrapper exposing get_booster
    try:
        booster = model.get_booster() if hasattr(model, "get_booster") else model
        print("Booster type:", type(booster))
        # feature_names / feature_types
        for name in ("feature_names", "feature_types"):
            if hasattr(booster, name):
                val = getattr(booster, name)
                print(f"{name}: type={type(val)}, len={len(val) if val is not None else 'None'}")
                # print sample content (first 20)
                if val:
                    print("sample 0..20:", val[:20])
        # Try reading dump (first 200 chars)
        try:
            s = booster.get_dump(with_stats=False)
            if isinstance(s, list):
                print("booster.get_dump() returned list of length", len(s))
                print("dump sample (first tree, first 200 chars):")
                print(s[0][:200])
            else:
                print("booster.get_dump() returned:", str(s)[:400])
        except Exception as e:
            print("booster.get_dump() failed:", e)
    except Exception as e:
        print("Error inspecting booster:", e)

    # If the model pickled is a dict or custom object, dump its keys
    if isinstance(model, dict):
        print("Model is a dict with keys:", list(model.keys()))
        # show small sample of values
        for k in list(model.keys())[:20]:
            print(k, "->", type(model[k]), repr(model[k])[:200])
    print("\nDone inspection. Paste output to your chat if you want further diagnosis.")

if __name__ == "__main__":
    main()
