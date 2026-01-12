import os
import joblib

MODELS_DIR = "ml_models"
MODEL_NAME = "eurusd_m1_meta_lgbm.pkl"

path = os.path.join(MODELS_DIR, MODEL_NAME)
print(f"Trying to load: {path}")

if not os.path.exists(path):
    print("❌ Model file not found.")
else:
    artifact = joblib.load(path)
    model = artifact["model"]
    features = artifact["features"]
    print("✅ Model loaded.")
    print(f"Type: {type(model)}")
    print(f"Feature count: {len(features)}")
    print("First few features:", features[:10])
