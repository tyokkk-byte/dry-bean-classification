
import joblib
import json
import xgboost
import os
import traceback

model_dir = "model"

try:
    print("1. Memuat SVM...")
    svm = joblib.load(os.path.join(model_dir, "svm_model.joblib"))
    print("SVM berhasil dimuat!")

    print("\n2. Memuat Random Forest...")
    rf = joblib.load(os.path.join(model_dir, "random_forest_model.joblib"))
    print("Random Forest berhasil dimuat!")

    print("\n3. Memuat XGBoost...")
    xgb = xgboost.XGBClassifier()
    xgb.load_model(os.path.join(model_dir, "xgboost_model.json"))
    print("XGBoost berhasil dimuat!")

    print("\n4. Memuat Label Encoder...")
    encoder = joblib.load(os.path.join(model_dir, "label_encoder.joblib"))
    print("Label Encoder berhasil dimuat!")

    print("\n5. Memuat Metadata...")
    with open(os.path.join(model_dir, "metadata.json"), "r") as f:
        metadata = json.load(f)
    print("Metadata berhasil dimuat!")

    print("\nFeature names:", metadata["feature_names"])
    print("Class names:", metadata["class_names"])

    print("\nSEMUA MODEL DAN KOMPONEN BERHASIL DIMUAT!")

except Exception:
    print("\nTERJADI ERROR:")
    traceback.print_exc()
