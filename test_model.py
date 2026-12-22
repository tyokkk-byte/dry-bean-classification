
import joblib
import traceback

file_path = "model/dry_bean_artifacts.joblib"

try:
    print("Mulai memuat model...")
    artifacts = joblib.load(file_path)

    print("\nModel berhasil dimuat!")
    print("Tipe data:", type(artifacts))

    if isinstance(artifacts, dict):
        print("Isi keys:", artifacts.keys())

except Exception:
    print("\nGagal memuat model:")
    traceback.print_exc()
