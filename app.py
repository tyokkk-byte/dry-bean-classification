
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import xgboost
from pathlib import Path

# =====================================================
# 1. KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="Dry Bean Classification",
    page_icon="🫘",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"


# =====================================================
# 2. MEMUAT MODEL DAN ARTIFACT TERPISAH
# =====================================================

@st.cache_resource
def load_artifacts():
    required_files = [
        "svm_model.joblib",
        "random_forest_model.joblib",
        "xgboost_model.json",
        "label_encoder.joblib",
        "metadata.json",
        "final_results.joblib"
    ]

    missing_files = [
        filename for filename in required_files
        if not (MODEL_DIR / filename).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "File berikut belum ditemukan di folder model: "
            + ", ".join(missing_files)
        )

    # Memuat model satu per satu
    svm_model = joblib.load(MODEL_DIR / "svm_model.joblib")
    rf_model = joblib.load(MODEL_DIR / "random_forest_model.joblib")

    xgb_model = xgboost.XGBClassifier()
    xgb_model.load_model(MODEL_DIR / "xgboost_model.json")

    # Memuat komponen pendukung
    encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")

    with open(MODEL_DIR / "metadata.json", "r", encoding="utf-8") as file:
        metadata = json.load(file)

    results = joblib.load(MODEL_DIR / "final_results.joblib")

    loaded_models = {
        "SVM Tuned": svm_model,
        "Random Forest Tuned": rf_model,
        "XGBoost Tuned": xgb_model
    }

    return {
        "best_models": loaded_models,
        "final_results": pd.DataFrame(results),
        "label_encoder": encoder,
        "feature_names": metadata["feature_names"],
        "class_names": metadata["class_names"]
    }


try:
    artifacts = load_artifacts()

    best_models = artifacts["best_models"]
    final_results = artifacts["final_results"]
    label_encoder = artifacts["label_encoder"]
    feature_names = list(artifacts["feature_names"])
    class_names = list(artifacts["class_names"])

except Exception as e:
    st.error(f"Gagal memuat model atau komponen pendukung: {e}")
    st.stop()


# =====================================================
# 3. MENCARI NILAI AWAL FITUR DARI SVM PIPELINE
# =====================================================

def get_feature_defaults():
    """
    Mengambil nilai rata-rata fitur dari StandardScaler
    yang tersimpan di dalam Pipeline SVM.
    """

    svm_model = best_models.get("SVM Tuned")

    if svm_model is not None and hasattr(svm_model, "named_steps"):

        for step in svm_model.named_steps.values():

            if hasattr(step, "mean_"):
                means = step.mean_

                if len(means) == len(feature_names):
                    return np.asarray(means, dtype=float), True

    return np.zeros(len(feature_names)), False


feature_defaults, has_defaults = get_feature_defaults()


# =====================================================
# 4. SIDEBAR DAN NAVIGASI
# =====================================================

st.sidebar.title("🫘 Dry Bean Classification")

st.sidebar.markdown(
    "Aplikasi klasifikasi jenis kacang kering "
    "menggunakan Machine Learning."
)

menu = st.sidebar.selectbox(
    "Pilih Menu",
    [
        "Dashboard Pemodelan",
        "Prediksi Klasifikasi",
        "Evaluasi Model"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Machine Learning Deployment"
)

st.sidebar.caption(
    "Model: SVM, Random Forest, XGBoost"
)


# =====================================================
# 5. DASHBOARD PEMODELAN
# =====================================================

if menu == "Dashboard Pemodelan":

    st.title("🫘 Dashboard Dry Bean Classification")

    st.write(
        "Dashboard untuk menampilkan informasi "
        "model Machine Learning yang telah dilatih "
        "dan melalui proses hyperparameter tuning."
    )

    st.divider()

    # Informasi utama
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Model",
        len(best_models)
    )

    col2.metric(
        "Jumlah Fitur",
        len(feature_names)
    )

    col3.metric(
        "Jumlah Kelas",
        len(class_names)
    )

    st.divider()

    # Model yang digunakan
    st.subheader("Model yang Digunakan")

    model_data = pd.DataFrame({
        "Nama Model": list(best_models.keys()),
        "Status": ["Loaded"] * len(best_models)
    })

    st.dataframe(
        model_data,
        use_container_width=True,
        hide_index=True
    )

    # Daftar fitur
    st.subheader("16 Fitur Dataset")

    feature_df = pd.DataFrame({
        "No": range(1, len(feature_names) + 1),
        "Nama Fitur": feature_names
    })

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    # Daftar kelas
    st.subheader("7 Kelas Kacang")

    class_df = pd.DataFrame({
        "No": range(1, len(class_names) + 1),
        "Nama Kelas": class_names
    })

    st.dataframe(
        class_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Ringkasan hasil evaluasi
    st.subheader("Ringkasan Hasil Evaluasi Model")

    st.dataframe(
        final_results,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 6. PREDIKSI KLASIFIKASI
# =====================================================


# =====================================================
# 6. PREDIKSI KLASIFIKASI
# =====================================================

elif menu == "Prediksi Klasifikasi":

    st.title("🔍 Prediksi Klasifikasi Dry Bean")

    st.write(
        "Masukkan karakteristik geometris biji kacang "
        "untuk memprediksi jenis varietas menggunakan "
        "model Machine Learning."
    )

    st.info(
        "Karakteristik yang digunakan berasal dari pengukuran "
        "citra digital biji kacang, bukan pengamatan warna "
        "atau tekstur kulit kacang."
    )

    if not has_defaults:
        st.warning(
            "Nilai awal fitur tidak berhasil diperoleh. "
            "Silakan masukkan nilai sesuai data pengujian."
        )

    st.divider()

    # -------------------------------------------------
    # MEMILIH MODEL
    # -------------------------------------------------

    st.subheader("1. Pemilihan Model")

    selected_model_name = st.selectbox(
        "Pilih Model Klasifikasi",
        list(best_models.keys())
    )

    selected_model = best_models[selected_model_name]

    st.divider()

    # -------------------------------------------------
    # INFORMASI FITUR
    # -------------------------------------------------

    feature_info = {
        "Area": (
            "Luas area biji kacang dalam piksel persegi."
        ),
        "Perimeter": (
            "Panjang keliling atau batas luar biji kacang."
        ),
        "MajorAxisLength": (
            "Panjang sumbu utama, yaitu sumbu terpanjang biji."
        ),
        "MinorAxisLength": (
            "Panjang sumbu minor, yaitu sumbu terpendek biji."
        ),
        "EquivDiameter": (
            "Diameter lingkaran yang memiliki luas setara "
            "dengan luas biji kacang."
        ),
        "ConvexArea": (
            "Luas area convex hull yang membungkus bentuk biji."
        ),
        "AspectRatio": (
            "Perbandingan panjang sumbu utama dan sumbu minor."
        ),
        "Roundness": (
            "Ukuran yang menggambarkan tingkat kebulatan biji."
        ),
        "Extent": (
            "Perbandingan luas biji dengan luas bounding box."
        ),
        "Eccentricity": (
            "Menggambarkan tingkat kelonjongan bentuk biji."
        ),
        "Solidity": (
            "Perbandingan luas biji dengan luas convex hull."
        ),
        "Compactness": (
            "Menggambarkan tingkat kekompakan bentuk biji."
        ),
        "ShapeFactor1": (
            "Faktor bentuk berdasarkan ukuran sumbu utama "
            "dan luas biji."
        ),
        "ShapeFactor2": (
            "Faktor bentuk berdasarkan ukuran sumbu minor "
            "dan luas biji."
        ),
        "ShapeFactor3": (
            "Faktor bentuk yang berkaitan dengan luas "
            "dan panjang sumbu utama."
        ),
        "ShapeFactor4": (
            "Faktor bentuk berdasarkan luas dan kedua "
            "sumbu geometris biji."
        )
    }

    feature_labels = {
        "Area": "Luas Area",
        "Perimeter": "Keliling Biji",
        "MajorAxisLength": "Panjang Sumbu Utama",
        "MinorAxisLength": "Panjang Sumbu Minor",
        "EquivDiameter": "Diameter Ekuivalen",
        "ConvexArea": "Luas Convex Hull",
        "AspectRatio": "Rasio Aspek",
        "Roundness": "Kebulatan",
        "Extent": "Rasio Luas Bounding Box",
        "Eccentricity": "Tingkat Kelonjongan",
        "Solidity": "Kepadatan Bentuk",
        "Compactness": "Kekompakan",
        "ShapeFactor1": "Faktor Bentuk 1",
        "ShapeFactor2": "Faktor Bentuk 2",
        "ShapeFactor3": "Faktor Bentuk 3",
        "ShapeFactor4": "Faktor Bentuk 4"
    }

    # -------------------------------------------------
    # KELOMPOK FITUR
    # -------------------------------------------------

    feature_groups = {
        "2. Ukuran Biji Kacang": [
            "Area",
            "Perimeter",
            "MajorAxisLength",
            "MinorAxisLength",
            "EquivDiameter",
            "ConvexArea"
        ],

        "3. Karakteristik Bentuk Biji": [
            "AspectRatio",
            "Roundness",
            "Extent",
            "Eccentricity",
            "Solidity",
            "Compactness"
        ],

        "4. Faktor Geometris Bentuk": [
            "ShapeFactor1",
            "ShapeFactor2",
            "ShapeFactor3",
            "ShapeFactor4"
        ]
    }

    st.subheader("Input Karakteristik Dry Bean")

    st.caption(
        "Terdapat 16 fitur yang harus diisi. "
        "Nilai awal menggunakan rata-rata fitur dari "
        "StandardScaler SVM Tuned."
    )

    input_values = {}

    # Mengambil fitur sesuai kelompok
    for group_name, group_features in feature_groups.items():

        available_features = [
            feature for feature in group_features
            if feature in feature_names
        ]

        if not available_features:
            continue

        st.markdown(f"### {group_name}")

        columns = st.columns(2)

        for i, feature in enumerate(available_features):

            feature_index = feature_names.index(feature)

            default_value = float(
                feature_defaults[feature_index]
            )

            step_value = max(
                abs(default_value) * 0.001,
                0.000001
            )

            with columns[i % 2]:

                input_values[feature] = st.number_input(
                    label=feature_labels.get(feature, feature),
                    value=default_value,
                    step=step_value,
                    format="%.6f",
                    help=(
                        feature_info.get(feature, "")
                        + f" Nama fitur dataset: {feature}."
                    ),
                    key=f"feature_input_{feature_index}"
                )

        st.divider()

    # Memastikan seluruh fitur dataset sudah tersedia
    missing_features = [
        feature for feature in feature_names
        if feature not in input_values
    ]

    if missing_features:

        st.error(
            "Fitur berikut belum memiliki pengaturan input: "
            + ", ".join(missing_features)
        )

        st.stop()

    # -------------------------------------------------
    # TOMBOL PREDIKSI
    # -------------------------------------------------

    if st.button(
        "🔍 Lakukan Prediksi",
        type="primary",
        use_container_width=True
    ):

        try:

            # Menyiapkan input sesuai urutan training
            input_df = pd.DataFrame(
                [input_values],
                columns=feature_names
            )

            # Melakukan prediksi
            prediction = selected_model.predict(input_df)

            predicted_label = int(prediction[0])

            # Mengembalikan label ke nama kelas asli
            predicted_class = label_encoder.inverse_transform(
                [predicted_label]
            )[0]

            st.success("Prediksi berhasil dilakukan!")

            st.subheader("5. Hasil Prediksi")

            st.metric(
                "Jenis Kacang yang Diprediksi",
                str(predicted_class)
            )

            st.write(
                f"Model yang digunakan: **{selected_model_name}**"
            )

            # Menampilkan probabilitas jika tersedia
            if hasattr(selected_model, "predict_proba"):

                probabilities = selected_model.predict_proba(
                    input_df
                )[0]

                model_classes = getattr(
                    selected_model,
                    "classes_",
                    np.arange(len(probabilities))
                )

                probability_labels = []

                for label in model_classes:

                    try:

                        decoded = label_encoder.inverse_transform(
                            [int(label)]
                        )[0]

                    except (ValueError, TypeError, IndexError):

                        decoded = str(label)

                    probability_labels.append(str(decoded))

                probability_df = pd.DataFrame({
                    "Kelas": probability_labels,
                    "Probabilitas (%)": probabilities * 100
                })

                probability_df = probability_df.sort_values(
                    "Probabilitas (%)",
                    ascending=False
                )

                st.subheader("Probabilitas Setiap Kelas")

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    probability_df.set_index("Kelas")
                )

            else:

                st.info(
                    "Model ini tidak menyediakan predict_proba(). "
                    "Hasil prediksi kelas tetap dapat ditampilkan, "
                    "tetapi probabilitas kelas tidak tersedia."
                )

            # Menampilkan data input
            with st.expander("Lihat Data Input"):

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat prediksi: {e}"
            )


# =====================================================
# 7. EVALUASI MODEL
# =====================================================

elif menu == "Evaluasi Model":

    st.title("📊 Evaluasi Model")

    st.write(
        "Perbandingan performa ketiga model "
        "berdasarkan hasil evaluasi akhir setelah tuning."
    )

    st.divider()

    st.subheader("Tabel Evaluasi Akhir")

    st.dataframe(
        final_results,
        use_container_width=True,
        hide_index=True
    )

    # Menentukan kolom model
    model_column = next(
        (
            col for col in final_results.columns
            if str(col).strip().lower() in
            ["model", "nama model", "model_name"]
        ),
        None
    )

    # Menampilkan grafik metrik
    metric_columns = [
        col for col in final_results.columns
        if str(col).strip().lower() in [
            "accuracy",
            "precision",
            "recall",
            "f1 macro",
            "f1 weighted",
            "f1_macro",
            "f1_weighted"
        ]
    ]

    if metric_columns:

        st.subheader("Grafik Perbandingan Performa")

        chart_data = final_results[
            metric_columns
        ].copy()

        if model_column is not None:

            chart_data.index = final_results[
                model_column
            ].astype(str)

        else:

            chart_data.index = [
                f"Model {i+1}"
                for i in range(len(chart_data))
            ]

        st.bar_chart(
            chart_data,
            use_container_width=True
        )

    else:

        st.warning(
            "Kolom metrik evaluasi tidak ditemukan "
            "dalam format yang dikenali."
        )

    st.divider()

    # Menampilkan model terbaik berdasarkan F1 Macro
    f1_macro_column = next(
        (
            col for col in final_results.columns
            if str(col).strip().lower() in
            ["f1 macro", "f1_macro"]
        ),
        None
    )

    if f1_macro_column is not None:

        if model_column is not None:

            numeric_f1 = pd.to_numeric(
                final_results[f1_macro_column],
                errors="coerce"
            )

            if numeric_f1.notna().any():

                best_index = numeric_f1.idxmax()

                best_model_name = final_results.loc[
                    best_index, model_column
                ]

                best_score = numeric_f1.loc[best_index]

                st.subheader("Model Terbaik Berdasarkan F1 Macro")

                st.success(
                    f"Model terbaik: {best_model_name}"
                )

                st.metric(
                    "F1 Macro",
                    f"{best_score:.4f}"
                )

    st.caption(
        "Seluruh hasil evaluasi diambil dari artifact "
        "hasil eksperimen dan tuning model."
    )


# =====================================================
# 8. FOOTER
# =====================================================

st.divider()

st.caption(
    "Dry Bean Classification | Machine Learning Deployment"
)
