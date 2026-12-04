import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.metrics import roc_auc_score

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Hybrid AI HAR - Kelompok A6",
    page_icon="🏃",
    layout="wide",
)

ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]
PROBABILITY_COLUMNS = [f"prob_{name}" for name in ACTIVITY_NAMES]
DEFAULT_PROBABILITIES = [
    0.000418, 0.000999, 0.000537,
    0.222211, 0.764991, 0.010844,
]

# Snapshot berasal dari evaluasi W15 pada 2.947 sampel test.
W15_METRICS = {
    "samples": 2947,
    "correct": 2370,
    "incorrect": 577,
    "accuracy": 0.8042076688,
    "mean_confidence_correct": 0.7093,
    "mean_confidence_incorrect": 0.5029,
    "roc_auc": 0.7523510227,
}
W15_CATEGORY_COUNTS = pd.DataFrame(
    [
        {"Status Prediksi": "Benar", "Low": 224, "Moderate": 531, "High": 1615},
        {"Status Prediksi": "Salah", "Low": 177, "Moderate": 236, "High": 164},
    ]
)


@st.cache_resource
def build_fuzzy_system():
    """Membangun Mamdani FIS dengan parameter dan 8 rules dari W15."""
    pmax = ctrl.Antecedent(
        np.linspace(1 / 6, 1.0, 835),
        "maximum_probability",
    )
    margin = ctrl.Antecedent(
        np.linspace(0.0, 1.0, 1001),
        "probability_margin",
    )
    confidence = ctrl.Consequent(
        np.linspace(0.0, 1.0, 1001),
        "activity_confidence",
    )

    # Maximum Probability membership functions
    pmax["low"] = fuzz.trapmf(pmax.universe, [1 / 6, 1 / 6, 0.30, 0.50])
    pmax["medium"] = fuzz.trimf(pmax.universe, [0.30, 0.55, 0.80])
    pmax["high"] = fuzz.trapmf(pmax.universe, [0.65, 0.82, 1.00, 1.00])

    # Probability Margin membership functions
    margin["low"] = fuzz.trapmf(margin.universe, [0.00, 0.00, 0.10, 0.25])
    margin["medium"] = fuzz.trimf(margin.universe, [0.10, 0.35, 0.60])
    margin["high"] = fuzz.trapmf(margin.universe, [0.30, 0.55, 1.00, 1.00])

    # Activity Confidence output membership functions
    confidence["low"] = fuzz.trapmf(
        confidence.universe, [0.00, 0.00, 0.20, 0.40]
    )
    confidence["moderate"] = fuzz.trimf(
        confidence.universe, [0.20, 0.50, 0.80]
    )
    confidence["high"] = fuzz.trapmf(
        confidence.universe, [0.60, 0.80, 1.00, 1.00]
    )

    # Delapan rules yang dipakai pada evaluasi W15.
    rules = [
        ctrl.Rule(pmax["low"] & margin["low"], confidence["low"]),
        ctrl.Rule(pmax["low"] & margin["medium"], confidence["low"]),
        ctrl.Rule(pmax["low"] & margin["high"], confidence["moderate"]),
        ctrl.Rule(pmax["medium"] & margin["low"], confidence["low"]),
        ctrl.Rule(pmax["medium"] & margin["medium"], confidence["moderate"]),
        ctrl.Rule(pmax["medium"] & margin["high"], confidence["high"]),
        ctrl.Rule(pmax["high"] & margin["medium"], confidence["high"]),
        ctrl.Rule(pmax["high"] & margin["high"], confidence["high"]),
    ]

    return {
        "pmax": pmax,
        "margin": margin,
        "confidence": confidence,
        "rules": rules,
        "system": ctrl.ControlSystem(rules),
    }


def run_fis(probabilities, fis):
    """Menghitung Activity Confidence untuk satu vektor enam probabilitas."""
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (6,):
        raise ValueError("Masukkan tepat enam probabilitas kelas.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Semua probabilitas harus berupa angka valid.")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("Nilai probabilitas harus berada pada rentang 0 sampai 1.")
    if not np.isclose(values.sum(), 1.0, atol=1e-4, rtol=0.0):
        raise ValueError(
            f"Total probabilitas = {values.sum():.6f}. "
            "Pastikan jumlah enam probabilitas sama dengan 1."
        )

    sorted_values = np.sort(values)
    p_max = float(sorted_values[-1])
    p_second = float(sorted_values[-2])
    probability_margin = p_max - p_second
    predicted_activity = ACTIVITY_NAMES[int(np.argmax(values))]

    simulation = ctrl.ControlSystemSimulation(fis["system"], cache=False)
    simulation.input["maximum_probability"] = p_max
    simulation.input["probability_margin"] = probability_margin
    simulation.compute()
    score = float(simulation.output["activity_confidence"])

    output = fis["confidence"]
    degrees = {
        "Low": float(fuzz.interp_membership(
            output.universe, output["low"].mf, score
        )),
        "Moderate": float(fuzz.interp_membership(
            output.universe, output["moderate"].mf, score
        )),
        "High": float(fuzz.interp_membership(
            output.universe, output["high"].mf, score
        )),
    }
    category = max(degrees, key=degrees.get)

    return {
        "predicted_activity": predicted_activity,
        "maximum_probability": p_max,
        "second_probability": p_second,
        "probability_margin": probability_margin,
        "confidence_score": score,
        "confidence_category": category,
        "membership_degrees": degrees,
    }


def plot_membership_functions(fis):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    specs = [
        (fis["pmax"], "Maximum Probability", (1 / 6, 1.0)),
        (fis["margin"], "Probability Margin", (0.0, 1.0)),
        (fis["confidence"], "Activity Confidence", (0.0, 1.0)),
    ]
    for ax, (variable, title, xlim) in zip(axes, specs):
        for term in variable.terms:
            ax.plot(variable.universe, variable[term].mf, label=term.title())
        ax.set_title(title)
        ax.set_xlabel("Nilai")
        ax.set_ylabel("Derajat keanggotaan")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    return fig


def evaluate_probability_csv(uploaded_file, fis):
    """Validasi batch dari CSV probabilitas hasil CNN-LSTM W12."""
    df = pd.read_csv(uploaded_file)
    required = ["actual_label", "predicted_label"] + PROBABILITY_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError("Kolom CSV tidak lengkap: " + ", ".join(missing))
    if df.empty:
        raise ValueError("CSV tidak berisi data.")

    probs = df[PROBABILITY_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    if not np.all(np.isfinite(probs)):
        raise ValueError("Kolom probabilitas mengandung nilai kosong/tidak valid.")
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Probabilitas harus berada pada rentang 0 sampai 1.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4, rtol=0.0):
        raise ValueError("Ada baris dengan jumlah probabilitas tidak sama dengan 1.")

    actual = pd.to_numeric(df["actual_label"], errors="coerce").to_numpy()
    predicted = pd.to_numeric(df["predicted_label"], errors="coerce").to_numpy()
    if np.isnan(actual).any() or np.isnan(predicted).any():
        raise ValueError("Label aktual/prediksi mengandung nilai tidak valid.")
    actual = actual.astype(int)
    predicted = predicted.astype(int)
    if np.any((actual < 0) | (actual > 5) | (predicted < 0) | (predicted > 5)):
        raise ValueError("Label aktivitas harus berupa indeks 0 sampai 5.")
    if not np.array_equal(probs.argmax(axis=1), predicted):
        raise ValueError("predicted_label tidak sesuai argmax enam probabilitas.")

    rows = []
    progress = st.progress(0, text="Menghitung fuzzy confidence untuk data CSV...")
    for i, vector in enumerate(probs):
        result = run_fis(vector, fis)
        rows.append({
            "predicted_activity_from_probabilities": result["predicted_activity"],
            "maximum_probability": result["maximum_probability"],
            "probability_margin": result["probability_margin"],
            "fis_score": result["confidence_score"],
            "fis_category": result["confidence_category"],
            "prediction_correct": bool(actual[i] == predicted[i]),
        })
        if (i + 1) % 25 == 0 or i + 1 == len(probs):
            progress.progress((i + 1) / len(probs), text=f"Memproses {i+1:,}/{len(probs):,}")
    progress.empty()

    result_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    result_df["actual_activity"] = [ACTIVITY_NAMES[i] for i in actual]
    result_df["predicted_activity"] = [ACTIVITY_NAMES[i] for i in predicted]
    result_df["prediction_status"] = np.where(
        result_df["prediction_correct"], "Benar", "Salah"
    )
    y_true = result_df["prediction_correct"].astype(int).to_numpy()
    scores = result_df["fis_score"].to_numpy()
    auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan")
    return result_df, auc


# ============================================================
# HEADER DAN NAVIGASI DASHBOARD KELOMPOK A6
# ============================================================
st.title("🏃 Intelligent Human Activity Recognition (HAR) System")
st.caption(
    "Tugas Besar Kecerdasan Buatan (TE2514031) | "
    "Hybrid Intelligent System: GA + PSO + CNN-LSTM + Fuzzy Logic"
)

st.sidebar.header("Navigasi Sistem")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Project Overview",
        "2. Dataset Explorer (EDA)",
        "3. GA Optimization",
        "4. PSO Optimization",
        "5. Neural Network (CNN-LSTM)",
        "6. Fuzzy Inference System",
        "7. Prediction / Simulation",
        "8. Model Comparison",
    ],
)
st.sidebar.markdown("---")
st.sidebar.info(
    "**Status Progres:** Minggu 12 (EDA, Baseline CNN-LSTM & Kerangka Dashboard) "
    "| Minggu 15 (FIS Mamdani)\n\n"
    "**Kelompok A6 - Kelas A**\nInstitut Teknologi Kalimantan"
)

# ============================================================
# HALAMAN 1: PROJECT OVERVIEW (DIPERTAHANKAN DARI DASHBOARD W12)
# ============================================================
if menu == "1. Project Overview":
    st.subheader("Gambaran Umum Proyek & Arsitektur Sistem")
    col1, col2 = st.columns([1.3, 1])
    with col1:
        st.markdown(
            """
            **Latar Belakang Masalah:**  
            Pengenalan aktivitas fisik manusia (*Human Activity Recognition*) berbasis sensor *smartphone* (*accelerometer* dan *gyroscope*) memiliki dimensi fitur yang sangat besar (561 fitur). Tanpa penyaringan fitur dan penyetelan arsitektur yang tepat, model prediksi rentan mengalami komputasi lambat dan *overfitting*.

            **Alur Kerja Sistem Hibrida (Pipeline):**
            1. **Dataset UCI ID 240 & Preprocessing:** Normalisasi *StandardScaler* (fit hanya pada data latih untuk mencegah *data leakage*).
            2. **Genetic Algorithm (GA):** Menyeleksi subset fitur sensor paling informatif dari 561 fitur.
            3. **Particle Swarm Optimization (PSO):** Mengoptimasi *hyperparameter* CNN-LSTM (*filter, kernel, LSTM units, dropout, learning rate*).
            4. **CNN-LSTM:** Ekstraksi pola spasial-temporal untuk klasifikasi 6 aktivitas fisik.
            5. **Fuzzy Logic (FIS):** Menentukan tingkat keyakinan deteksi (*Activity / State Confidence*).
            """
        )
    with col2:
        st.markdown("**Identitas Kelompok A6:**")
        anggota_df = pd.DataFrame(
            {
                "NIM": ["04231033", "04231082", "04231052", "04231015"],
                "Nama Mahasiswa": [
                    "Ferry Kurniawan", "Stepanus Pabarrung",
                    "Muhammad Fadhilah Rahman", "Balin Priya Suhada",
                ],
                "Fokus Peran": [
                    "Pipeline & Baseline CNN-LSTM",
                    "Genetic Algorithm (Feature Selection)",
                    "PSO Tuning & Evaluasi Model",
                    "Fuzzy Logic & Streamlit Dashboard",
                ],
            }
        )
        st.dataframe(anggota_df, use_container_width=True, hide_index=True)
        st.markdown(
            """
            - **Mata Kuliah:** Kecerdasan Buatan (TE2514031)  
            - **Dosen Pengampu:** Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.  
            - **Dataset:** UCI Machine Learning Repository (ID 240)
            """
        )

# ============================================================
# HALAMAN 2: DATASET EXPLORER (EDA) — DIPERTAHANKAN DARI W12
# ============================================================
elif menu == "2. Dataset Explorer (EDA)":
    st.subheader("Eksplorasi Dataset UCI HAR (ID 240)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sampel", "10.299 baris")
    m2.metric("Jumlah Fitur Sensor", "561 fitur")
    m3.metric("Missing Values", "0 (Bersih)")
    m4.metric("Rentang Nilai Mentah", "[-1.00, 1.00]")

    st.markdown("### Distribusi Sampel per Kelas Aktivitas")
    eda_df = pd.DataFrame(
        {
            "Aktivitas": ACTIVITY_NAMES,
            "Train (7.352)": [1226, 1073, 986, 1286, 1374, 1407],
            "Test (2.947)": [496, 471, 420, 491, 532, 537],
            "Total": [1722, 1544, 1406, 1777, 1906, 1944],
            "Persentase (%)": [16.72, 14.99, 13.65, 17.25, 18.51, 18.88],
        }
    )
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.dataframe(eda_df, use_container_width=True, hide_index=True)
    with c2:
        chart_df = eda_df.set_index("Aktivitas")[["Train (7.352)", "Test (2.947)"]]
        st.bar_chart(chart_df)
    st.success(
        "Kesimpulan EDA: Seluruh kelas tersebar seimbang (13,65% - 18,88%) "
        "dan bebas dari missing values."
    )

# ============================================================
# HALAMAN 3: GA OPTIMIZATION — BAGIAN ANGGOTA GA TETAP
# ============================================================
elif menu == "3. GA Optimization":
    st.subheader("Genetic Algorithm (GA) - Seleksi Fitur Sensor")
    st.warning("🚧 Tahap pengembangan: implementasi seleksi fitur kromosom biner dari 561 fitur sensor.")
    st.markdown(
        """
        **Rancangan Komponen GA:**
        - **Representasi Kromosom:** Vektor biner panjang 561 (`1` = fitur dipilih, `0` = fitur dibuang).
        - **Fungsi Fitness:** Kombinasi akurasi validasi model dan penalti jumlah fitur terpilih.
        - **Output yang Akan Ditampilkan:** Kurva konvergensi fitness per generasi, daftar sensor dominan terpilih, dan perbandingan waktu komputasi.
        """
    )

# ============================================================
# HALAMAN 4: PSO OPTIMIZATION — BAGIAN ANGGOTA PSO TETAP
# ============================================================
elif menu == "4. PSO Optimization":
    st.subheader("Particle Swarm Optimization (PSO) - Hyperparameter Tuning")
    st.warning("🚧 Tahap pengembangan: optimasi otomatis hyperparameter arsitektur CNN-LSTM.")
    st.markdown(
        """
        **Ruang Pencarian (Search Space) PSO:**
        - **Conv1D Filters:** `[16, 32, 64, 128]`
        - **Kernel Size:** `[3, 5, 7]`
        - **LSTM Units:** `[32, 64, 128]`
        - **Dropout Rate:** `[0.1 - 0.5]`
        - **Learning Rate:** `[1e-4 - 1e-2]`
        """
    )

# ============================================================
# HALAMAN 5: CNN-LSTM — BASELINE W12 DIPERTAHANKAN
# ============================================================
elif menu == "5. Neural Network (CNN-LSTM)":
    st.subheader("Arsitektur & Hasil Evaluasi Baseline CNN-LSTM (Minggu 12)")
    col_a, col_b = st.columns([1, 1.3])
    with col_a:
        st.markdown(
            """
            **Arsitektur Baseline:**
            - `Input(shape=(561, 1))`
            - `Conv1D(filters=32, kernel_size=3, activation='relu')`
            - `MaxPooling1D(pool_size=2)`
            - `LSTM(units=64)`
            - `Dropout(0.3)`
            - `Dense(6, activation='softmax')`
            """
        )
        st.metric("Test Accuracy (Baseline W12)", "81.51%", "2.947 sampel uji")
    with col_b:
        st.markdown("**Classification Report (Data Uji):**")
        report_df = pd.DataFrame(
            {
                "Kelas Aktivitas": ACTIVITY_NAMES,
                "Precision": [0.75, 0.76, 0.71, 0.84, 0.81, 0.99],
                "Recall": [0.66, 0.74, 0.81, 0.82, 0.85, 1.00],
                "F1-Score": [0.70, 0.75, 0.76, 0.83, 0.83, 1.00],
                "Support": [496, 471, 420, 491, 532, 537],
            }
        )
        st.dataframe(report_df, use_container_width=True, hide_index=True)

# ============================================================
# HALAMAN 6: FUZZY INFERENCE SYSTEM — IMPLEMENTASI W15 BALIN
# ============================================================
elif menu == "6. Fuzzy Inference System":
    st.subheader("Fuzzy Logic Layer - Activity / State Confidence")
    st.markdown(
        "FIS Mamdani mengevaluasi confidence keluaran CNN-LSTM menggunakan "
        "Maximum Probability dan Probability Margin."
    )
    st.info(
        "Activity Confidence merupakan skor hasil inferensi fuzzy, bukan "
        "probabilitas prediksi pasti benar dan bukan akurasi klasifikasi."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sampel evaluasi W15", f'{W15_METRICS["samples"]:,}')
    m2.metric("Akurasi dari CSV W15", f'{W15_METRICS["accuracy"] * 100:.2f}%')
    m3.metric("ROC-AUC FIS", f'{W15_METRICS["roc_auc"]:.4f}')
    m4.metric("Jumlah Fuzzy Rules", "8")
    st.write(
        f'Mean confidence prediksi benar: **{W15_METRICS["mean_confidence_correct"]:.4f}**  '
        f'| Mean confidence prediksi salah: **{W15_METRICS["mean_confidence_incorrect"]:.4f}**'
    )
    st.markdown("### Distribusi kategori pada evaluasi W15")
    st.dataframe(W15_CATEGORY_COUNTS, use_container_width=True, hide_index=True)

    fis = build_fuzzy_system()
    with st.expander("Membership Function dan Fuzzy Rule Base", expanded=True):
        st.pyplot(plot_membership_functions(fis), use_container_width=True)
        rules_df = pd.DataFrame(
            [
                [1, "Pmax Low AND Margin Low", "Low"],
                [2, "Pmax Low AND Margin Medium", "Low"],
                [3, "Pmax Low AND Margin High", "Moderate"],
                [4, "Pmax Medium AND Margin Low", "Low"],
                [5, "Pmax Medium AND Margin Medium", "Moderate"],
                [6, "Pmax Medium AND Margin High", "High"],
                [7, "Pmax High AND Margin Medium", "High"],
                [8, "Pmax High AND Margin High", "High"],
            ],
            columns=["Rule", "Kondisi", "Output"],
        )
        st.dataframe(rules_df, use_container_width=True, hide_index=True)

    st.markdown("### Validasi batch dari probabilitas CNN-LSTM")
    st.caption(
        "Unggah CSV ekspor W12 yang memuat actual_label, predicted_label, "
        "dan enam kolom probabilitas kelas."
    )
    uploaded_csv = st.file_uploader(
        "Upload cnn_lstm_test_probabilities.csv",
        type=["csv"],
        key="fis_w15_batch_upload",
    )
    if uploaded_csv is not None:
        try:
            with st.spinner("Menghitung FIS pada seluruh data..."):
                eval_df, auc_value = evaluate_probability_csv(uploaded_csv, fis)
            correct = eval_df["prediction_correct"]
            a, b, c = st.columns(3)
            a.metric("Jumlah sampel", f"{len(eval_df):,}")
            b.metric("Akurasi CNN-LSTM dari CSV", f"{correct.mean() * 100:.2f}%")
            c.metric("ROC-AUC FIS", f"{auc_value:.4f}")
            st.markdown("**Rata-rata dan median Activity Confidence**")
            score_summary = (
                eval_df.groupby("prediction_status")["fis_score"]
                .agg(["count", "mean", "median"])
                .reindex(["Benar", "Salah"])
                .round(4)
            )
            st.dataframe(score_summary, use_container_width=True)
            st.markdown("**Distribusi kategori FIS**")
            category_summary = pd.crosstab(
                eval_df["prediction_status"], eval_df["fis_category"]
            ).reindex(
                index=["Benar", "Salah"],
                columns=["Low", "Moderate", "High"],
                fill_value=0,
            )
            st.dataframe(category_summary, use_container_width=True)
            st.download_button(
                "Download hasil evaluasi FIS",
                data=eval_df.to_csv(index=False).encode("utf-8"),
                file_name="fis_test_evaluation_results.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Validasi CSV gagal: {exc}")

# ============================================================
# HALAMAN 7: PREDICTION / SIMULATION — TERHUBUNG KE FIS W15
# ============================================================
elif menu == "7. Prediction / Simulation":
    st.subheader("Simulasi Prediksi Aktivitas & Keputusan Fuzzy")
    st.caption(
        "Masukkan enam probabilitas softmax dari CNN-LSTM. "
        "FIS akan menghitung Maximum Probability, Probability Margin, dan Activity Confidence."
    )
    fis = build_fuzzy_system()
    with st.form("prediction_fis_form"):
        probability_cols = st.columns(3)
        probabilities = []
        for i, activity in enumerate(ACTIVITY_NAMES):
            with probability_cols[i % 3]:
                probabilities.append(
                    st.number_input(
                        activity,
                        min_value=0.0,
                        max_value=1.0,
                        value=float(DEFAULT_PROBABILITIES[i]),
                        step=0.001,
                        format="%.6f",
                        key=f"prediction_probability_{i}",
                    )
                )
        submitted = st.form_submit_button("Jalankan Prediksi dan FIS")

    if submitted:
        try:
            result = run_fis(probabilities, fis)
            st.success(f'Prediksi aktivitas CNN-LSTM: **{result["predicted_activity"]}**')
            a, b, c, d = st.columns(4)
            a.metric("Maximum Probability", f'{result["maximum_probability"]:.4f}')
            b.metric("Probability Margin", f'{result["probability_margin"]:.4f}')
            c.metric("Activity Confidence", f'{result["confidence_score"]:.4f}')
            d.metric("Kategori FIS", result["confidence_category"])
            st.markdown("**Derajat keanggotaan output**")
            st.dataframe(
                pd.DataFrame([result["membership_degrees"]]),
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(str(exc))

# ============================================================
# HALAMAN 8: MODEL COMPARISON — KERANGKA W12 DIPERTAHANKAN
# ============================================================
elif menu == "8. Model Comparison":
    st.subheader("Tabel Eksperimen Pembanding (Ablation Study)")
    comp_df = pd.DataFrame(
        {
            "Kode": ["Model A", "Model B", "Model C", "Model D", "Model E"],
            "Konfigurasi": [
                "Baseline CNN-LSTM",
                "GA + CNN-LSTM",
                "PSO + CNN-LSTM",
                "GA + PSO + CNN-LSTM",
                "GA + PSO + CNN-LSTM + Fuzzy",
            ],
            "Jumlah Fitur": ["561", "Target M13", "561", "Target M14", "Target M15"],
            "Test Accuracy": ["81.51%", "Menunggu M13", "Menunggu M14", "Menunggu M14", "Menunggu hasil model final"],
            "Status": ["Selesai (M12)", "Terjadwal M13", "Terjadwal M14", "Terjadwal M14", "FIS dievaluasi terpisah pada W15"],
        }
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.caption(
        "Skor FIS W15 (ROC-AUC 0,7524) mengukur pemeringkatan confidence "
        "prediksi benar/salah, bukan Test Accuracy model klasifikasi."
    )
