"""
Fuzzy Inference System — Activity Confidence
Balin Priya Suhada | Kelompok A6 | UCI HAR

This is a FIS-only Streamlit reference app. It is intentionally standalone:
it does not contain or replace the group's CNN-LSTM, GA, PSO, or main app.py.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.metrics import roc_auc_score

ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]
PROBABILITY_COLUMNS = [f"prob_{name}" for name in ACTIVITY_NAMES]

# Snapshot of the completed W15 evaluation.
W15_METRICS = {
    "samples": 2947,
    "correct": 2370,
    "incorrect": 577,
    "accuracy": 0.8042076688,
    "mean_confidence_correct": 0.7093,
    "mean_confidence_incorrect": 0.5029,
    "roc_auc": 0.7523510227,
}
CATEGORY_COUNTS = pd.DataFrame(
    [
        {"Prediction": "Benar", "Low": 224, "Moderate": 531, "High": 1615},
        {"Prediction": "Salah", "Low": 177, "Moderate": 236, "High": 164},
    ]
)
DEFAULT_PROBABILITIES = [
    0.000418, 0.000999, 0.000537,
    0.222211, 0.764991, 0.010844,
]


@st.cache_resource
def build_fis():
    """Create the W15 Mamdani system with the evaluated 8-rule base."""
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

    # Maximum Probability MFs
    pmax["low"] = fuzz.trapmf(pmax.universe, [1 / 6, 1 / 6, 0.30, 0.50])
    pmax["medium"] = fuzz.trimf(pmax.universe, [0.30, 0.55, 0.80])
    pmax["high"] = fuzz.trapmf(pmax.universe, [0.65, 0.82, 1.00, 1.00])

    # Probability Margin MFs
    margin["low"] = fuzz.trapmf(margin.universe, [0.00, 0.00, 0.10, 0.25])
    margin["medium"] = fuzz.trimf(margin.universe, [0.10, 0.35, 0.60])
    margin["high"] = fuzz.trapmf(margin.universe, [0.30, 0.55, 1.00, 1.00])

    # Activity Confidence output MFs
    confidence["low"] = fuzz.trapmf(
        confidence.universe, [0.00, 0.00, 0.20, 0.40]
    )
    confidence["moderate"] = fuzz.trimf(
        confidence.universe, [0.20, 0.50, 0.80]
    )
    confidence["high"] = fuzz.trapmf(
        confidence.universe, [0.60, 0.80, 1.00, 1.00]
    )

    # Eight rules used in the W15 validation.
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


def validate_probabilities(probabilities):
    """Validate six class probabilities without silently normalizing them."""
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (6,):
        raise ValueError("Masukkan tepat enam nilai probabilitas.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Semua nilai harus berupa angka yang valid.")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("Setiap probabilitas harus berada pada rentang 0 sampai 1.")
    if not np.isclose(values.sum(), 1.0, atol=1e-4, rtol=0.0):
        raise ValueError(
            f"Total probabilitas adalah {values.sum():.6f}, bukan 1. "
            "Nilai tidak dinormalisasi otomatis."
        )
    return values


def evaluate_fis(probabilities, fis):
    values = validate_probabilities(probabilities)
    ranked = np.sort(values)
    p_max = float(ranked[-1])
    p_second = float(ranked[-2])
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


def membership_figure(fis):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    specifications = [
        (fis["pmax"], "Maximum Probability", (1 / 6, 1.0)),
        (fis["margin"], "Probability Margin", (0.0, 1.0)),
        (fis["confidence"], "Activity Confidence", (0.0, 1.0)),
    ]
    for ax, (variable, title, xlim) in zip(axes, specifications):
        for term in variable.terms:
            ax.plot(variable.universe, variable[term].mf, label=term.title())
        ax.set_title(title)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Input / output value")
        ax.set_ylabel("Membership degree")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    return fig


def evaluate_csv(uploaded_csv, fis):
    df = pd.read_csv(uploaded_csv)
    missing = [c for c in PROBABILITY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Kolom probabilitas tidak lengkap: " + ", ".join(missing)
        )
    if not {"actual_label", "predicted_label"}.issubset(df.columns):
        raise ValueError(
            "CSV harus memiliki kolom actual_label dan predicted_label."
        )

    probability_values = df[PROBABILITY_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    if not np.all(np.isfinite(probability_values)):
        raise ValueError("Ada nilai probabilitas kosong atau bukan angka.")

    actual = pd.to_numeric(df["actual_label"], errors="coerce").to_numpy()
    predicted = pd.to_numeric(df["predicted_label"], errors="coerce").to_numpy()
    if np.isnan(actual).any() or np.isnan(predicted).any():
        raise ValueError("Label aktual/prediksi mengandung nilai tidak valid.")
    actual = actual.astype(int)
    predicted = predicted.astype(int)
    if (
        np.any(actual < 0) or np.any(actual > 5)
        or np.any(predicted < 0) or np.any(predicted > 5)
    ):
        raise ValueError("Label harus berupa indeks kelas 0 sampai 5.")

    records = []
    for row in probability_values:
        records.append(evaluate_fis(row, fis))

    evaluated = pd.DataFrame(records)
    result = pd.concat([df.reset_index(drop=True), evaluated], axis=1)
    result["prediction_correct"] = actual == predicted
    result["actual_activity"] = [ACTIVITY_NAMES[i] for i in actual]
    result["predicted_activity_from_label"] = [
        ACTIVITY_NAMES[i] for i in predicted
    ]
    result["prediction_status"] = np.where(
        result["prediction_correct"], "Benar", "Salah"
    )

    y_true = result["prediction_correct"].astype(int).to_numpy()
    y_score = result["confidence_score"].to_numpy()
    auc = (
        float(roc_auc_score(y_true, y_score))
        if len(np.unique(y_true)) == 2 else float("nan")
    )
    return result, auc


def main():
    st.set_page_config(
        page_title="Fuzzy Inference System — Balin",
        page_icon="📊",
        layout="wide",
    )
    st.title("Fuzzy Inference System — Activity Confidence")
    st.caption("Kontribusi FIS Mamdani | UCI HAR | Kelompok A6")

    st.info(
        "Activity Confidence adalah skor keluaran fuzzy berdasarkan "
        "Maximum Probability dan Probability Margin. Skor ini bukan "
        "probabilitas bahwa prediksi pasti benar dan bukan akurasi model."
    )

    fis = build_fis()

    st.subheader("Ringkasan evaluasi W15")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah sampel", f'{W15_METRICS["samples"]:,}')
    c2.metric("Akurasi CNN-LSTM (CSV)", f'{W15_METRICS["accuracy"] * 100:.2f}%')
    c3.metric("ROC-AUC FIS", f'{W15_METRICS["roc_auc"]:.4f}')
    c4.metric("Fuzzy rules", "8")
    st.write(
        f"Mean confidence prediksi benar: **{W15_METRICS['mean_confidence_correct']:.4f}** "
        f"· Mean confidence prediksi salah: **{W15_METRICS['mean_confidence_incorrect']:.4f}**"
    )
    st.dataframe(CATEGORY_COUNTS, use_container_width=True, hide_index=True)

    with st.expander("Membership function dan fuzzy rules"):
        st.pyplot(membership_figure(fis), use_container_width=True)
        st.markdown("""
        | Rule | Kondisi input | Output |
        |---:|---|---|
        | 1 | Pmax Low AND Margin Low | Low |
        | 2 | Pmax Low AND Margin Medium | Low |
        | 3 | Pmax Low AND Margin High | Moderate |
        | 4 | Pmax Medium AND Margin Low | Low |
        | 5 | Pmax Medium AND Margin Medium | Moderate |
        | 6 | Pmax Medium AND Margin High | High |
        | 7 | Pmax High AND Margin Medium | High |
        | 8 | Pmax High AND Margin High | High |
        """)

    st.divider()
    st.subheader("Simulasi satu prediksi CNN-LSTM")
    st.caption("Masukkan enam probabilitas softmax. Jumlah seluruh nilai harus sama dengan 1.")
    with st.form("single_fis_form"):
        cols = st.columns(3)
        values = []
        for i, label in enumerate(ACTIVITY_NAMES):
            with cols[i % 3]:
                values.append(st.number_input(
                    label,
                    min_value=0.0,
                    max_value=1.0,
                    value=float(DEFAULT_PROBABILITIES[i]),
                    step=0.001,
                    format="%.6f",
                ))
        submitted = st.form_submit_button("Hitung Activity Confidence")
    if submitted:
        try:
            result = evaluate_fis(values, fis)
            st.success(f"Prediksi kelas: **{result['predicted_activity']}**")
            a, b, c, d = st.columns(4)
            a.metric("Maximum Probability", f"{result['maximum_probability']:.4f}")
            b.metric("Probability Margin", f"{result['probability_margin']:.4f}")
            c.metric("Activity Confidence", f"{result['confidence_score']:.4f}")
            d.metric("Kategori FIS", result["confidence_category"])
            st.dataframe(
                pd.DataFrame([result["membership_degrees"]]),
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Validasi batch CSV")
    uploaded = st.file_uploader(
        "Upload cnn_lstm_test_probabilities.csv",
        type=["csv"],
    )
    if uploaded is not None:
        try:
            with st.spinner("Menghitung FIS pada seluruh baris CSV..."):
                batch_result, auc = evaluate_csv(uploaded, fis)
            correct = batch_result["prediction_correct"]
            x1, x2, x3 = st.columns(3)
            x1.metric("Jumlah sampel", f"{len(batch_result):,}")
            x2.metric("Akurasi prediksi dari CSV", f"{correct.mean() * 100:.2f}%")
            x3.metric("ROC-AUC FIS", f"{auc:.4f}")
            st.dataframe(
                batch_result.groupby("prediction_status")["confidence_score"]
                .agg(["count", "mean", "median"])
                .round(4),
                use_container_width=True,
            )
            st.dataframe(
                pd.crosstab(
                    batch_result["prediction_status"],
                    batch_result["confidence_category"],
                ).reindex(
                    index=["Benar", "Salah"],
                    columns=["Low", "Moderate", "High"],
                    fill_value=0,
                ),
                use_container_width=True,
            )
            st.download_button(
                "Unduh hasil evaluasi CSV",
                batch_result.to_csv(index=False).encode("utf-8"),
                file_name="fis_test_evaluation_results.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Validasi gagal: {exc}")


if __name__ == "__main__":
    main()
