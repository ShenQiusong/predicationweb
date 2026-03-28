from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "imputed_data.csv"
FEATURE_PATH = BASE_DIR / "boruta_selected_not_rejected.csv"
TEST_METRICS_PATH = BASE_DIR / "ml_outputs" / "Performance_metrics_9_models_TEST.csv"
SEED = 20260128

FEATURE_SPECS = {
    "age": {"label": "Age", "unit": "years", "format": "%.0f"},
    "pulse": {"label": "Pulse", "unit": "bpm", "format": "%.0f"},
    "glucose": {"label": "Glucose", "unit": "mmol/L", "format": "%.2f"},
    "bmi": {"label": "BMI", "unit": "kg/m2", "format": "%.2f"},
    "weight_kg": {"label": "Weight", "unit": "kg", "format": "%.2f"},
    "cci": {"label": "CCI", "unit": "score", "format": "%.0f"},
    "albumin": {"label": "Albumin", "unit": "g/L", "format": "%.2f"},
    "egfr": {"label": "eGFR", "unit": "mL/min/1.73m2", "format": "%.2f"},
    "hemoglobin": {"label": "Hemoglobin", "unit": "g/L", "format": "%.2f"},
    "wbc": {"label": "WBC", "unit": "10^9/L", "format": "%.2f"},
    "pni": {"label": "PNI", "unit": "index", "format": "%.2f"},
    "creatinine": {"label": "Creatinine", "unit": "umol/L", "format": "%.2f"},
}

MODEL_LABELS = {
    "RF": "Random Forest",
    "LightGBM": "LightGBM",
    "LR": "Logistic Regression",
}
PRIMARY_MODEL_NAME = "LightGBM"
FALLBACK_MODEL_NAMES = ("RF", "LR")


st.set_page_config(
    page_title="ICU Mortality Predictor",
    page_icon=":material/monitoring:",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
          --bg: #ecfeff;
          --panel: rgba(255, 255, 255, 0.92);
          --panel-strong: #ffffff;
          --line: rgba(8, 145, 178, 0.16);
          --text: #164e63;
          --muted: #4b7b8a;
          --primary: #0891b2;
          --secondary: #22d3ee;
          --cta: #059669;
          --high: #dc2626;
          --mid: #d97706;
          --low: #0f766e;
          --shadow: 0 22px 60px rgba(8, 145, 178, 0.14);
          --radius: 26px;
        }

        html, body, [class*="css"] {
          font-family: 'Public Sans', sans-serif;
        }

        .stApp {
          color: var(--text);
          background:
            radial-gradient(circle at top left, rgba(34, 211, 238, 0.22), transparent 28%),
            radial-gradient(circle at top right, rgba(5, 150, 105, 0.14), transparent 24%),
            linear-gradient(180deg, #f7feff 0%, var(--bg) 100%);
        }

        [data-testid="stHeader"] {
          background: rgba(247, 254, 255, 0.72);
        }

        [data-testid="stSidebar"] {
          display: none;
        }

        .block-container {
          max-width: 880px;
          padding-top: 2.2rem;
          padding-bottom: 2.4rem;
        }

        .hero-card,
        .surface-card,
        .result-card {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: var(--radius);
          box-shadow: var(--shadow);
        }

        .hero-card {
          padding: 28px 30px;
          margin-bottom: 18px;
          background:
            linear-gradient(145deg, rgba(8, 145, 178, 0.96), rgba(15, 118, 110, 0.92)),
            var(--panel);
          color: #f0fdff;
          position: relative;
          overflow: hidden;
        }

        .hero-card::after {
          content: "";
          position: absolute;
          right: -46px;
          top: -46px;
          width: 190px;
          height: 190px;
          border-radius: 999px;
          background: radial-gradient(circle, rgba(255,255,255,0.22), transparent 70%);
        }

        .eyebrow,
        .mini-label {
          font-family: 'IBM Plex Mono', monospace;
          letter-spacing: 0.08em;
          text-transform: uppercase;
        }

        .eyebrow {
          font-size: 0.78rem;
          color: rgba(240, 253, 255, 0.78);
          margin-bottom: 12px;
        }

        .hero-title {
          font-size: clamp(2rem, 5vw, 3rem);
          line-height: 1.04;
          font-weight: 700;
          letter-spacing: -0.04em;
          margin: 0 0 12px 0;
          max-width: 13ch;
        }

        .hero-copy {
          max-width: 56ch;
          font-size: 1rem;
          line-height: 1.7;
          color: rgba(240, 253, 255, 0.92);
          margin: 0;
        }

        .surface-card {
          padding: 22px 22px 16px 22px;
          margin-bottom: 18px;
        }

        .section-title {
          font-size: 1.08rem;
          font-weight: 700;
          letter-spacing: -0.02em;
          margin: 0 0 0.35rem 0;
        }

        .section-copy {
          color: var(--muted);
          font-size: 0.95rem;
          line-height: 1.6;
          margin-bottom: 0.9rem;
        }

        .mini-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
          gap: 12px;
          margin-top: 12px;
        }

        .mini-stat {
          background: rgba(255, 255, 255, 0.74);
          border: 1px solid rgba(8, 145, 178, 0.12);
          border-radius: 18px;
          padding: 14px 15px;
        }

        .mini-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 10px;
        }

        .mini-value {
          font-size: 1.25rem;
          line-height: 1.05;
          font-weight: 700;
          letter-spacing: -0.03em;
        }

        .result-card {
          padding: 22px 22px 20px 22px;
          margin-top: 10px;
        }

        .risk-pill {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          border-radius: 999px;
          padding: 8px 12px;
          font-family: 'IBM Plex Mono', monospace;
          font-size: 0.8rem;
          letter-spacing: 0.05em;
          text-transform: uppercase;
        }

        .risk-high {
          color: var(--high);
          background: rgba(220, 38, 38, 0.08);
          border: 1px solid rgba(220, 38, 38, 0.18);
        }

        .risk-mid {
          color: var(--mid);
          background: rgba(217, 119, 6, 0.08);
          border: 1px solid rgba(217, 119, 6, 0.18);
        }

        .risk-low {
          color: var(--low);
          background: rgba(15, 118, 110, 0.08);
          border: 1px solid rgba(15, 118, 110, 0.18);
        }

        .risk-score {
          font-size: clamp(2.6rem, 9vw, 4.4rem);
          line-height: 0.95;
          letter-spacing: -0.06em;
          font-weight: 700;
          margin: 14px 0 10px 0;
        }

        .risk-note {
          color: var(--muted);
          font-size: 0.95rem;
          line-height: 1.65;
        }

        .footer-note {
          color: var(--muted);
          font-size: 0.88rem;
          line-height: 1.6;
          margin-top: 0.5rem;
        }

        div[data-testid="stForm"] {
          border: none;
          padding: 0;
        }

        div[data-testid="stNumberInput"] input {
          min-height: 44px;
        }

        div[data-testid="stFormSubmitButton"] button {
          min-height: 48px;
          border-radius: 14px;
          border: 1px solid rgba(5, 150, 105, 0.18);
          background: linear-gradient(135deg, #059669, #0f766e);
          color: #ffffff;
          font-weight: 600;
          transition: transform 180ms ease, box-shadow 180ms ease;
          box-shadow: 0 14px 30px rgba(5, 150, 105, 0.18);
        }

        div[data-testid="stFormSubmitButton"] button:hover {
          transform: translateY(-1px);
          box-shadow: 0 18px 34px rgba(5, 150, 105, 0.22);
        }

        div[data-testid="stFormSubmitButton"] button:focus-visible,
        div[data-testid="stNumberInput"] input:focus-visible {
          outline: none;
          box-shadow: 0 0 0 4px rgba(34, 211, 238, 0.24);
        }

        @media (prefers-reduced-motion: reduce) {
          div[data-testid="stFormSubmitButton"] button {
            transition: none;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        st.error(f"Missing {label}: `{path.name}`")
        st.stop()


@st.cache_data(show_spinner=False)
def load_selected_features() -> list[str]:
    require_file(FEATURE_PATH, "feature list")
    df = pd.read_csv(FEATURE_PATH)
    if "feature" not in df.columns:
        st.error("Feature list must contain a `feature` column.")
        st.stop()
    return [str(value) for value in df["feature"].dropna().tolist()]


def parse_auc_value(raw_value: object) -> float:
    match = re.search(r"([0-9]*\.?[0-9]+)", str(raw_value))
    return float(match.group(1)) if match else 0.0


@st.cache_data(show_spinner=False)
def load_deployment_target() -> dict[str, object]:
    if not TEST_METRICS_PATH.exists():
        return {"model_name": PRIMARY_MODEL_NAME, "auc": None}

    metrics = pd.read_csv(TEST_METRICS_PATH)
    return select_deployment_target(metrics)


def select_deployment_target(metrics: pd.DataFrame | None) -> dict[str, object]:
    if metrics is None or metrics.empty or "Model" not in metrics.columns:
        return {"model_name": PRIMARY_MODEL_NAME, "auc": None}

    auc_col = next((col for col in metrics.columns if "AUC" in col.upper()), None)
    if auc_col is None:
        return {"model_name": PRIMARY_MODEL_NAME, "auc": None}

    metrics = metrics.copy()
    metrics["Model"] = metrics["Model"].astype(str)
    metrics["auc_numeric"] = metrics[auc_col].map(parse_auc_value)

    preferred_model_names = (PRIMARY_MODEL_NAME, *FALLBACK_MODEL_NAMES)
    for preferred_model_name in preferred_model_names:
        selected_rows = metrics.loc[
            metrics["Model"] == preferred_model_name, "auc_numeric"
        ]
        if not selected_rows.empty:
            return {
                "model_name": preferred_model_name,
                "auc": float(selected_rows.iloc[0]),
            }

    for _, row in metrics.sort_values("auc_numeric", ascending=False).iterrows():
        model_name = str(row["Model"])
        if model_name in MODEL_LABELS:
            return {"model_name": model_name, "auc": float(row["auc_numeric"])}

    return {"model_name": PRIMARY_MODEL_NAME, "auc": None}


def get_lightgbm_classifier():
    try:
        from lightgbm import LGBMClassifier
    except ModuleNotFoundError:
        return None
    return LGBMClassifier


def build_model(model_name: str):
    if model_name == PRIMARY_MODEL_NAME:
        classifier = get_lightgbm_classifier()
        if classifier is not None:
            return (
                PRIMARY_MODEL_NAME,
                classifier(
                    objective="binary",
                    learning_rate=0.05,
                    num_leaves=31,
                    colsample_bytree=0.9,
                    subsample=0.9,
                    subsample_freq=1,
                    min_child_samples=20,
                    n_estimators=500,
                    random_state=SEED,
                    verbose=-1,
                ),
            )
        model_name = FALLBACK_MODEL_NAMES[0]

    if model_name == "LR":
        return ("LR", LogisticRegression(max_iter=4000, random_state=SEED))

    return (
        "RF",
        RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
        ),
    )


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> dict[str, object]:
    require_file(DATA_PATH, "dataset")
    features = load_selected_features()
    deployment_target = load_deployment_target()

    df = pd.read_csv(DATA_PATH)
    missing_features = [feature for feature in features if feature not in df.columns]
    if missing_features:
        st.error(
            "Selected features are missing in imputed_data.csv: "
            + ", ".join(missing_features)
        )
        st.stop()

    modeling_df = df.loc[:, ["dataset", "LOS", *features]].copy()
    for feature in features:
        modeling_df[feature] = pd.to_numeric(modeling_df[feature], errors="coerce")

    train_df = modeling_df.loc[modeling_df["dataset"] == "train", ["LOS", *features]].copy()
    if train_df.empty:
        st.error("No training rows with dataset == `train` were found.")
        st.stop()

    defaults = train_df[features].median(numeric_only=True).to_dict()
    filled_train = train_df.fillna(defaults)
    X_train = filled_train[features]
    y_train = filled_train["LOS"].astype(int)

    stats = {}
    for feature in features:
        series = train_df[feature].dropna()
        if series.empty:
            stats[feature] = {"median": 0.0, "min": 0.0, "max": 0.0, "step": 1.0}
            continue
        min_value = float(series.min())
        max_value = float(series.max())
        span = max_value - min_value
        stats[feature] = {
            "median": float(defaults.get(feature, 0.0)),
            "min": min_value,
            "max": max_value,
            "step": infer_step(feature, span),
        }

    requested_model_name = str(deployment_target["model_name"])
    model_name, model = build_model(requested_model_name)
    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": model_name,
        "test_auc": deployment_target["auc"],
        "features": features,
        "stats": stats,
        "training_rows": int(len(train_df)),
    }


def infer_step(feature_name: str, span: float) -> float:
    format_string = FEATURE_SPECS.get(feature_name, {}).get("format", "%.2f")
    if format_string == "%.0f":
        return 1.0
    if span <= 10:
        return 0.1
    if span <= 100:
        return 0.5
    return 1.0


def format_feature_name(feature_name: str) -> str:
    spec = FEATURE_SPECS.get(feature_name)
    if spec:
        return f"{spec['label']} ({spec['unit']})"
    return feature_name.replace("_", " ").title()


def risk_bucket(probability: float) -> tuple[str, str, str]:
    if probability >= 0.70:
        return ("High risk", "risk-high", "Estimated risk is materially elevated.")
    if probability >= 0.35:
        return ("Medium risk", "risk-mid", "Estimated risk is above baseline.")
    return ("Low risk", "risk-low", "Estimated risk is comparatively low.")


def render_header(bundle: dict[str, object]) -> None:
    deployed_model = MODEL_LABELS.get(str(bundle["model_name"]), str(bundle["model_name"]))
    auc_value = bundle["test_auc"]
    auc_text = f"{auc_value:.3f}" if isinstance(auc_value, float) else "N/A"

    st.markdown(
        f"""
        <section class="hero-card">
          <div class="eyebrow">Prediction Only</div>
          <h1 class="hero-title">ICU Mortality Risk Predictor</h1>
          <p class="hero-copy">
            The page now keeps only the prediction workflow. Enter the 12 selected
            clinical variables for one patient and return an estimated in-hospital
            mortality probability.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <section class="surface-card">
          <div class="section-title">Deployment Summary</div>
          <div class="section-copy">
            The predictor is rebuilt from the existing training split at app startup and
            is configured to deploy the LightGBM classifier for inference. If LightGBM
            is unavailable at runtime, the app falls back to a supported backup model.
          </div>
          <div class="mini-grid">
            <div class="mini-stat">
              <div class="mini-label">Deployed model</div>
              <div class="mini-value">{deployed_model}</div>
            </div>
            <div class="mini-stat">
              <div class="mini-label">Selected variables</div>
              <div class="mini-value">{len(bundle["features"])}</div>
            </div>
            <div class="mini-stat">
              <div class="mini-label">Reference test AUC</div>
              <div class="mini-value">{auc_text}</div>
            </div>
            <div class="mini-stat">
              <div class="mini-label">Training rows</div>
              <div class="mini-value">{bundle["training_rows"]}</div>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_form(bundle: dict[str, object]) -> pd.DataFrame | None:
    features = list(bundle["features"])
    stats = dict(bundle["stats"])

    st.markdown(
        """
        <section class="surface-card">
          <div class="section-title">Patient Inputs</div>
          <div class="section-copy">
            Fields are prefilled with training-set medians. Replace them with the
            patient's current values, then submit for prediction.
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.form("predict_form", border=False):
        left_col, right_col = st.columns(2, gap="large")
        values: dict[str, float] = {}

        for index, feature in enumerate(features):
            column = left_col if index % 2 == 0 else right_col
            feature_stats = stats[feature]
            spec = FEATURE_SPECS.get(feature, {})
            with column:
                values[feature] = st.number_input(
                    format_feature_name(feature),
                    value=float(feature_stats["median"]),
                    step=float(feature_stats["step"]),
                    format=spec.get("format", "%.2f"),
                    help=(
                        f"Training range: {feature_stats['min']:.2f} to "
                        f"{feature_stats['max']:.2f}"
                    ),
                )

        submitted = st.form_submit_button(
            "Predict in-hospital mortality risk",
            use_container_width=True,
        )

    if not submitted:
        return None

    return pd.DataFrame([{feature: values[feature] for feature in features}])


def render_prediction(bundle: dict[str, object], input_df: pd.DataFrame) -> None:
    model = bundle["model"]
    probability = float(model.predict_proba(input_df)[0][1])
    label, css_class, note = risk_bucket(probability)
    predicted_class = "Positive" if probability >= 0.5 else "Negative"

    st.markdown(
        f"""
        <section class="result-card">
          <span class="risk-pill {css_class}">{label}</span>
          <div class="risk-score">{probability:.1%}</div>
          <div class="risk-note">
            Predicted class at the 0.50 threshold: <strong>{predicted_class}</strong>.<br/>
            {note}
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="footer-note">
          Research-use output only. This page should not be used as a standalone
          clinical decision tool.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_css()
    bundle = load_model_bundle()
    render_header(bundle)
    input_df = render_form(bundle)
    if input_df is not None:
        render_prediction(bundle, input_df)
    else:
        st.caption("Submit the form to generate a prediction.")


if __name__ == "__main__":
    main()
