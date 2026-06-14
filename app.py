import json
import re

import pandas as pd
import requests
import streamlit as st


OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
MODEL_NAME = "llama3.2:1b"
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
st.set_page_config(page_title="Data Quality Monitor", layout="wide")


def load_csv(uploaded_file):
    try:
        return pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Could not read CSV file: {error}")
        return None


def check_outliers(df):
    outliers = {}
    for column in df.select_dtypes(include="number").columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        count = int(((df[column] < lower_bound) | (df[column] > upper_bound)).sum())
        if count:
            outliers[column] = {
                "count": count,
                "lower_bound": round(float(lower_bound), 2),
                "upper_bound": round(float(upper_bound), 2),
            }
    return outliers


def check_invalid_age(df):
    age_columns = [column for column in df.columns if column.strip().lower() == "age"]
    if not age_columns:
        return None, 0, pd.DataFrame()
    age_column = age_columns[0]
    numeric_age = pd.to_numeric(df[age_column], errors="coerce")
    invalid_rows = df[numeric_age.notna() & ((numeric_age < 0) | (numeric_age > 120))]
    return age_column, len(invalid_rows), invalid_rows


def check_invalid_emails(df):
    results = {}
    for column in df.columns:
        if "email" not in column.strip().lower():
            continue
        values = df[column].dropna().astype(str).str.strip()
        invalid_values = values[~values.apply(lambda value: bool(EMAIL_PATTERN.match(value)))]
        if len(invalid_values):
            results[column] = {
                "count": int(len(invalid_values)),
                "examples": invalid_values.head(5).tolist(),
            }
    return results


def run_quality_checks(df):
    missing_counts = df.isna().sum()
    duplicate_rows = df[df.duplicated()]
    age_column, invalid_age_count, invalid_age_rows = check_invalid_age(df)
    return {
        "total_missing": int(missing_counts.sum()),
        "missing_by_column": missing_counts[missing_counts > 0].to_dict(),
        "duplicate_count": int(len(duplicate_rows)),
        "duplicate_rows": duplicate_rows,
        "outliers": check_outliers(df),
        "age_column": age_column,
        "invalid_age_count": invalid_age_count,
        "invalid_age_rows": invalid_age_rows,
        "invalid_emails": check_invalid_emails(df),
    }


def calculate_quality_score(df, checks):
    rows = max(len(df), 1)
    cells = max(df.shape[0] * df.shape[1], 1)
    outlier_count = sum(item["count"] for item in checks["outliers"].values())
    invalid_email_count = sum(item["count"] for item in checks["invalid_emails"].values())
    penalties = [
        min(35, (checks["total_missing"] / cells) * 100),
        min(20, (checks["duplicate_count"] / rows) * 100),
        min(20, (outlier_count / rows) * 50),
        min(15, (checks["invalid_age_count"] / rows) * 100),
        min(15, (invalid_email_count / rows) * 100),
    ]
    return max(0, round(100 - sum(penalties), 1))


def get_ollama_models():
    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=5)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        return [], f"Ollama is not running at `{OLLAMA_BASE_URL}`. Start it with `ollama serve`."
    except Exception as error:
        return [], f"Could not load local Ollama models from `{OLLAMA_TAGS_URL}`: {error}"
    models = response.json().get("models", [])
    names = [model.get("name") or model.get("model") for model in models]
    return sorted(name for name in names if name), None


def display_ollama_status():
    models, error = get_ollama_models()
    st.caption(f"Active AI Model: {MODEL_NAME}")
    with st.expander("Ollama configuration", expanded=False):
        st.write(f"Base URL: `{OLLAMA_BASE_URL}`")
        st.write("Generate endpoint: `POST /api/generate`")
        st.write("Tags endpoint: `GET /api/tags`")
        st.write("Generate payload: `{'model': model, 'prompt': prompt, 'stream': False}`")

        if models:
            st.write("Available local models:")
            st.write(", ".join(f"`{model}`" for model in models))
    if error:
        st.error(error)
    elif MODEL_NAME not in models:
        st.error(f"Model {MODEL_NAME} is not installed.\nRun: ollama pull {MODEL_NAME}")

    return models, error


def get_quality_verdict(score):
    if score >= 90:
        return "Excellent data quality."
    if score >= 70:
        return "Good data quality with some issues to review."
    if score >= 50:
        return "Moderate data quality. Cleaning is recommended."
    return "Low data quality. This dataset needs attention before analysis."


def ask_ollama(df, checks, score, models, model_error):
    if model_error:
        st.error(model_error)
        return None
    if MODEL_NAME not in models:
        st.error(f"Model {MODEL_NAME} is not installed.\nRun: ollama pull {MODEL_NAME}")
        return None

    outlier_count = sum(item["count"] for item in checks["outliers"].values())
    invalid_email_count = sum(item["count"] for item in checks["invalid_emails"].values())
    summary_report = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "missing_values_count": checks["total_missing"],
        "duplicate_count": checks["duplicate_count"],
        "outlier_count": outlier_count,
        "invalid_value_count": checks["invalid_age_count"] + invalid_email_count,
        "quality_score": score,
        "quality_verdict": get_quality_verdict(score),
    }
    prompt = f"""
You are a helpful data quality analyst.

Review this CSV data quality summary report in beginner-friendly language.
Include main findings, possible causes, and recommended fixes.

Summary report:
{json.dumps(summary_report, indent=2)}
"""
    payload = {"model": MODEL_NAME, "prompt": prompt, "stream": False}
    try:
        response = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=60)
        response.raise_for_status()
        return response.json().get("response", "Ollama returned an empty response.")
    except requests.exceptions.ConnectionError:
        st.error(f"Ollama is not running at `{OLLAMA_BASE_URL}`. Start it with `ollama serve`.")
    except requests.exceptions.Timeout:
        st.error("Ollama took too long to respond. Try again later.")
    except Exception as error:
        st.error(f"Ollama request failed: {error}")
    return None


def display_dataset_summary(df):
    st.subheader("Dataset Summary")
    left, right = st.columns(2)
    left.metric("Rows", f"{df.shape[0]:,}")
    right.metric("Columns", f"{df.shape[1]:,}")
    summary = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Missing Values": df.isna().sum().values,
        }
    )
    st.dataframe(summary, use_container_width=True)


def display_missing_values(checks):
    st.write("**Missing values**")
    if not checks["missing_by_column"]:
        st.success("No missing values found.")
        return
    st.dataframe(
        pd.DataFrame(checks["missing_by_column"].items(), columns=["Column", "Missing Count"]),
        use_container_width=True,
    )


def display_duplicate_rows(checks):
    st.write("**Duplicate rows**")
    if checks["duplicate_count"] == 0:
        st.success("No duplicate rows found.")
        return
    st.warning(f"Found {checks['duplicate_count']} duplicate row(s).")
    st.dataframe(checks["duplicate_rows"].head(20), use_container_width=True)


def display_outliers(checks):
    st.write("**Outliers using IQR**")
    if not checks["outliers"]:
        st.success("No IQR outliers found in numeric columns.")
        return
    st.dataframe(pd.DataFrame.from_dict(checks["outliers"], orient="index"), use_container_width=True)


def display_invalid_values(checks):
    st.write("**Invalid age values**")
    if checks["age_column"] is None:
        st.info("No age column found.")
    elif checks["invalid_age_count"]:
        st.warning(
            f"Found {checks['invalid_age_count']} invalid age value(s) "
            f"in `{checks['age_column']}`."
        )
        st.dataframe(checks["invalid_age_rows"].head(20), use_container_width=True)
    else:
        st.success("No invalid age values found.")
    st.write("**Invalid email values**")
    if not checks["invalid_emails"]:
        st.success("No invalid email values found.")
        return
    for column, result in checks["invalid_emails"].items():
        st.warning(f"Found {result['count']} invalid email(s) in `{column}`.")
        st.write("Examples:", ", ".join(result["examples"]))


def display_quality_score(score):
    st.subheader("Quality Score")
    st.metric("Score", f"{score}/100")
    st.progress(int(score) / 100)
    if score >= 90:
        st.success("Excellent data quality.")
    elif score >= 70:
        st.info("Good data quality with some issues to review.")
    elif score >= 50:
        st.warning("Moderate data quality. Cleaning is recommended.")
    else:
        st.error("Low data quality. This dataset needs attention before analysis.")


def main():
    st.title("Data Quality Monitor")
    st.write("Upload a CSV file to check common data quality issues.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV file to begin. You can try `sample_dataset.csv`.")
        return

    df = load_csv(uploaded_file)
    if df is None:
        return
    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)
    display_dataset_summary(df)

    checks = run_quality_checks(df)
    score = calculate_quality_score(df, checks)
    st.subheader("Quality Checks")
    display_missing_values(checks)
    display_duplicate_rows(checks)
    display_outliers(checks)
    display_invalid_values(checks)
    display_quality_score(score)
    st.subheader("AI Explanation")
    ollama_models, ollama_error = display_ollama_status()
    if st.button("Explain Findings with Ollama"):
        with st.spinner("Asking Ollama to explain the findings..."):
            explanation = ask_ollama(df, checks, score, ollama_models, ollama_error)
            if explanation:
                st.write(explanation)


if __name__ == "__main__":
    main()
