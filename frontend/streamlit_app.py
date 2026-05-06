"""Streamlit frontend for XAI cardiovascular risk prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="XAI Heart Disease", page_icon="❤️", layout="wide")

API_DEFAULT_URL = "http://127.0.0.1:8000"


@st.cache_data(show_spinner=False)
def _health(api_base_url: str) -> Dict[str, Any]:
    response = requests.get(f"{api_base_url}/health", timeout=10)
    response.raise_for_status()
    return response.json()


def _post(api_base_url: str, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    response = requests.post(f"{api_base_url}{endpoint}", json=payload, timeout=240)
    response.raise_for_status()
    return response.json()


def _read_html(path_str: str) -> str:
    path = Path(path_str)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _risk_color(probability: float) -> str:
    if probability < 0.30:
        return "#2E7D32"
    if probability < 0.70:
        return "#ED6C02"
    return "#D32F2F"


def _default_user_input() -> Dict[str, Any]:
    return {
        "age": 48,
        "gender": "female",
        "height": 158,
        "weight": 71,
        "systolic": 110,
        "diastolic": 70,
        "cholesterol": 1,
        "glucose": 1,
        "smoke": 0,
        "alcohol": 0,
        "physical_activity": 1,
    }


def _collect_user_input(defaults: Dict[str, Any]) -> Dict[str, Any]:
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=int(defaults["age"]))
        gender = st.selectbox("Gender", options=["female", "male"], index=0 if str(defaults["gender"]).lower() in {"female", "f", "0", "1"} else 1)
        height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=float(defaults["height"]), step=0.1)
        weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=float(defaults["weight"]), step=0.1)

    with col2:
        systolic = st.number_input("Systolic BP (mmHg)", min_value=50.0, max_value=300.0, value=float(defaults["systolic"]), step=1.0)
        diastolic = st.number_input("Diastolic BP (mmHg)", min_value=30.0, max_value=200.0, value=float(defaults["diastolic"]), step=1.0)
        cholesterol = st.selectbox("Cholesterol", options=[1, 2, 3], index=int(defaults["cholesterol"]) - 1, format_func=lambda x: {1: "1 - Normal", 2: "2 - Above normal", 3: "3 - Well above"}[x])
        glucose = st.selectbox("Glucose", options=[1, 2, 3], index=int(defaults["glucose"]) - 1, format_func=lambda x: {1: "1 - Normal", 2: "2 - Above normal", 3: "3 - Well above"}[x])

    with col3:
        smoke = st.selectbox("Smoking", options=[0, 1], index=int(defaults["smoke"]), format_func=lambda x: "No" if x == 0 else "Yes")
        alcohol = st.selectbox("Alcohol", options=[0, 1], index=int(defaults["alcohol"]), format_func=lambda x: "No" if x == 0 else "Yes")
        physical_activity = st.selectbox("Physical Activity", options=[0, 1], index=int(defaults["physical_activity"]), format_func=lambda x: "No" if x == 0 else "Yes")

    if systolic <= diastolic:
        st.error("Systolic must be greater than diastolic.")

    bmi = weight / ((height / 100.0) ** 2)
    st.caption(f"Calculated BMI: {bmi:.2f}")

    return {
        "age": age,
        "gender": gender,
        "height": height,
        "weight": weight,
        "systolic": systolic,
        "diastolic": diastolic,
        "cholesterol": cholesterol,
        "glucose": glucose,
        "smoke": smoke,
        "alcohol": alcohol,
        "physical_activity": physical_activity,
    }


def _render_prediction_card(result: Dict[str, Any]) -> None:
    prediction = result["prediction"]
    prob = float(prediction["probability"])
    prob_pct = float(prediction["probability_percent"])
    color = _risk_color(prob)

    st.markdown(
        f"""
        <div style="padding:16px;border-radius:12px;border:1px solid #e8e8e8;background:#fafafa;">
            <h3 style="margin:0;">Prediction Result</h3>
            <p style="font-size:24px;font-weight:700;color:{color};margin:8px 0;">
                {prediction['predicted_label']} ({prob_pct:.2f}%)
            </p>
            <p style="margin:0;color:#666;">Predicted class: {prediction['predicted_class']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_local_explanations(local_result: Dict[str, Any]) -> None:
    st.subheader("Local Explainability")
    col_lime, col_shap = st.columns(2)

    with col_lime:
        st.markdown("### LIME")
        lime = local_result["lime"]
        lime_df = pd.DataFrame(lime["explanation_list"])
        if not lime_df.empty:
            st.dataframe(lime_df, use_container_width=True)
        lime_html = _read_html(lime["html_path"])
        if lime_html:
            components.html(lime_html, height=600, scrolling=True)

    with col_shap:
        st.markdown("### SHAP")
        shap_data = local_result["shap"]
        shap_df = pd.DataFrame(shap_data["contributions_sorted"])
        if not shap_df.empty:
            st.dataframe(shap_df, use_container_width=True)

        waterfall_path = Path(shap_data["waterfall_plot_path"])
        if waterfall_path.exists():
            st.image(str(waterfall_path), caption="SHAP Waterfall")

        force_html = _read_html(shap_data["force_plot_path"])
        if force_html:
            components.html(force_html, height=280, scrolling=True)

    st.markdown("### ICE Feature Effect")
    ice_plot_paths = local_result["ice"]["plot_paths"]
    ice_cols = st.columns(2)
    for index, (feature_name, plot_path) in enumerate(ice_plot_paths.items()):
        col = ice_cols[index % 2]
        with col:
            plot_file = Path(plot_path)
            if plot_file.exists():
                st.image(str(plot_file), caption=f"ICE - {feature_name}")


def main() -> None:
    st.title("Explainable AI for Cardiovascular Risk Prediction")
    st.write("Single-use local app (FastAPI + Streamlit).")

    with st.sidebar:
        st.header("Settings")
        api_base_url = st.text_input("FastAPI URL", value=API_DEFAULT_URL).rstrip("/")
        model_name = st.selectbox("Model", options=["xgboost", "logistic_regression", "decision_tree"], index=0)
        audience = st.radio("Narrative audience", options=["patient", "doctor"], index=0)

        if st.button("Start over", use_container_width=True):
            keys_to_clear = [
                "predict_result",
                "local_result",
                "llm_result",
                "last_user_input",
                "last_model",
            ]
            for key in keys_to_clear:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

    try:
        health = _health(api_base_url)
        st.sidebar.success(f"API ready | models: {', '.join(health.get('available_models', []))}")
    except Exception as exc:
        st.sidebar.error(f"API unavailable: {exc}")
        st.stop()

    st.subheader("1) Input")
    defaults = _default_user_input()
    user_input = _collect_user_input(defaults)

    if st.button("Predict", type="primary", use_container_width=True):
        with st.spinner("Running prediction..."):
            try:
                predict_payload = {"model": model_name, "user_input": user_input}
                predict_result = _post(api_base_url, "/predict", predict_payload)
                st.session_state["predict_result"] = predict_result
                st.session_state["last_user_input"] = user_input
                st.session_state["last_model"] = model_name
                st.session_state.pop("local_result", None)
                st.session_state.pop("llm_result", None)
            except requests.HTTPError as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"Prediction failed: {detail}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    predict_result = st.session_state.get("predict_result")
    if predict_result:
        st.subheader("2) Prediction")
        _render_prediction_card(predict_result)

        if st.button("Generate explanations (SHAP/LIME/ICE)", use_container_width=True):
            with st.spinner("Generating local explanations..."):
                try:
                    explain_payload = {
                        "model": st.session_state.get("last_model", model_name),
                        "user_input": st.session_state.get("last_user_input", user_input),
                        "num_points": 5,
                    }
                    local_result = _post(api_base_url, "/explain/local", explain_payload)
                    st.session_state["local_result"] = local_result
                    st.session_state.pop("llm_result", None)
                except requests.HTTPError as exc:
                    detail = exc.response.text if exc.response is not None else str(exc)
                    st.error(f"Local explanations failed: {detail}")
                except Exception as exc:
                    st.error(f"Local explanations failed: {exc}")

    local_result = st.session_state.get("local_result")
    if local_result:
        st.subheader("3) Explanations")
        _render_local_explanations(local_result)

        if st.button("Generate narrative (LLM)", use_container_width=True):
            with st.spinner("Generating LLM narrative..."):
                try:
                    llm_payload = {
                        "model": st.session_state.get("last_model", model_name),
                        "audience": audience,
                        "user_input": st.session_state.get("last_user_input", user_input),
                        "prediction_label": local_result["prediction"]["predicted_label"],
                        "prediction_prob": local_result["prediction"]["probability"],
                        "model_feature_values": local_result["model_input"],
                        "shap_contributions": local_result["shap"]["contributions_sorted"],
                        "lime_contributions": local_result["lime"]["explanation_list"],
                        "ice_payload": local_result["ice"]["payload_for_llm"],
                    }
                    llm_result = _post(api_base_url, "/explain/llm", llm_payload)
                    st.session_state["llm_result"] = llm_result
                except requests.HTTPError as exc:
                    detail = exc.response.text if exc.response is not None else str(exc)
                    st.error(f"LLM explanation failed: {detail}")
                except Exception as exc:
                    st.error(f"LLM explanation failed: {exc}")

    llm_result = st.session_state.get("llm_result")
    if llm_result:
        st.subheader("4) Narrative Explanation")
        if llm_result.get("status") == "fallback":
            st.warning(llm_result.get("message", "LLM unavailable"))
        st.write(llm_result.get("explanation", ""))


if __name__ == "__main__":
    main()
