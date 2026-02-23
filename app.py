"""
===============================================================================
Streamlit Front-End — Unemployment Risk Predictor
===============================================================================
Run: streamlit run app.py
===============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier

# ── Page Config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Unemployment Risk Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(120deg, #1a5276, #2e86c1, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #7f8c8d;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .prediction-card {
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .employed {
        background: linear-gradient(135deg, #d5f5e3, #a9dfbf);
        border: 2px solid #27ae60;
    }
    .unemployed {
        background: linear-gradient(135deg, #fadbd8, #f1948a);
        border: 2px solid #e74c3c;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #eee;
    }
    .stButton > button {
        background: linear-gradient(120deg, #2e86c1, #3498db);
        color: white;
        font-size: 1.1rem;
        padding: 0.5rem 2rem;
        border-radius: 10px;
        border: none;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ── Load Model ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = CatBoostClassifier()
    model.load_model("model/catboost_model.cbm")
    meta = joblib.load("model/model_meta.pkl")
    return model, meta


try:
    model, meta = load_model()
    FEATURE_COLS = meta["feature_cols"]
    CAT_FEATURES = meta["cat_features"]
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Model not found. Please run `unemployment_predictor.py` first.\n\nError: {e}")

if model_loaded:
    # ── Header ───────────────────────────────────────────────────────────
    st.markdown('<h1 class="main-header">📊 Unemployment Risk Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predict unemployment risk using socio-economic factors — Sri Lanka LFS 2023</p>', unsafe_allow_html=True)

    # ── Sidebar — Input Form ─────────────────────────────────────────────
    st.sidebar.markdown("## 🧑 Enter Person Details")
    st.sidebar.markdown("---")

    sector = st.sidebar.selectbox(
        "🏘️ Sector",
        options=[1, 2, 3],
        format_func=lambda x: {1: "Urban", 2: "Rural", 3: "Estate"}[x],
        index=1,
    )

    sex = st.sidebar.selectbox(
        "👤 Sex",
        options=[1, 2],
        format_func=lambda x: {1: "Male", 2: "Female"}[x],
    )

    age = st.sidebar.slider("🎂 Age", min_value=15, max_value=64, value=30)

    ethnicity = st.sidebar.selectbox(
        "🌍 Ethnicity",
        options=[1, 2, 3, 4, 5, 6, 9],
        format_func=lambda x: {
            1: "Sinhala", 2: "Sri Lankan Tamil", 3: "Indian Tamil",
            4: "Sri Lankan Moor", 5: "Malay", 6: "Burger", 9: "Other"
        }[x],
    )

    religion = st.sidebar.selectbox(
        "🛕 Religion",
        options=[1, 2, 3, 4, 9],
        format_func=lambda x: {
            1: "Buddhist", 2: "Hindu", 3: "Muslim",
            4: "Roman Catholic/Other Christians", 9: "Other"
        }[x],
    )

    marital = st.sidebar.selectbox(
        "💍 Marital Status",
        options=[1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "Never Married", 2: "Married", 3: "Widowed",
            4: "Divorced", 5: "Separated"
        }[x],
    )

    edu = st.sidebar.selectbox(
        "🎓 Education Level",
        options=[19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        format_func=lambda x: {
            0: "Studying/Studied Grade 1", 1: "Passed Grade 1", 2: "Passed Grade 2",
            3: "Passed Grade 3", 4: "Passed Grade 4", 5: "Passed Grade 5",
            6: "Passed Grade 6", 7: "Passed Grade 7", 8: "Passed Grade 8",
            9: "Passed Grade 9", 10: "Passed Grade 10",
            11: "Passed G.C.E.(O/L)/N.C.G.E.", 12: "Passed Grade 12",
            13: "Passed G.C.E.(A/L)/H.N.C.E.", 14: "Passed G.A.Q./G.S.Q.",
            15: "Degree", 16: "Post Graduate Degree/Diploma",
            17: "Special Educational Institutions", 19: "No Schooling"
        }.get(x, f"Code {x}"),
    )

    sinhala = st.sidebar.selectbox(
        "🇱🇰 Sinhala Literacy",
        options=[1, 2],
        format_func=lambda x: {1: "Able to read and write", 2: "Unable to read and write"}[x],
    )

    tamil = st.sidebar.selectbox(
        "🇱🇰 Tamil Literacy",
        options=[1, 2],
        format_func=lambda x: {1: "Able to read and write", 2: "Unable to read and write"}[x],
        index=1,
    )

    english = st.sidebar.selectbox(
        "🇬🇧 English Literacy",
        options=[1, 2],
        format_func=lambda x: {1: "Able to read and write", 2: "Unable to read and write"}[x],
        index=1,
    )

    rship = st.sidebar.selectbox(
        "👨‍👩‍👧 Relationship to Head",
        options=[1, 2, 3, 4, 5, 6, 7, 9],
        format_func=lambda x: {
            1: "Head of Household", 2: "Wife/Husband", 3: "Son/Daughter",
            4: "Parents", 5: "Other Relative", 6: "Domestic Servant",
            7: "Boarder", 9: "Other"
        }[x],
    )

    cuedu = st.sidebar.selectbox(
        "📖 Current Education Attendance",
        options=[5, 1, 2, 3, 4],
        format_func=lambda x: {
            1: "School", 2: "University", 3: "Other Educational Institution",
            4: "Vocational/Technical Institution", 5: "Does not attend"
        }[x],
    )

    # ── Compute age group ─────────────────────────────────────────────────
    if age <= 24:
        age_group = 1
    elif age <= 34:
        age_group = 2
    elif age <= 44:
        age_group = 3
    elif age <= 54:
        age_group = 4
    else:
        age_group = 5

    # ── Build input dataframe ────────────────────────────────────────────
    input_data = pd.DataFrame({
        "SECTOR": [sector],
        "SEX": [sex],
        "AGE": [age],
        "AGE_GROUP": [age_group],
        "ETH": [ethnicity],
        "REL": [religion],
        "MARITAL": [marital],
        "EDU": [edu],
        "RSHIP": [rship],
        "CUEDU": [cuedu],
        "SIN": [sinhala],
        "TAMIL": [tamil],
        "ENG": [english],
    })

    for col in CAT_FEATURES:
        if col in input_data.columns:
            input_data[col] = input_data[col].astype(int)

    # ── Main Content ─────────────────────────────────────────────────────
    st.sidebar.markdown("---")
    predict_btn = st.sidebar.button("🔮 Predict", use_container_width=True)

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("### 📋 Input Summary")
        summary_data = {
            "Feature": ["Sector", "Sex", "Age", "Age Group", "Ethnicity", "Religion",
                         "Marital Status", "Education", "Relationship to Head",
                         "Current Education", "Sinhala", "Tamil", "English"],
            "Value": [
                {1: "Urban", 2: "Rural", 3: "Estate"}[sector],
                {1: "Male", 2: "Female"}[sex],
                str(age),
                {1: "15-24", 2: "25-34", 3: "35-44", 4: "45-54", 5: "55-64"}[age_group],
                {1: "Sinhala", 2: "Sri Lankan Tamil", 3: "Indian Tamil",
                 4: "Sri Lankan Moor", 5: "Malay", 6: "Burger", 9: "Other"}[ethnicity],
                {1: "Buddhist", 2: "Hindu", 3: "Muslim", 4: "Roman Catholic/Other Christians", 9: "Other"}[religion],
                {1: "Never Married", 2: "Married", 3: "Widowed", 4: "Divorced", 5: "Separated"}[marital],
                str(edu),
                {1: "Head", 2: "Spouse", 3: "Son/Daughter", 4: "Parents",
                 5: "Other Relative", 6: "Domestic Servant", 7: "Boarder", 9: "Other"}[rship],
                {1: "School", 2: "University", 3: "Other Institution",
                 4: "Vocational/Technical", 5: "Does not attend"}[cuedu],
                {1: "Able to read and write", 2: "Unable to read and write"}[sinhala],
                {1: "Able to read and write", 2: "Unable to read and write"}[tamil],
                {1: "Able to read and write", 2: "Unable to read and write"}[english],
            ]
        }
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

    with col2:
        if predict_btn:
            # ── Prediction ───────────────────────────────────────────────
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0]

            if prediction == 0:
                st.markdown(f"""
                <div class="prediction-card employed">
                    <h2 style="color: #27ae60; margin:0;">✅ EMPLOYED</h2>
                    <p style="font-size: 1.3rem; margin: 0.5rem 0;">
                        Probability: <strong>{probability[0]:.1%}</strong> employed
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-card unemployed">
                    <h2 style="color: #e74c3c; margin:0;">⚠️ UNEMPLOYED</h2>
                    <p style="font-size: 1.3rem; margin: 0.5rem 0;">
                        Probability: <strong>{probability[1]:.1%}</strong> unemployed
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # ── Probability Bars ─────────────────────────────────────────
            st.markdown("#### Prediction Probabilities")
            prob_df = pd.DataFrame({
                "Status": ["Employed", "Unemployed"],
                "Probability": [probability[0], probability[1]]
            })
            fig, ax = plt.subplots(figsize=(6, 2))
            colors = ["#27ae60", "#e74c3c"]
            ax.barh(prob_df["Status"], prob_df["Probability"], color=colors, height=0.5)
            for i, (val, status) in enumerate(zip(prob_df["Probability"], prob_df["Status"])):
                ax.text(val + 0.01, i, f"{val:.1%}", va="center", fontweight="bold")
            ax.set_xlim(0, 1.1)
            ax.set_xlabel("Probability")
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # ── SHAP Explanation ─────────────────────────────────────────
            st.markdown("#### 🔍 SHAP Explanation")
            st.caption("Shows which features pushed the prediction towards Employed (blue) or Unemployed (red)")

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_data)

            fig, ax = plt.subplots(figsize=(10, 4))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=explainer.expected_value,
                    data=input_data.iloc[0].values,
                    feature_names=FEATURE_COLS,
                ),
                show=False,
                max_display=13,
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #95a5a6;">
                <h3>👈 Fill in the details and click <strong>Predict</strong></h3>
                <p>The model will predict whether the person is at risk of unemployment</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Model Performance Section ────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📈 Model Performance")

    try:
        metrics_df = pd.read_csv("plots/metrics.csv")
        metric_cols = st.columns(5)
        icons = ["🎯", "🔍", "📡", "⚖️", "📊"]
        for col_ui, (_, row), icon in zip(metric_cols, metrics_df.iterrows(), icons):
            col_ui.markdown(f"""
            <div class="metric-card">
                <p style="font-size: 0.9rem; color: #7f8c8d; margin: 0;">{icon} {row['Metric']}</p>
                <p style="font-size: 1.8rem; font-weight: 800; color: #2c3e50; margin: 0;">{row['Value']:.4f}</p>
            </div>
            """, unsafe_allow_html=True)
    except FileNotFoundError:
        st.info("Run `unemployment_predictor.py` first to generate metrics.")

    # ── Feature Importance Plot ──────────────────────────────────────────
    st.markdown("### 🏆 Feature Importance")
    importance = model.get_feature_importance()
    feat_imp = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Importance": importance
    }).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(feat_imp["Feature"], feat_imp["Importance"],
            color=plt.cm.viridis(np.linspace(0.3, 0.9, len(feat_imp))))
    ax.set_xlabel("Importance Score")
    ax.set_title("CatBoost Feature Importance", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Footer ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#bdc3c7;'>"
        "Built with CatBoost + SHAP + Streamlit"
        "</p>",
        unsafe_allow_html=True
    )
