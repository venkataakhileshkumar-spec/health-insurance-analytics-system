"""Streamlit dashboard. Run: streamlit run app.py"""
import streamlit as st
from src import analytics as an, database as db, models, data_generator as gen

st.set_page_config(page_title="Health Insurance Analytics", layout="wide")
st.title("🏥 Health Insurance Analytics System")

try:
    p, c = db.load()
except Exception:
    st.error("No data found. Run `python main.py generate` first.")
    st.stop()

# Sidebar filters
st.sidebar.header("Filters")
regions = st.sidebar.multiselect("Region", gen.REGIONS, default=gen.REGIONS)
plans = st.sidebar.multiselect("Plan", list(gen.PLANS), default=list(gen.PLANS))
p = p[p["region"].isin(regions) & p["plan"].isin(plans)]
c = c[c["policy_id"].isin(p["policy_id"])]

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Breakdowns", "Fraud Watch", "Cost Predictor"])

with tab1:
    k = an.summary_kpis(p, c)
    cols = st.columns(4)
    cols[0].metric("Policyholders", f"{k['policyholders']:,}")
    cols[1].metric("Total Claims", f"{k['total_claims']:,}")
    cols[2].metric("Loss Ratio", f"{k['loss_ratio_pct']}%")
    cols[3].metric("Rejection Rate", f"{k['rejection_rate_pct']}%")
    st.subheader("Monthly paid claims")
    st.line_chart(an.monthly_trend(c).set_index("month"))

with tab2:
    a, b = st.columns(2)
    a.subheader("By age group"); a.bar_chart(an.claims_by_age_group(p, c).set_index("age_group")["total"])
    b.subheader("By claim type"); b.bar_chart(an.claims_by(p, c, "claim_type").set_index("claim_type")["total"])
    st.subheader("Loss ratio by plan"); st.dataframe(an.loss_ratio_by_plan(p, c), use_container_width=True)
    st.subheader("Top claimants"); st.dataframe(an.top_claimants(p, c), use_container_width=True)

with tab3:
    z = st.slider("Z-score threshold", 1.0, 5.0, 3.0, 0.5)
    st.dataframe(an.flag_suspicious_claims(c, z), use_container_width=True)

with tab4:
    @st.cache_resource
    def get_model():
        return models.train(*db.load())
    model, cols_, metrics = get_model()
    st.caption(f"Model performance — MAE: {metrics['MAE']}, R²: {metrics['R2']}")
    x1, x2, x3 = st.columns(3)
    age = x1.slider("Age", 18, 80, 40); bmi = x2.slider("BMI", 15.0, 45.0, 26.0)
    smoker = x3.checkbox("Smoker")
    gender = x1.selectbox("Gender", ["M", "F"]); region = x2.selectbox("Region", gen.REGIONS)
    plan = x3.selectbox("Plan", list(gen.PLANS))
    if st.button("Predict"):
        st.success(f"Estimated annual claim cost: ₹{models.predict_cost(model, cols_, age, bmi, smoker, gender, region, plan):,.2f}")
