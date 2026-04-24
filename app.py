import streamlit as st
import pandas as pd
import plotly.express as px
import os
from pathlib import Path
from src.llm_engine import LLMEngine

# Initialize LLM Engine
llm = LLMEngine()

@st.cache_data
def get_ai_translation(text):
    return llm.translate_to_english(text)

# Page Configuration
st.set_page_config(
    page_title="Renewal Intelligence Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Advanced Styling for Premium Enterprise Feel
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    /* Core Typography & Background */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #F9FAFB;
    }
    
    .main {
        background-color: #0B1220;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1F2937;
    }
    
    [data-testid="stSidebar"] .stMarkdown h1, 
    [data-testid="stSidebar"] .stMarkdown h2, 
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #38BDF8;
    }

    /* Global Spacing */
    .main .block-container {
        padding-top: 3rem;
        padding-bottom: 5rem;
        padding-left: 4rem;
        padding-right: 4rem;
    }

    /* KPI Card (stMetric) Styling */
    [data-testid="stMetric"] {
        background-color: #111827 !important;
        padding: 24px !important;
        border-radius: 12px !important;
        border: 1px solid #1F2937 !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    
    [data-testid="stMetric"]:hover {
        border-color: #2563EB !important;
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.2) !important;
    }

    [data-testid="stMetricLabel"] {
        color: #9CA3AF !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }

    [data-testid="stMetricValue"] {
        color: #F9FAFB !important;
        font-size: 28px !important;
        font-weight: 700 !important;
    }

    /* Dataframe Header Tweaks (Limited CSS control via Streamlit) */
    .stDataFrame {
        border: 1px solid #1F2937;
        border-radius: 8px;
    }

    /* Button and Input Styling */
    .stButton>button {
        background-color: #2563EB;
        color: white;
        border-radius: 6px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }
    
    .stButton>button:hover {
        background-color: #1D4ED8;
        border: none;
    }

    /* Section Spacing */
    .stHeader {
        margin-bottom: 2.5rem;
    }
    
    /* Custom Badge Simulation */
    .risk-high { color: #EF4444; font-weight: 700; }
    .risk-medium { color: #F59E0B; font-weight: 700; }
    .risk-low { color: #10B981; font-weight: 700; }

</style>
""", unsafe_allow_html=True)

# Helper for Large Number Formatting
def format_big_number(num):
    if pd.isna(num): return "$0"
    if num >= 1_000_000:
        return f"${num/1_000_000:.2f}M"
    if num >= 1_000:
        return f"${num/1_000:.1f}K"
    return f"${num:,.0f}"

# Data Loading
@st.cache_data
def load_final_scores():
    path = Path("outputs/final_risk_scores.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    
    # Force text columns to string to prevent Arrow serialization errors
    text_cols = ["top_3_reasons", "risk_tier", "account_name"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    # Sanitize any remaining object columns automatically
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].fillna("").astype(str)

    # Global Cleanliness Pass for numerical columns
    df = df.fillna(0)
    
    df['contract_end_date'] = pd.to_datetime(df['contract_end_date'])
    return df

df = load_final_scores()

if df is None:
    st.error("⚠️ Final risk scores not found. Please run the pipeline first.")
    st.stop()

# Sidebar Filters
st.sidebar.title("🔍 Strategy Filters")
st.sidebar.markdown("---")
search_query = st.sidebar.text_input("Account Search", placeholder="Enter name...")
selected_tiers = st.sidebar.multiselect("Risk Tier", ["High", "Medium", "Low"], default=["High", "Medium"])
min_arr = st.sidebar.slider("Min ARR Impact", 0, int(df['arr'].max()), 0)

# Filter Logic
filtered_df = df[df['risk_tier'].isin(selected_tiers)]
if search_query:
    filtered_df = filtered_df[filtered_df['account_name'].str.contains(search_query, case=False)]
filtered_df = filtered_df[filtered_df['arr'] >= min_arr]

# --- UI Header ---
st.title("🛡️ Renewal Intelligence Engine")
st.markdown("##### High-fidelity churn prediction and strategic prioritization")
st.markdown("<br>", unsafe_allow_html=True)

# --- KPI Section ---
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

total_at_risk = len(df[df['risk_tier'] != 'Low'])
high_risk_arr = df[df['risk_tier'] == 'High']['arr'].sum()
avg_score = df['risk_score'].mean()
renewal_90_days = len(df[df['renewal_days_remaining'] <= 90])

with kpi1:
    st.metric("Risk Volume", total_at_risk, help="Count of Med/High risk accounts")
with kpi2:
    st.metric("High Risk Exposure", format_big_number(high_risk_arr))
with kpi3:
    st.metric("Avg Risk Index", f"{avg_score:.1f}")
with kpi4:
    st.metric("90D Renewals", renewal_90_days)

st.markdown("<br>", unsafe_allow_html=True)

# --- Main Analytics Layout ---
col_main, col_side = st.columns([1.8, 1.2], gap="large")

with col_main:
    st.subheader("📋 Executive Priority List")
    st.markdown("_Ranked by ARR-Weighted Risk Impact (Priority Score)_")
    
    # Prep Table Data
    table_df = filtered_df.sort_values('priority_score', ascending=False)
    
    st.dataframe(
        table_df[[
            'account_name', 'risk_tier', 'risk_score', 'priority_score', 
            'arr', 'contract_end_date', 'top_3_reasons'
        ]],
        column_config={
            "account_name": st.column_config.TextColumn("Account", width="medium"),
            "risk_tier": st.column_config.TextColumn("Tier"),
            "risk_score": st.column_config.NumberColumn("Risk Index", format="%d"),
            "priority_score": st.column_config.NumberColumn("Priority Impact", format="$%d"),
            "arr": st.column_config.NumberColumn("ARR", format="$%d"),
            "contract_end_date": st.column_config.DateColumn("Renewal Date"),
            "top_3_reasons": st.column_config.TextColumn("Risk Drivers", width="large")
        },
        width="stretch",
        hide_index=True
    )

with col_side:
    st.subheader("💡 Strategic Insights")
    
    # Strategic Alert
    legacy_count = len(df[df['is_legacy_sdk'] == True])
    st.warning(f"**Changelog Alert:** {legacy_count} accounts are exposed to the **SDK v3 Deprecation** risk near renewal.")
    
    # Large Scatter Chart
    fig = px.scatter(
        filtered_df, 
        x="risk_score", 
        y="arr", 
        size="priority_score", 
        color="risk_tier",
        hover_name="account_name",
        title="Revenue vs Risk Matrix",
        labels={"risk_score": "Risk Index", "arr": "Account ARR"},
        color_discrete_map={"High": "#FF4B4B", "Medium": "#FFA500", "Low": "#00CC96"},
        height=500
    )
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color="white",
        margin=dict(l=0, r=0, t=40, b=0),
        xaxis=dict(title_font=dict(size=14)),
        yaxis=dict(title_font=dict(size=14))
    )
    st.plotly_chart(fig, width="stretch")

st.markdown("<br><br>", unsafe_allow_html=True)

# --- Account Drilldown ---
st.subheader("🔍 Strategic Drilldown")
selected_acc = st.selectbox("Select an account for full diagnostic report", table_df['account_name'].unique())

if selected_acc:
    acc_row = df[df['account_name'] == selected_acc].iloc[0]
    
    # Metric Grid for Drilldown
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Score", f"{acc_row['risk_score']:.0f}")
    m2.metric("NPS Score", f"{acc_row['latest_nps']:.1f}")
    m3.metric("Usage Trend", f"{acc_row['usage_change_3m']:.1f}%")
    m4.metric("User Velocity", f"-{int(acc_row['active_user_drop'])}")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # --- AI Strategic Summary ---
    with st.container():
        st.markdown("#### 🤖 AI Strategic Insight")
        with st.spinner("Analyzing account signals..."):
            analysis = llm.get_structured_risk_analysis(acc_row.to_dict())
            
            ai_col1, ai_col2 = st.columns([1.5, 1], gap="medium")
            
            with ai_col1:
                st.markdown("**Strategic Summary**")
                st.write(analysis.get("summary", "Analysis unavailable."))
                
            with ai_col2:
                st.markdown("**Recommended Next Step**")
                st.success(analysis.get("next_step", "No recommendation available."))
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    d1, d2 = st.columns([1, 1], gap="large")
    
    with d1:
        st.markdown("#### 🚩 Primary Risk Drivers")
        reasons = str(acc_row['top_3_reasons']).split(" | ")
        for r in reasons:
            if r != "0" and r != "" and r != "nan":
                icon = "🔴" if acc_row['risk_tier'] == "High" else "🟠"
                color_class = "risk-high" if acc_row['risk_tier'] == "High" else "risk-medium"
                st.markdown(f"""
                <div style="background-color: #1F2937; padding: 12px; border-radius: 8px; border-left: 4px solid {'#EF4444' if acc_row['risk_tier'] == 'High' else '#F59E0B'}; margin-bottom: 8px;">
                    <span style="margin-right: 8px;">{icon}</span>
                    <span class="{color_class}">{r}</span>
                </div>
                """, unsafe_allow_html=True)
            
    with d2:
        st.markdown("#### 💬 Customer Sentiment")
        comment = acc_row['verbatim_comment']
        if comment and str(comment) != '0' and str(comment) != 'nan':
            st.info(f'"{comment}"')
            
            # Show translation button if non-ASCII characters detected
            if any(ord(c) > 127 for c in str(comment)):
                if st.button("🌐 Translate to English", key=f"trans_{selected_acc}"):
                    with st.spinner("Translating..."):
                        translated = get_ai_translation(comment)
                        st.markdown(f"""
                        <div style="background-color: #111827; padding: 12px; border-radius: 8px; border: 1px dashed #38BDF8; margin-top: 10px;">
                            <small style="color: #38BDF8;">English Translation:</small><br>
                            {translated}
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.markdown("_No qualitative feedback recorded for this cycle._")

    # Metadata Table
    with st.expander("View Full Account Context"):
        st.json({
            "Account ID": int(acc_row['account_id']),
            "Industry": acc_row['industry'],
            "Region": acc_row['region'],
            "Plan": acc_row['plan_tier'],
            "CSM Owner": acc_row['csm_name'],
            "SDK Version": acc_row['sdk_version'],
            "Days to Renewal": int(acc_row['renewal_days_remaining'])
        })

# Footer
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown("<center style='opacity: 0.5'>Renewal Intelligence Engine | Built for Strategic BizOps</center>", unsafe_allow_html=True)
