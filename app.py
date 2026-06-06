import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

# ---------------------------
# PAGE SETTINGS
# ---------------------------
st.set_page_config(
    page_title="Credit Card Attrition Predictor",
    page_icon="💳",
    layout="wide"
)

# ---------------------------
# SET PLOT STYLE
# ---------------------------
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ---------------------------
# FIND AND LOAD MODEL
# ---------------------------
@st.cache_resource
def load_model():
    possible_paths = ["model.pkl", "model (5).pkl", "./model.pkl", "./model (5).pkl"]
    
    for path in possible_paths:
        if os.path.exists(path):
            st.success(f"✅ Found model at: {path}")
            try:
                return joblib.load(path)
            except Exception as e:
                st.error(f"Error loading model: {str(e)}")
                continue
    
    st.error("❌ Model file not found!")
    st.write("**Please ensure 'model.pkl' is in the same directory as this app.**")
    st.stop()

model = load_model()

# ---------------------------
# CUSTOM STYLE
# ---------------------------
st.markdown("""
<style>
.main {
    background-color: #f6f8fc;
}
.title {
    text-align: center;
    font-size: 42px;
    color: #0f4c81;
    font-weight: bold;
    margin-bottom: 10px;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: gray;
    margin-bottom: 30px;
}
.result-box {
    background: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.1);
    margin-top: 20px;
}
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 20px;
    border-radius: 10px;
    color: white;
    text-align: center;
}
.stButton > button {
    background-color: #0f4c81;
    color: white;
    font-weight: bold;
    font-size: 18px;
    padding: 10px 30px;
    border-radius: 8px;
    width: 100%;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    background-color: #0d3b63;
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(0,0,0,0.2);
}
</style>
""", unsafe_allow_html=True)

# ---------------------------
# TITLE SECTION
# ---------------------------
st.markdown('<p class="title">💳 Credit Card Customer Attrition Prediction</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Advanced Machine Learning Model to Predict Customer Churn Risk</p>', unsafe_allow_html=True)

# ---------------------------
# SIDEBAR INPUTS - ALL 22 FEATURES
# ---------------------------
st.sidebar.markdown("# 📋 Customer Details")

# Personal Information Section
with st.sidebar.expander("👤 Personal Information", expanded=True):
    clientnum = st.number_input("Client Number", 100000000, 999999999, 768805383, help="Unique client identifier")
    
    customer_age = st.slider("Customer Age", 18, 100, 35, help="Age of the customer in years")
    
    gender = st.selectbox("Gender", ["Male", "Female"], help="Customer's gender")
    gender_encoded = 1 if gender == "Male" else 0
    
    dependent_count = st.number_input("Number of Dependents", 0, 10, 2, help="Number of dependents")
    
    education_level = st.selectbox(
        "Education Level", 
        ["Graduate", "High School", "Uneducated", "Unknown", "College", "Post-Graduate", "Doctorate"],
        help="Highest education level completed"
    )
    education_mapping = {
        "High School": 0, "Graduate": 1, "Uneducated": 2, 
        "Unknown": 3, "College": 4, "Post-Graduate": 5, "Doctorate": 6
    }
    education_encoded = education_mapping[education_level]
    
    marital_status = st.selectbox(
        "Marital Status",
        ["Married", "Single", "Divorced", "Unknown"],
        help="Current marital status"
    )
    marital_mapping = {"Married": 0, "Single": 1, "Divorced": 2, "Unknown": 3}
    marital_encoded = marital_mapping[marital_status]
    
    income_category = st.selectbox(
        "Income Category",
        ["$40K - $60K", "Less than $40K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"],
        help="Annual income bracket"
    )
    income_mapping = {
        "Less than $40K": 0, "$40K - $60K": 1, "$60K - $80K": 2,
        "$80K - $120K": 3, "$120K +": 4, "Unknown": 5
    }
    income_encoded = income_mapping[income_category]
    
    card_category = st.selectbox(
        "Card Category",
        ["Blue", "Silver", "Gold", "Platinum"],
        help="Type of credit card"
    )
    card_mapping = {"Blue": 0, "Silver": 1, "Gold": 2, "Platinum": 3}
    card_encoded = card_mapping[card_category]

# Account Information Section
with st.sidebar.expander("📊 Account Information", expanded=True):
    months_on_book = st.slider("Months as Customer", 1, 60, 36, help="How long with the bank")
    total_relationship_count = st.number_input("Relationship Count", 1, 6, 4, help="Number of bank products used")
    months_inactive_12_mon = st.slider("Months Inactive (Last 12)", 0, 12, 2, help="Months with no activity")
    contacts_count_12_mon = st.number_input("Contacts Count (Last 12)", 0, 20, 3, help="Times contacted by bank")

# Financial Information Section
with st.sidebar.expander("💰 Financial Information", expanded=True):
    credit_limit = st.number_input("Credit Limit ($)", 1000.0, 50000.0, 5000.0, step=1000.0, format="%.0f")
    total_revolving_bal = st.number_input("Revolving Balance ($)", 0.0, 50000.0, 1000.0, step=500.0, format="%.0f")
    avg_open_to_buy = st.number_input("Available Credit ($)", 0.0, 50000.0, 4000.0, step=500.0, format="%.0f")
    avg_utilization_ratio = st.slider("Credit Utilization Ratio", 0.0, 1.0, 0.3, 0.01, help="Revolving balance / Credit limit")

# Transaction Information Section
with st.sidebar.expander("💸 Transaction History", expanded=True):
    total_amt_chng_q4_q1 = st.slider("Transaction Amount Change (Q4/Q1)", 0.0, 5.0, 1.0, 0.1)
    total_trans_amt = st.number_input("Total Transaction Amount ($)", 0.0, 20000.0, 4000.0, step=500.0, format="%.0f")
    total_trans_ct = st.number_input("Total Transaction Count", 0, 200, 60)
    total_ct_chng_q4_q1 = st.slider("Transaction Count Change (Q4/Q1)", 0.0, 5.0, 1.0, 0.1)

# Placeholders for derived features
naive_bayes_1 = 0.0
naive_bayes_2 = 0.0

# ---------------------------
# MAIN CONTENT - KEY METRICS
# ---------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Credit Utilization", f"{avg_utilization_ratio*100:.1f}%", 
              delta="High" if avg_utilization_ratio > 0.7 else "Normal",
              delta_color="inverse" if avg_utilization_ratio > 0.7 else "normal")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    monthly_spend = total_trans_amt / max(months_on_book, 1)
    st.metric("Monthly Spend", f"${monthly_spend:.0f}")
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Inactive Months", f"{months_inactive_12_mon} months",
              delta="High Risk" if months_inactive_12_mon > 3 else "Good",
              delta_color="inverse" if months_inactive_12_mon > 3 else "normal")
    st.markdown('</div>', unsafe_allow_html=True)

with col4:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    available_credit = credit_limit - total_revolving_bal
    st.metric("Available Credit", f"${available_credit:,.0f}")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ---------------------------
# VISUALIZATION SECTION
# ---------------------------
st.subheader("📊 Risk Analysis Dashboard")

# Create two columns for charts
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    # Risk Gauge Chart using matplotlib
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    
    # Calculate risk score based on key factors
    risk_score = (avg_utilization_ratio * 40 + 
                  (months_inactive_12_mon / 12) * 30 + 
                  (1 - total_ct_chng_q4_q1 / 5) * 30)
    risk_score = min(100, max(0, risk_score * 100))
    
    # Create gauge chart
    colors = ['#00ff00', '#ffff00', '#ff0000']
    if risk_score < 33:
        color = colors[0]
        risk_text = "Low Risk"
    elif risk_score < 66:
        color = colors[1]
        risk_text = "Medium Risk"
    else:
        color = colors[2]
        risk_text = "High Risk"
    
    # Pie chart gauge
    sizes = [risk_score, 100 - risk_score]
    wedges, texts, autotexts = ax1.pie(sizes, 
                                         colors=[color, '#e0e0e0'],
                                         startangle=90,
                                         counterclock=False,
                                         wedgeprops={'width': 0.3, 'edgecolor': 'white'},
                                         autopct='%1.0f%%',
                                         pctdistance=0.85)
    
    # Add circle in the center
    centre_circle = plt.Circle((0, 0), 0.70, fc='white', linewidth=0)
    fig1.gca().add_artist(centre_circle)
    
    ax1.set_title(f'Overall Attrition Risk: {risk_text}', fontsize=14, fontweight='bold', pad=20)
    plt.text(0, 0, f'{risk_score:.0f}%', ha='center', va='center', fontsize=24, fontweight='bold')
    
    st.pyplot(fig1)
    plt.close()

with chart_col2:
    # Risk Factors Bar Chart
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    
    risk_factors = ['Credit\nUtilization', 'Inactivity\nPeriod', 'Transaction\nDecline', 'Contact\nFrequency']
    risk_values = [
        avg_utilization_ratio * 100,
        (months_inactive_12_mon / 12) * 100,
        max(0, (1 - total_ct_chng_q4_q1 / 5) * 100),
        min(100, (contacts_count_12_mon / 20) * 100)
    ]
    
    colors_bar = ['#ff6b6b' if x > 60 else '#ffd93d' if x > 30 else '#6bcf7f' for x in risk_values]
    bars = ax2.bar(risk_factors, risk_values, color=colors_bar, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Risk Level (%)', fontsize=11)
    ax2.set_title('Risk Factor Analysis', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 100)
    ax2.axhline(y=60, color='red', linestyle='--', alpha=0.5, label='High Risk Threshold')
    ax2.axhline(y=30, color='orange', linestyle='--', alpha=0.5, label='Medium Risk Threshold')
    ax2.legend(loc='upper right', fontsize=8)
    
    # Add value labels on bars
    for bar, value in zip(bars, risk_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
                 f'{value:.0f}%', ha='center', va='bottom', fontweight='bold')
    
    st.pyplot(fig2)
    plt.close()

# Second row of charts
st.markdown("---")
chart_col3, chart_col4 = st.columns(2)

with chart_col3:
    # Transaction Trends Line Chart
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    
    quarters = ['Q1', 'Q2', 'Q3', 'Q4']
    # Simulate transaction trends based on user inputs
    base_amount = total_trans_amt / 4
    base_count = total_trans_ct / 4
    
    amount_trend = [
        base_amount,
        base_amount * (total_amt_chng_q4_q1 ** 0.33),
        base_amount * (total_amt_chng_q4_q1 ** 0.66),
        base_amount * total_amt_chng_q4_q1
    ]
    
    count_trend = [
        base_count,
        base_count * (total_ct_chng_q4_q1 ** 0.33),
        base_count * (total_ct_chng_q4_q1 ** 0.66),
        base_count * total_ct_chng_q4_q1
    ]
    
    ax3.plot(quarters, amount_trend, marker='o', linewidth=2, markersize=8, 
             label='Transaction Amount', color='#3498db')
    ax3.plot(quarters, count_trend, marker='s', linewidth=2, markersize=8, 
             label='Transaction Count', color='#e74c3c')
    ax3.set_xlabel('Quarter', fontsize=11)
    ax3.set_ylabel('Value', fontsize=11)
    ax3.set_title('Transaction Trends Over Time', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    st.pyplot(fig3)
    plt.close()

with chart_col4:
    # Customer Profile Radar Chart
    fig4, ax4 = plt.subplots(figsize=(6, 4), subplot_kw=dict(projection='polar'))
    
    categories = ['Age\nProfile', 'Financial\nHealth', 'Activity\nLevel', 'Loyalty', 'Spending\nPower', 'Risk\nTolerance']
    
    # Calculate normalized values (0-1 scale)
    age_score = min(1, customer_age / 80)
    financial_score = 1 - avg_utilization_ratio
    activity_score = 1 - (months_inactive_12_mon / 12)
    loyalty_score = min(1, months_on_book / 60)
    spending_score = min(1, total_trans_amt / 20000)
    risk_tolerance = avg_utilization_ratio
    
    values = [age_score, financial_score, activity_score, loyalty_score, spending_score, risk_tolerance]
    values += values[:1]  # Close the loop
    
    angles = [n / float(len(categories)) * 2 * np.pi for n in range(len(categories))]
    angles += angles[:1]
    
    ax4.plot(angles, values, 'o-', linewidth=2, color='#2ecc71')
    ax4.fill(angles, values, alpha=0.25, color='#2ecc71')
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(categories, size=9)
    ax4.set_ylim(0, 1)
    ax4.set_title('Customer Profile Analysis', fontsize=14, fontweight='bold', pad=20)
    
    st.pyplot(fig4)
    plt.close()

# ---------------------------
# PREDICTION SECTION
# ---------------------------
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔍 PREDICT ATTRITION RISK", use_container_width=True)

if predict_button:
    # Prepare input array with ALL 22 features
    input_data = np.array([[
        clientnum, customer_age, gender_encoded, dependent_count,
        education_encoded, marital_encoded, income_encoded, card_encoded,
        months_on_book, total_relationship_count, months_inactive_12_mon,
        contacts_count_12_mon, credit_limit, total_revolving_bal, avg_open_to_buy,
        total_amt_chng_q4_q1, total_trans_amt, total_trans_ct,
        total_ct_chng_q4_q1, avg_utilization_ratio, naive_bayes_1, naive_bayes_2
    ]])
    
    # Make prediction
    prediction = model.predict(input_data)
    
    # Get probabilities
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        leave_prob = probabilities[0] * 100
        stay_prob = probabilities[1] * 100
    else:
        leave_prob = 50.0
        stay_prob = 50.0
    
    st.markdown('<div class="result-box">', unsafe_allow_html=True)
    
    st.subheader("📊 Prediction Result")
    
    # Confusion Matrix Style Visualization
    fig5, (ax5, ax6) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Prediction confidence gauge
    confidence_data = [stay_prob, leave_prob]
    labels = ['Stays', 'Leaves']
    colors_pred = ['#2ecc71', '#e74c3c']
    ax5.pie(confidence_data, labels=labels, colors=colors_pred, autopct='%1.1f%%',
            startangle=90, explode=(0.05, 0.05))
    ax5.set_title('Prediction Confidence', fontsize=12, fontweight='bold')
    
    # Risk meter
    risk_meter_data = [leave_prob, 100 - leave_prob]
    wedges, texts, autotexts = ax6.pie(risk_meter_data, 
                                         colors=['#e74c3c' if leave_prob > 50 else '#f39c12', '#ecf0f1'],
                                         startangle=90,
                                         counterclock=False,
                                         wedgeprops={'width': 0.3, 'edgecolor': 'white'},
                                         autopct='%1.0f%%')
    centre_circle = plt.Circle((0, 0), 0.70, fc='white', linewidth=0)
    ax6.add_artist(centre_circle)
    ax6.set_title('Attrition Risk Level', fontsize=12, fontweight='bold')
    ax6.text(0, 0, f'{leave_prob:.0f}%', ha='center', va='center', fontsize=20, fontweight='bold')
    
    st.pyplot(fig5)
    plt.close()
    
    result_col1, result_col2 = st.columns(2)
    
    with result_col1:
        if prediction[0] == 0:
            st.error("### ⚠️ HIGH ATTRITION RISK")
            st.markdown("**This customer is likely to leave the bank soon.**")
            
            st.markdown("#### 🎯 Recommended Actions:")
            st.markdown("""
            - 💰 Offer retention incentives and bonuses
            - 📞 Schedule proactive customer outreach
            - 💳 Consider credit limit increase
            - 🎁 Provide loyalty rewards program
            - 📧 Send personalized offers
            """)
        else:
            st.success("### ✅ LOW ATTRITION RISK")
            st.markdown("**This customer is likely to stay.**")
            
            st.markdown("#### 📈 Recommendations:")
            st.markdown("""
            - Continue monitoring engagement
            - Consider loyalty program enrollment
            - Regular communication about benefits
            - Review for potential upgrades
            """)
    
    with result_col2:
        st.markdown("#### 📊 Detailed Statistics")
        
        # Create a small dataframe for stats
        stats_data = {
            'Metric': ['Age', 'Account Age (Months)', 'Monthly Transactions', 'Avg Transaction Value'],
            'Value': [f'{customer_age} yrs', f'{months_on_book} months', 
                      f'{total_trans_ct}', f'${total_trans_amt/total_trans_ct:.2f}' if total_trans_ct > 0 else '$0']
        }
        stats_df = pd.DataFrame(stats_data)
        st.table(stats_df)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Add explanation section
    with st.expander("ℹ️ Understanding the Visualizations"):
        st.markdown("""
        **Risk Gauge:** Shows overall attrition risk level based on multiple factors
        
        **Risk Factors Bar Chart:** Breakdown of individual risk components:
        - Credit Utilization: High usage indicates financial stress
        - Inactivity Period: Long inactive periods increase churn risk
        - Transaction Decline: Decreasing transactions signal disengagement
        - Contact Frequency: High contact rates may indicate service issues
        
        **Transaction Trends:** Shows customer behavior patterns over time
        
        **Radar Chart:** Comprehensive customer profile across key dimensions
        
        **Model Accuracy:** ~84% on test data
        
        **Note:** This tool provides predictions based on historical data patterns.
        """)

# ---------------------------
# FOOTER
# ---------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray; font-size: 12px;'>"
    "⚠️ This tool provides predictions based on historical data. "
    "For critical decisions, consult with domain experts.</p>",
    unsafe_allow_html=True
)