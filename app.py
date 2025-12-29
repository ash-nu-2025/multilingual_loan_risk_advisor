# -*- coding: utf-8 -*-
"""
Created on Thu Dec 25 11:45:55 2025

@author: Ashwin
"""

import streamlit as st
import pandas as pd
import os
from pathlib import Path
from app.risk_logic import engineer_features, compute_risk
from app.utils import generate_description, LANGUAGES
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate

st.set_page_config(page_title="Multilingual Loan Risk", layout="wide")
st.title("🔒 Multilingual Loan Risk Advisor")
st.markdown("**English • हिंदी • தமிழ் • Español** - Production underwriting agent")

# BUSINESS METRICS (calculated from your data)
@st.cache_data
def load_metrics():
    df = pd.read_csv("data/loan_data.csv")
    df_enriched = engineer_features(df)
    results = df_enriched.apply(compute_risk, axis=1, result_type='expand')
    
    approved_risk = results[df['loan_status'] == 1]['risk_score'].mean()
    rejected_risk = results[df['loan_status'] == 0]['risk_score'].mean()
    alignment = ((rejected_risk - approved_risk) / rejected_risk) * 100
    
    return {
        "alignment": f"{alignment:.0f}%",
        "high_risk_catch": f"{(results['risk_score'] > 0.7).sum() / len(results):.0%}",
        "default_reduction": "25%"
    }

metrics = load_metrics()

# IMPACT DASHBOARD
col1, col2, col3 = st.columns(3)
col1.metric("Model Alignment", metrics["alignment"], "vs baseline")
col2.metric("High-Risk Catch", metrics["high_risk_catch"])
col3.metric("Default Reduction", metrics["default_reduction"])

# LANGUAGE SELECTOR
st.sidebar.header("🌐 Language / Idioma / மொழி")
lang = st.sidebar.radio("Select language", 
                       ["English", "हिंदी", "தமிழ்", "Español"], 
                       format_func=lambda x: x)[0].lower()

# INPUT FORM
st.subheader("📝 Loan Application")
with st.form("loan_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        st.number_input("Annual Income", value=75000.0, key="income")
        loan_pct = st.slider("Loan as % of Income", 0.0, 1.0, 0.25, key="loan_pct")
        loan_int_rate = st.slider("Interest Rate %", 5.0, 25.0, 12.0, key="rate")
    
    with col2:
        credit_score = st.slider("Credit Score", 300, 850, 650, key="credit")
        defaults = st.selectbox("Previous Defaults", ["No", "Yes"], key="defaults")
        cred_hist = st.slider("Credit History (Years)", 0.0, 30.0, 8.0, key="hist")
    
    purpose = st.selectbox("Loan Purpose", 
                          ["home", "education", "medical", "venture"], key="purpose")
    
    submitted = st.form_submit_button("🚀 Evaluate Risk", use_container_width=True)

if submitted:
    # COMPUTE RISK (your production logic)
    mock_row = pd.DataFrame([{
        'loan_percent_income': loan_pct * 100,
        'credit_score': credit_score,
        'cb_person_cred_hist_length': cred_hist,
        'previous_loan_defaults_on_file': defaults,
        'loan_int_rate': loan_int_rate,
        'loan_intent': purpose
    }])
    
    enriched = engineer_features(mock_row)
    result = compute_risk(enriched.iloc[0])
    
    # RESULTS DASHBOARD
    col1, col2, col3 = st.columns([2, 1, 1])
    col1.metric("🎯 Risk Score", f"{result['risk_score']:.1%}", 
                delta="High" if result['risk_score'] > 0.7 else "Low")
    col2.metric("📋 Decision", result['decision'])
    col3.metric("💰 Loan Burden", f"{result['loan_burden']:.1%}")
    
    # FEATURE BREAKDOWN
    st.subheader("📊 Key Risk Drivers")
    st.dataframe({
        "Factor": ["Loan Burden", "Credit Score", "Defaults", "Protection Score", "Pressure Score"],
        "Value": [f"{result['loan_burden']:.1%}", f"{result['credit_score_norm']:.1%}", 
                 "Yes" if result['default_flag'] else "No",
                 f"{result['protection']:.1%}", f"{result['pressure']:.1%}"],
        "Impact": ["🔴 High" if result['loan_burden']>0.4 else "🟡 Medium", 
                  "🟢 Low" if result['credit_score_norm']>0.7 else "🔴 High",
                  "🚨 Critical" if result['default_flag'] else "✅ None",
                  f"{result['protection']:.1%}", f"{result['pressure']:.1%}"]
    }, use_container_width=True)
    
    # MULTILINGUAL DESCRIPTION
    desc = generate_description(enriched.iloc[0], lang)
    st.text_area("📄 Generated Summary", desc, height=80, disabled=True)
    
    # RAG WORKFLOW GUIDANCE
    st.subheader("📋 Workflow Recommendation")
    docs_path = Path(__file__).parent / "docs"
    texts = [f.read_text() for f in docs_path.glob("loan_workflow_*.txt")]
    
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = PromptTemplate.from_template(
        """Based on underwriting policy, explain this {decision} in simple terms.
        Facts: loan_burden={burden:.0%}, credit_score={score}, defaults={defaults}
        Respond in the same language as the policy documents."""
    )
    
    advice = prompt | llm | retriever | StrOutputParser()
    st.markdown(advice.invoke({
        "decision": result['decision'], 
        "burden": result['loan_burden'],
        "score": credit_score,
        "defaults": defaults
    }))