# -*- coding: utf-8 -*-
"""
Created on Thu Dec 25 11:25:42 2025

@author: Ashwin
"""

from app.risk_logic import engineer_features, compute_risk
import pandas as pd

df = pd.read_csv('data/loan_data.csv').head(20)
df_enriched = engineer_features(df)
results = df_enriched.apply(compute_risk, axis=1, result_type='expand')

print("✅ Model works!")
print(f"Avg risk approved loans: {results[results.index.isin(df[df['loan_status']==1].index)]['risk_score'].mean():.1%}")
print(f"Avg risk rejected loans: {results[results.index.isin(df[df['loan_status']==0].index)]['risk_score'].mean():.1%}")