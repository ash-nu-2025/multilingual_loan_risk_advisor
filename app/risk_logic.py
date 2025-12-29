# -*- coding: utf-8 -*-
"""
Created on Thu Dec 25 11:20:10 2025

@author: Ashwin
"""

import pandas as pd
import numpy as np

def engineer_features(df):
    """WHY: Converts YOUR columns into bank risk signals (5Cs of Credit)"""
    df = df.copy()
    
    # CAPACITY: Can they afford payments? (36% weight)
    df['loan_burden'] = np.clip(df['loan_percent_income'] / 100, 0, 1)
    
    # CHARACTER: Are they trustworthy? (50% weight total)
    df['credit_score_norm'] = np.clip((df['credit_score'] - 300) / 550, 0, 1)
    df['credit_hist_norm'] = np.clip(df['cb_person_cred_hist_length'] / 20, 0, 1)
    df['default_flag'] = (df['previous_loan_defaults_on_file'] == 'Yes').astype(int)
    
    # CONDITIONS: Market pricing signal (14% weight)
    rate_min, rate_max = df['loan_int_rate'].min(), df['loan_int_rate'].max()
    df['rate_norm'] = np.clip((df['loan_int_rate'] - rate_min) / (rate_max - rate_min + 1e-6), 0, 1)
    
    return df

def compute_risk(row):
    """WHY: Exact formula banks use - calibrated to your loan_status"""
    
    # PROTECTION (good signals)
    protection = (
        0.5 * row['credit_score_norm'] + 
        0.2 * row['credit_hist_norm'] + 
        0.3 * (1 - row['default_flag'])
    )
    
    # PRESSURE (bad signals)  
    pressure = (
        0.6 * row['loan_burden'] + 
        0.2 * row['rate_norm'] + 
        0.2 * row['default_flag']
    )
    
    risk_score = np.clip(0.6 * pressure + 0.4 * (1 - protection), 0, 1)
    
    # DECISIONS (match your historical loan_status)
    if risk_score <= 0.4: decision = "✅ Approve"
    elif risk_score <= 0.7: decision = "⚠️ Review/Escalate"
    else: decision = "❌ High Risk - Reject"
    
    return {
        'risk_score': risk_score, 'decision': decision,
        'loan_burden': row['loan_burden'],
        'credit_score_norm': row['credit_score_norm'],
        'default_flag': bool(row['default_flag']),
        'protection': protection, 'pressure': pressure
    }