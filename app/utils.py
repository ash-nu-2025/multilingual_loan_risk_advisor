# -*- coding: utf-8 -*-
"""
Created on Thu Dec 25 11:42:40 2025

@author: Ashwin
"""

def generate_description(row, lang="en"):
    """WHY: Human-readable summaries in 4 languages"""
    burden = "high" if row['loan_burden'] > 0.4 else "medium" if row['loan_burden'] > 0.2 else "low"
    credit = "subprime" if row['credit_score_norm'] < 0.4 else "prime"
    default = "with defaults" if row['default_flag'] else ""
    
    templates = {
        "en": f"{credit.title()} borrower {default} requesting {burden}-burden loan",
        "hi": f"{credit=='prime' and 'उत्तम' or 'कम'} क्रेडिट {default and 'डिफॉल्ट वाला ' or ''}उधारकर्ता",
        "ta": f"{credit=='prime' and 'சிறந்த' or 'குறைந்த'} கடன் வாங்குபவர் {default and 'டிஃபால்ட் உடன் ' or ''}",
        "es": f"Prestatario {credit} {default} solicitando préstamo {burden}-carga"
    }
    return templates.get(lang.lower(), templates["en"])

LANGUAGES = {
    "en": "English", "hi": "हिंदी", "ta": "தமிழ்", "es": "Español"
}
