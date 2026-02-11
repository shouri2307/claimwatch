"""
ClaimWatch AI - test3.py
Combines: test.py logic + premium UI + OCR (PDF + Image) with visible document preview.
- Logic: Full hybrid (make_prediction, red flags, encoders, scaler) from test.py
- UI: Premium glassmorphism, metric cards, gauge, receipt, feature importance from test.py
- OCR: PDF (pdfplumber + fallback pytesseract) and images (PIL + pytesseract); uploaded doc is displayed.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import json
from pathlib import Path
from datetime import datetime, timedelta
import plotly.graph_objects as go
import pdfplumber
from groq import Groq
from PIL import Image
import pytesseract

# ============================================================================
# CONFIGURATION & SETUP
# ============================================================================

st.set_page_config(page_title="ClaimWatch AI v7.0 + OCR", page_icon="🛡️", layout="wide")

GROQ_API_KEY = "grq....."  # Paste your key for OCR AI parsing (or use sidebar key)

MODEL_DIR = Path("models")

# ============================================================================
# PREMIUM CSS (from test.py)
# ============================================================================

def apply_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');
        :root {
            --bg-primary: #0a0e27;
            --bg-secondary: #1a1f3a;
            --bg-card: rgba(26, 31, 58, 0.7);
            --bg-card-hover: rgba(36, 42, 68, 0.85);
            --text-primary: #e8eaf6;
            --text-secondary: #9fa8da;
            --text-muted: #7986cb;
            --accent-primary: #00e5ff;
            --accent-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            --border-color: rgba(103, 126, 234, 0.2);
            --shadow-md: 0 8px 24px rgba(0, 0, 0, 0.4);
            --shadow-lg: 0 16px 48px rgba(0, 0, 0, 0.5);
            --glow: 0 0 20px rgba(0, 229, 255, 0.4);
        }
        @media (prefers-color-scheme: light) {
            :root {
                --bg-primary: #f5f7fa;
                --bg-secondary: #ffffff;
                --bg-card: rgba(255, 255, 255, 0.95);
                --text-primary: #1a1f36;
                --text-secondary: #4a5568;
                --text-muted: #718096;
                --border-color: rgba(103, 126, 234, 0.15);
            }
        }
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--text-primary); background: var(--bg-primary); }
        .stApp { background: var(--bg-primary); }
        .main-header {
            font-size: 4rem; font-weight: 900;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            text-align: center; margin-bottom: 0;
        }
        .sub-header { text-align: center; color: var(--text-secondary); font-size: 1.25rem; margin-bottom: 3rem; }
        .metric-container {
            background: var(--bg-card); backdrop-filter: blur(20px); border: 1px solid var(--border-color);
            border-radius: 20px; padding: 28px 20px; text-align: center; box-shadow: var(--shadow-md);
            transition: all 0.4s ease;
        }
        .metric-container:hover { transform: translateY(-8px); box-shadow: var(--shadow-lg), var(--glow); }
        .metric-label { font-size: 0.85rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 12px; }
        .metric-value { font-size: 2.5rem; font-weight: 800; background: var(--accent-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .fraud-card {
            background: var(--bg-card); backdrop-filter: blur(20px); border-left: 5px solid #ee0979;
            padding: 32px; border-radius: 20px; box-shadow: var(--shadow-lg);
        }
        .fraud-card h2 { color: #ff6a00; font-size: 2rem; font-weight: 800; margin: 0 0 12px 0; }
        .fraud-card p { color: var(--text-secondary); font-size: 1.1rem; margin: 0; }
        .legit-card {
            background: var(--bg-card); backdrop-filter: blur(20px); border-left: 5px solid #11998e;
            padding: 32px; border-radius: 20px; box-shadow: var(--shadow-lg);
        }
        .legit-card h2 { color: #38ef7d; font-size: 2rem; font-weight: 800; margin: 0 0 12px 0; }
        .legit-card p { color: var(--text-secondary); font-size: 1.1rem; margin: 0; }
        .receipt-card {
            background: var(--bg-card); backdrop-filter: blur(20px); border-radius: 20px; padding: 28px;
            border: 1px solid var(--border-color); box-shadow: var(--shadow-md);
        }
        .receipt-row { display: flex; justify-content: space-between; padding: 14px 0; border-bottom: 1px dashed var(--border-color); font-size: 1rem; color: var(--text-secondary); }
        .receipt-total { display: flex; justify-content: space-between; padding-top: 20px; margin-top: 8px; font-weight: 800; font-size: 1.5rem; background: var(--accent-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .stButton>button {
            width: 100%; background: var(--accent-gradient); color: white; border-radius: 16px; height: 3.8em;
            font-size: 1.15rem; font-weight: 700; border: none; box-shadow: var(--shadow-md), var(--glow);
        }
        .stButton>button:hover { transform: translateY(-4px); box-shadow: var(--shadow-lg); }
        [data-testid="stSidebar"] { background: var(--bg-secondary); border-right: 1px solid var(--border-color); }
        [data-testid="stFileUploader"] { background: var(--bg-card); border: 2px dashed var(--border-color); border-radius: 16px; padding: 32px; }
        .doc-preview { border-radius: 12px; overflow: hidden; box-shadow: var(--shadow-md); margin: 1rem 0; }
        </style>
    """, unsafe_allow_html=True)

# ============================================================================
# MODEL & ARTIFACTS (from test.py)
# ============================================================================

@st.cache_resource
def load_model_artifacts():
    try:
        base = MODEL_DIR if MODEL_DIR.exists() else Path(".")
        artifacts = {}
        with open(base / "model.pkl", 'rb') as f: artifacts['model'] = pickle.load(f)
        with open(base / "encoders.pkl", 'rb') as f: artifacts['encoders'] = pickle.load(f)
        with open(base / "scaler.pkl", 'rb') as f: artifacts['scaler'] = pickle.load(f)
        with open(base / "model_columns.pkl", 'rb') as f: artifacts['model_columns'] = pickle.load(f)
        with open(base / "feature_importance.pkl", 'rb') as f: artifacts['feature_importance'] = pickle.load(f)
        try:
            with open(base / "optimal_threshold.pkl", 'rb') as f: artifacts['optimal_threshold'] = pickle.load(f)
        except: artifacts['optimal_threshold'] = 0.4
        return artifacts
    except: return None

# ============================================================================
# OCR & DOCUMENT EXTRACTION (exact from Pro: PDF + Image + Groq LLM)
# ============================================================================

def extract_text_from_document(uploaded_file):
    """
    Extract text from PDF or Image using OCR (exact Pro logic).
    PDF: pdfplumber text; if page has no text, OCR with pytesseract (resolution=300).
    Image: PIL + pytesseract, grayscale, --psm 6.
    Returns (text, None) or (None, error_string).
    """
    try:
        uploaded_file.seek(0)
        file_type = uploaded_file.type
        text = ""

        if 'pdf' in file_type:
            with pdfplumber.open(uploaded_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                    else:
                        img = page.to_image(resolution=300)
                        pil_img = img.original
                        ocr_text = pytesseract.image_to_string(pil_img)
                        text += ocr_text + "\n"

        elif 'image' in file_type:
            image = Image.open(uploaded_file)
            image = image.convert('L')
            text = pytesseract.image_to_string(image, config='--psm 6')

        return (text.strip() if text else None), None
    except Exception as e:
        return None, f"Error extracting document: {str(e)}"


def smart_parse_claim_data(extracted_text):
    """
    Use Groq LLM to intelligently parse extracted text and fill claim fields (exact Pro logic).
    """
    try:
        client = Groq(api_key=GROQ_API_KEY)
        prompt = f"""You are an expert insurance claim data extractor. Extract information from this claim document.

**DOCUMENT TEXT:**
{extracted_text[:3000]}

**CRITICAL INSTRUCTIONS:**
1. Return ONLY a valid JSON object
2. NO markdown formatting (no ```json or ```)
3. NO explanations before or after the JSON
4. If a field is not found, use null (not "null" or "N/A")
5. For numbers, use actual numbers (12000, not "12000" or "$12,000")
6. For incident_hour, extract just the hour number (14 from "14:30" or "2:30 PM")

**REQUIRED JSON STRUCTURE:**
{{
  "total_claim_amount": 12000,
  "policy_annual_premium": 800,
  "incident_hour": 14,
  "incident_severity": "Major Damage",
  "incident_type": "Multi-vehicle Collision",
  "witnesses": 1,
  "police_report_available": "YES",
  "bodily_injuries": 1,
  "vehicle_claim": 9000,
  "property_claim": 2000,
  "injury_claim": 1000,
  "policy_state": "CA",
  "state": "CA",
  "collision_type": "Side Collision",
  "authorities_contacted": "Police",
  "auto_make": "Honda",
  "months_as_customer": 60,
  "age": 40,
  "policy_bind_date": "2024-03-15",
  "incident_date": "2025-02-08",
  "auto_model": "Accord",
  "auto_year": 2020,
  "insured_hobbies": "Reading",
  "hospital_distance_km": 5,
  "agent_previously_flagged": "NO"
}}

Extract from the document above. Return ONLY the JSON, nothing else."""

        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            max_tokens=2000
        )
        response_text = response.choices[0].message.content.strip()
        response_text = re.sub(r'^```json\s*', '', response_text)
        response_text = re.sub(r'^```\s*', '', response_text)
        response_text = re.sub(r'\s*```$', '', response_text)
        response_text = response_text.strip()
        try:
            extracted_data = json.loads(response_text)
        except json.JSONDecodeError:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                extracted_data = json.loads(json_match.group(0))
            else:
                return None, f"Could not parse JSON. Raw: {response_text[:200]}"
        return extracted_data, None
    except Exception as e:
        return None, f"Error parsing with AI: {str(e)}"


def apply_safe_defaults(data):
    """Apply safe default values for optional fields (exact Pro logic)."""
    defaults = {
        'months_as_customer': 60, 'age': 40, 'policy_deductable': 500, 'umbrella_limit': 0,
        'insured_sex': 'MALE', 'insured_education_level': 'High School', 'insured_occupation': 'Other',
        'insured_hobbies': 'Other', 'insured_relationship': 'husband', 'capital_gains': 0, 'capital_loss': 0,
        'policy_csl': '100/300', 'policy_bind_date': (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
        'insured_zip': '00000', 'incident_date': datetime.now().strftime('%Y-%m-%d'),
        'incident_location': 'Unknown', 'incident_city': 'Unknown', 'number_of_vehicles_involved': 1,
        'property_damage': 'NO', 'auto_model': 'Sedan', 'auto_year': 2018, 'luxury_vehicle': False,
        'total_policy_value': 25000, 'days_since_policy_start': 365, 'hospital_distance_km': 5,
        'agent_previously_flagged': 'NO', 'claim_description': 'Standard claim'
    }
    for key, default_value in defaults.items():
        if key not in data or data[key] is None or data[key] == '':
            data[key] = default_value
    return data


def show_uploaded_document(uploaded_file):
    """Display the uploaded document so the user sees the photo/page in the UI."""
    try:
        uploaded_file.seek(0)
        file_type = uploaded_file.type
        if 'image' in file_type:
            img = Image.open(uploaded_file)
            st.image(img, use_container_width=True, caption="📄 Uploaded document")
        elif 'pdf' in file_type:
            with pdfplumber.open(uploaded_file) as pdf:
                page = pdf.pages[0]
                img = page.to_image(resolution=150)
                pil_img = img.original
                st.image(pil_img, use_container_width=True, caption="📄 First page of uploaded PDF")
    except Exception as e:
        st.warning(f"Could not display preview: {e}")

# ============================================================================
# PREDICTION (full from test.py: hybrid + red flags)
# ============================================================================

def make_prediction(input_data, artifacts):
    try:
        df = pd.DataFrame([input_data])
        df['claim_to_premium_ratio'] = df['total_claim_amount'] / (df['policy_annual_premium'] + 1)
        h = df['incident_hour_of_the_day'].iloc[0]
        df['is_night_incident'] = 1 if (h >= 22 or h <= 5) else 0
        df['has_witnesses'] = df['witnesses']
        df['has_police_report'] = df['police_report_available']
        df['incident_state'] = df['policy_state']

        red_flags = []
        if df['witnesses'].iloc[0] == 0: red_flags.append("No Witnesses")
        if df['police_report_available'].iloc[0] == 0: red_flags.append("No Police Report")
        if df['is_night_incident'].iloc[0] == 1: red_flags.append("Night Incident (10PM-5AM)")
        if df['claim_to_premium_ratio'].iloc[0] > 3: red_flags.append(f"High Claim Ratio ({df['claim_to_premium_ratio'].iloc[0]:.1f}x)")
        if df['incident_severity'].iloc[0] == 'Total Loss': red_flags.append("Severity: Total Loss")
        if df['days_to_expiry'].iloc[0] < 30: red_flags.append("Policy Expiring Soon")

        if df['incident_type'].iloc[0] in ['Single Vehicle Collision', 'Parked Car']:
            red_flags.append(f"High Risk Incident Type: {df['incident_type'].iloc[0]}")
        if df['collision_type'].iloc[0] == 'Rear Collision':
            red_flags.append("High Risk Collision: Rear-End")
        if df['bodily_injuries'].iloc[0] > 0 and df['incident_severity'].iloc[0] == 'Minor Damage':
            red_flags.append("⚠️ SUSPICIOUS: Injury reported in Minor Damage accident")
        elif df['bodily_injuries'].iloc[0] >= 3:
            red_flags.append(f"High Injury Count ({df['bodily_injuries'].iloc[0]} people)")

        red_flag_count = len(red_flags)
        df['red_flag_count'] = red_flag_count
        df['policy_age_days'] = 180

        for col, enc in artifacts['encoders'].items():
            if col in df.columns:
                try:
                    val = str(df[col].iloc[0])
                    df[col] = enc.transform([val])[0] if val in enc.classes_ else enc.transform([enc.classes_[0]])[0]
                except: df[col] = 0

        df_final = pd.DataFrame(0, index=[0], columns=artifacts['model_columns'])
        for c in artifacts['model_columns']:
            if c in df.columns: df_final[c] = df[c]

        input_scaled = artifacts['scaler'].transform(df_final)
        base_prob = artifacts['model'].predict_proba(input_scaled)[0][1]

        final_prob = base_prob
        boost_msg = "None"
        if red_flag_count >= 4:
            final_prob = max(base_prob, 0.88)
            boost_msg = "⚠️ MAX RISK OVERRIDE (4+ Flags)"
        elif red_flag_count >= 3:
            final_prob = min(base_prob + 0.35, 0.92)
            boost_msg = "⚠️ Hybrid Boost (+35%)"

        is_fraud = final_prob >= artifacts['optimal_threshold']
        return {
            'base_prob': base_prob, 'final_prob': final_prob, 'is_fraud': is_fraud,
            'threshold': artifacts['optimal_threshold'], 'input_df': df_final,
            'red_flags': red_flags, 'boost_msg': boost_msg
        }
    except Exception as e:
        st.error(f"Prediction Error: {e}")
        return None

# ============================================================================
# MAIN APP (test.py UI + document upload with visible preview + OCR)
# ============================================================================

def main():
    apply_custom_css()
    artifacts = load_model_artifacts()
    if not artifacts:
        st.error("❌ Could not load model artifacts. Run model_trainer.py and ensure models/ exists.")
        st.stop()

    with st.sidebar:
        st.markdown("<br>", unsafe_allow_html=True)
        st.image("https://cdn-icons-png.flaticon.com/512/2666/2666505.png", width=70)
        st.title("⚙️ Settings")
        st.markdown("<br>", unsafe_allow_html=True)
        groq_key = st.text_input("🔑 Groq API Key", type="password", placeholder="gsk_...")
        st.info("💡 Enable AI-powered forensic analysis")
        st.markdown("---")
        input_method = st.radio("📥 Input Method", ["Manual Entry", "Upload Document (PDF or Image)"])
        if HAS_OCR:
            st.caption("✅ OCR enabled (PDF + image)")
        else:
            st.caption("⚠️ Install pytesseract & PIL for image OCR")
        st.markdown("---")
        st.caption("ClaimWatch AI v7.0 + OCR | test3.py")

    st.markdown('<h1 class="main-header">🛡️ ClaimWatch AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Next-Gen Fraud Detection | Premium UI + OCR & Document Preview</p>', unsafe_allow_html=True)

    if 'data' not in st.session_state:
        st.session_state.data = {}

    def get_value(key, default):
        return st.session_state.data.get(key, default)

    groq_key = st.sidebar.text_input("Groq API Key (optional)", value=GROQ_API_KEY or "", type="password", help="Paste for AI extraction from documents")

    # --- DOCUMENT UPLOAD: show image first (visible in UI), then OCR + AI parse ---
    if input_method == "Upload Document (PDF or Image)":
        f = st.file_uploader("📄 Upload Claim Document (PDF, JPG, PNG)", type=['pdf', 'jpg', 'jpeg', 'png'])
        if f:
            # 1) Show uploaded document first so the image is visible in the UI
            st.markdown("### 📷 Uploaded Document")
            show_uploaded_document(f)
            st.markdown("---")
            # 2) Extract text (OCR) then AI parse
            st.markdown("#### 📋 Extraction (OCR + AI)")
            with st.spinner("🔍 Extracting data with AI..."):
                text, err = extract_text_from_document(f)
                if err:
                    st.warning(err)
                elif text:
                    api_key = (groq_key or GROQ_API_KEY or "").strip()
                    if api_key.startswith("gsk_"):
                        parsed_data, parse_error = smart_parse_claim_data(text)
                        if parse_error:
                            st.error(parse_error)
                        else:
                            parsed_data = apply_safe_defaults(parsed_data)
                            # Map Pro keys to test3 form keys
                            st.session_state.data['claim_amount'] = parsed_data.get('total_claim_amount')
                            st.session_state.data['policy_annual_premium'] = parsed_data.get('policy_annual_premium')
                            st.session_state.data['incident_hour'] = parsed_data.get('incident_hour')
                            st.session_state.data['incident_severity'] = parsed_data.get('incident_severity')
                            st.session_state.data['incident_type'] = parsed_data.get('incident_type')
                            st.session_state.data['witnesses'] = parsed_data.get('witnesses')
                            st.session_state.data['police_report_available'] = parsed_data.get('police_report_available')
                            st.session_state.data['bodily_injuries'] = parsed_data.get('bodily_injuries')
                            st.session_state.data['collision_type'] = parsed_data.get('collision_type')
                            st.session_state.data['policy_state'] = parsed_data.get('policy_state')
                            st.session_state.data['state'] = parsed_data.get('state')
                            st.session_state.data['auto_make'] = parsed_data.get('auto_make')
                            st.session_state.data['insured_hobbies'] = parsed_data.get('insured_hobbies')
                            st.success("✅ Document processed successfully!")
                            st.info(f"📊 Extracted {sum(1 for v in st.session_state.data.values() if v is not None)} fields")
                            with st.expander("🔍 View Extracted Data"):
                                st.json({k: v for k, v in st.session_state.data.items() if v is not None})
                    else:
                        st.warning("Paste Groq API key in sidebar for AI extraction. Using basic keyword extraction.")
                        # Fallback: simple keyword extraction
                        text_lower = text.lower()
                        if re.findall(r'\$?([\d,]+(?:\.\d{2})?)', text_lower):
                            amts = [float(m.replace(',', '')) for m in re.findall(r'\$?([\d,]+(?:\.\d{2})?)', text_lower) if m.replace(',', '').replace('.', '').isdigit()]
                            if amts: st.session_state.data['claim_amount'] = max(amts)
                        if 'total loss' in text_lower: st.session_state.data['incident_severity'] = 'Total Loss'
                        if 'no witness' in text_lower: st.session_state.data['witnesses'] = 0
                        if 'no police' in text_lower: st.session_state.data['police_report_available'] = 'NO'
                        st.success("✅ Basic extraction done. Paste API key for full AI extraction.")
                else:
                    st.info("No text extracted. Enter data manually below.")
            st.markdown("---")

    # --- PREMIUM INPUT DASHBOARD (from test.py), pre-fill from session_state.data ---
    st.markdown("<br>", unsafe_allow_html=True)
    with st.container():
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            st.markdown("### 💰 Financial Data")
            amt = st.number_input("Claim Amount ($)", value=float(get_value('claim_amount', 65000.0)), step=1000.0)
            prem = st.number_input("Annual Premium ($)", value=float(get_value('policy_annual_premium', 1200.0)), step=100.0)
        with c2:
            st.markdown("### ⚠️ Incident Details")
            hour = st.slider("Hour of Day (0-23)", 0, 23, int(get_value('incident_hour', 23)))
            _wit = get_value('witnesses', 1)
            wit = st.selectbox("Witnesses Present?", [1, 0], index=0 if _wit == 1 else 1, help="0 = No Witnesses (⚠️ Risk Factor)")
            _pol = str(get_value('police_report_available', 'NO')).upper()
            pol = st.selectbox("Police Report Filed?", [1, 0], index=0 if _pol == 'YES' else 1, help="0 = No Report (⚠️ Risk Factor)")
        with c3:
            st.markdown("### 📋 Additional Info")
            sev_opts = ["Total Loss", "Major Damage", "Minor Damage"]
            _sev = get_value('incident_severity', "Major Damage")
            sev_idx = sev_opts.index(_sev) if _sev in sev_opts else 1
            sev = st.selectbox("Incident Severity", sev_opts, index=sev_idx)
            hobbies = st.selectbox("Insured Hobby", ["camping", "reading", "chess", "skydiving"], index=3)
            days = st.number_input("Days to Policy Expiry", value=int(get_value('days_to_expiry', 45)))
            coll_opts = ["Front Collision", "Rear Collision", "Side Collision", "Unknown"]
            _coll = get_value('collision_type', "Front Collision")
            coll_idx = coll_opts.index(_coll) if _coll in coll_opts else 0
            collision = st.selectbox("Collision Type", coll_opts, index=coll_idx)
            injuries = st.number_input("Bodily Injuries", min_value=0, max_value=10, value=int(get_value('bodily_injuries', 0)))
            inc_opts = ["Multi-vehicle Collision", "Single Vehicle Collision", "Parked Car", "Vehicle Theft"]
            _inc = get_value('incident_type', "Multi-vehicle Collision")
            inc_idx = inc_opts.index(_inc) if _inc in inc_opts else 0
            inc_type = st.selectbox("Incident Type", inc_opts, index=inc_idx)
            auto_make = st.text_input("Vehicle Make (e.g. Toyota)", value=str(get_value('auto_make', 'Saab')) or 'Saab')
        state = str(get_value('policy_state', "OH")) or "OH"
        st.markdown("<br><br>", unsafe_allow_html=True)
        btn = st.button("🚀 ANALYZE CLAIM RISK")

    if btn:
        inputs = {
            'total_claim_amount': amt, 'policy_annual_premium': prem, 'incident_hour_of_the_day': hour,
            'witnesses': wit, 'police_report_available': pol, 'incident_severity': sev,
            'insured_hobbies': hobbies, 'bodily_injuries': injuries, 'collision_type': collision,
            'policy_state': state, 'days_to_expiry': days,
            'incident_type': inc_type, 'auto_make': (auto_make or 'Saab'), 'policy_deductable': 500, 'umbrella_limit': 0, 'capital-gains': 0
        }
        res = make_prediction(inputs, artifacts)

        if res:
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""<div class="metric-container"><div class="metric-label">🎯 Risk Score</div><div class="metric-value">{res['final_prob']:.1%}</div></div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""<div class="metric-container"><div class="metric-label">🤖 Base Model</div><div class="metric-value">{res['base_prob']:.1%}</div></div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""<div class="metric-container"><div class="metric-label">🚩 Red Flags</div><div class="metric-value">{len(res['red_flags'])}</div></div>""", unsafe_allow_html=True)
            with m4:
                ratio = amt / (prem + 1)
                st.markdown(f"""<div class="metric-container"><div class="metric-label">📊 Claim Ratio</div><div class="metric-value">{ratio:.1f}x</div></div>""", unsafe_allow_html=True)
            st.markdown("<br><br>", unsafe_allow_html=True)

            if res['is_fraud']:
                st.markdown("""<div class="fraud-card"><h2>🚨 HIGH RISK DETECTED</h2><p>Multiple fraud indicators triggered. This claim requires immediate manual investigation and senior review before processing.</p></div>""", unsafe_allow_html=True)
            else:
                st.markdown("""<div class="legit-card"><h2>✅ LEGITIMATE CLAIM</h2><p>No significant anomalies detected. This claim has passed automated screening and is recommended for standard processing workflow.</p></div>""", unsafe_allow_html=True)
            st.markdown("<br><br>", unsafe_allow_html=True)

            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.subheader("🧮 Transparent Scoring Logic")
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta", value=res['final_prob'] * 100,
                    delta={'reference': res['threshold'] * 100, 'increasing': {'color': "#ee0979"}, 'decreasing': {'color': "#11998e"}},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Fraud Probability Score", 'font': {'size': 20, 'color': '#9fa8da'}},
                    number={'suffix': "%", 'font': {'size': 48}},
                    gauge={
                        'axis': {'range': [None, 100]}, 'bar': {'color': "#667eea"}, 'bgcolor': "rgba(26, 31, 58, 0.3)",
                        'borderwidth': 3, 'bordercolor': "rgba(103, 126, 234, 0.2)",
                        'threshold': {'line': {'color': "#ee0979", 'width': 5}, 'thickness': 0.8, 'value': res['threshold']*100},
                        'steps': [{'range': [0, res['threshold']*100], 'color': "rgba(56, 239, 125, 0.15)"}, {'range': [res['threshold']*100, 100], 'color': "rgba(238, 9, 121, 0.15)"}]
                    }
                ))
                fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': '#e8eaf6'})
                st.plotly_chart(fig_gauge, use_container_width=True)
                st.markdown(f"""
                <div class="receipt-card">
                    <div class="receipt-row"><span>🤖 XGBoost Base Score</span><span>{res['base_prob']:.1%}</span></div>
                    <div class="receipt-row"><span>🚩 Red Flags Detected</span><span>{len(res['red_flags'])}</span></div>
                    <div class="receipt-row"><span>⚡ Hybrid Override Applied</span><span>{res['boost_msg']}</span></div>
                    <div class="receipt-row"><span>🎯 Detection Threshold</span><span>{res['threshold']:.1%}</span></div>
                    <div class="receipt-total"><span>FINAL RISK SCORE</span><span>{res['final_prob']:.1%}</span></div>
                </div>
                """, unsafe_allow_html=True)

            with col_b:
                st.subheader("📊 Feature Importance Analysis")
                imp = artifacts['feature_importance']
                top = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:6]
                fig_bar = go.Figure(go.Bar(
                    x=[x[1] for x in top], y=[x[0] for x in top], orientation='h',
                    marker=dict(color=[x[1] for x in top], colorscale=[[0, '#667eea'], [1, '#764ba2']], line=dict(color='rgba(103, 126, 234, 0.3)', width=2)),
                    text=[f"{x[1]:.3f}" for x in top], textposition='auto'
                ))
                fig_bar.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': '#e8eaf6'})
                st.plotly_chart(fig_bar, use_container_width=True)
                if res['red_flags']:
                    st.markdown("### 🚩 Active Risk Indicators")
                    for idx, flag in enumerate(res['red_flags'], 1):
                        st.markdown(f"**{idx}.** {flag}")
                else:
                    st.success("No critical red flags detected in this claim.")

            st.markdown("<br>"); st.markdown("---"); st.subheader("🤖 AI Forensic Analysis")
            if groq_key and groq_key.strip().startswith("gsk_"):
                with st.spinner("🔍 Analyzing claim patterns with AI..."):
                    try:
                        client = Groq(api_key=groq_key.strip())
                        prompt = f"""You are a senior insurance fraud investigator with 20 years of experience.
CLAIM DETAILS: Claim Amount: ${amt:,.2f}; Risk Score: {res['final_prob']:.1%}; Verdict: {'FRAUDULENT' if res['is_fraud'] else 'LEGITIMATE'}; Base Model: {res['base_prob']:.1%}; Red Flags: {', '.join(res['red_flags']) if res['red_flags'] else 'None'}.
Provide a professional, concise analysis (2-3 sentences): why this claim received its risk score, key factors, and recommendation for next steps. Be direct and use industry terminology."""
                        chat = client.chat.completions.create(messages=[{"role": "user", "content": prompt}], model="llama-3.3-70b-versatile", temperature=0.7, max_tokens=250)
                        st.success(chat.choices[0].message.content)
                    except Exception as e:
                        st.error(f"❌ AI Analysis Failed: {e}")
            else:
                st.warning("⚠️ Configure your Groq API key in the sidebar to enable AI-powered forensic analysis.")
            st.markdown("<br>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
