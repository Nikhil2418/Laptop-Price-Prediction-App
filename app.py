# app.py — Streamlit UI for Laptop Price Prediction
# Expects two files next to this script:
#   - pipe.pkl : FITTED scikit-learn Pipeline (preprocess + model)
#   - df.pkl   : DataFrame used during training (for dropdown options)
#
# Columns used by the model (must match training exactly):
# ["Company","TypeName","RAM (GB)","Weight (kg)","Touchscreen","Ips",
#  "ppi","Cpu brand","HDD","SSD","Gpu brand","os"]

import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.utils.validation import check_is_fitted

# -------------------------------------------------------
# (optional during development) clear Streamlit caches
# st.cache_resource.clear(); st.cache_data.clear()
# -------------------------------------------------------

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="wide")

# ---------- Global Styles (purely visual) ----------
st.markdown(
    """
    <style>
      /* Page background + typography */
      .stApp {
        background: radial-gradient(1200px 600px at 20% -10%, rgba(59,130,246,0.10), transparent 60%),
                    radial-gradient(1200px 600px at 100% 0%, rgba(16,185,129,0.10), transparent 60%),
                    linear-gradient(to bottom, #0b1020 0%, #0b1020 60px, transparent 60px);
      }
      h1, h2, h3, h4 { letter-spacing: 0.2px; }
      .hero {
        padding: 14px 18px;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.08);
        background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02));
      }
      .subtle {
        color: #a7b0c0;
        font-size: 0.95rem;
      }
      .pill {
        display: inline-flex;
        align-items: center;
        gap: .4rem;
        font-size: .80rem;
        padding: .25rem .6rem;
        border-radius: 9999px;
        border: 1px solid rgba(255,255,255,0.10);
        background: rgba(255,255,255,0.04);
      }
      .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.15), transparent);
        margin: 6px 0 18px 0;
      }
      /* Card-like containers */
      .card {
        padding: 14px 16px;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.10);
        background: rgba(255,255,255,0.03);
      }
      /* Make expander header bolder */
      .streamlit-expanderHeader { font-weight: 600; }
      /* Buttons */
      .stButton>button {
        border-radius: 10px !important;
        padding: .6rem 1rem !important;
        font-weight: 600 !important;
      }
      /* Dataframe corners */
      .dataframe { border-radius: 10px !important; overflow: hidden !important; }
      /* Sidebar tweaks */
      section[data-testid="stSidebar"] .sidebar-title {
        font-weight: 700; font-size: 1rem; margin-top: 12px;
      }
      .rate-note {
        font-size: .85rem; color: #cbd5e1; margin-top: 6px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header / Hero ----------
st.markdown(
    """
    <div class="hero">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div>
          <h1 style="margin-bottom:6px;">💻 Laptop Price Predictor</h1>
          <div class="subtle">
            Predict a fair market price based on your configuration. Trained with scikit-learn Pipeline.
          </div>
        </div>
        <div>
          <span class="pill">⚙️ scikit-learn Pipeline</span>
          <span class="pill">🧮 Feature-safe inputs</span>
          <span class="pill">📊 Live, single-row inference</span>
        </div>
      </div>
      <div class="divider"></div>
      <div class="subtle">
        Tip: Start with a common 15.6” 1920×1080 display and 8–16 GB RAM, then tweak storage and CPU/GPU.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---- Load artifacts ----
def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

pipe = _load_pickle("pipe.pkl")
df   = _load_pickle("df.pkl")

# Fail fast if the wrong file (unfitted) was saved
try:
    check_is_fitted(pipe)
except Exception as e:
    st.error("Loaded model is not fitted. Re-export GridSearchCV's best_estimator_.")
    st.exception(e)
    st.stop()

# Feature order expected by the pipeline
FEATURE_COLS = list(getattr(pipe, "feature_names_in_", [])) or [
    "Company","TypeName","RAM (GB)","Weight (kg)","Touchscreen","Ips",
    "ppi","Cpu brand","HDD","SSD","Gpu brand","os"
]

# Helper DF limited to known features (for UI options/ranges)
df_feat = df[[c for c in FEATURE_COLS if c in df.columns]].copy()

def _uniq(col):
    if col not in df_feat: return []
    return sorted([str(x) for x in df_feat[col].dropna().unique()])

def _num_opts(col, fallback):
    if col in df_feat and pd.api.types.is_numeric_dtype(df_feat[col]):
        return float(df_feat[col].min()), float(df_feat[col].max()), float(df_feat[col].median())
    return fallback

# ---------- Sidebar (pure info/help) ----------
with st.sidebar:
    st.markdown("### 💡 Quick Guide")
    st.write(
        "- Fill in specs with values **seen during training** (dropdowns use training data).\n"
        "- **Touchscreen** and **Ips** must mirror training booleans using Yes/No.\n"
        "- **PPI** is auto-computed from **Screen Size** and **Resolution**.\n"
        "- Click **Predict Price** to get **₹ INR** and **€ EUR** estimates."
    )
    st.markdown("<div class='sidebar-title'>Artifacts</div>", unsafe_allow_html=True)
    st.caption("• pipe.pkl (fitted)  \n• df.pkl (training DataFrame)")
    st.markdown("<div class='sidebar-title'>Notes</div>", unsafe_allow_html=True)
    st.write("The UI shows only; the model logic and predictions remain unchanged.")
    st.markdown(
        "<div class='rate-note'>Currency: uses a static example rate (1 EUR ≈ 90 INR) for display only.</div>",
        unsafe_allow_html=True,
    )

# ---------- Tabs to keep UI tidy (no logic changes) ----------
tab_inputs, tab_about, tab_help = st.tabs(["🔧 Configure Laptop", "ℹ️ About Model", "❓ How to Use"])

with tab_inputs:
    st.markdown("#### Choose Your Configuration")
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    # ---- UI controls (unchanged logic) ----
    c1, c2, c3 = st.columns(3)
    with c1:
        company = st.selectbox("Company", _uniq("Company"), help="Manufacturer / brand as seen during training.")
    with c2:
        typename = st.selectbox("TypeName", _uniq("TypeName"), help="Form factor / category from training data.")
    with c3:
        ram_vals = sorted(pd.to_numeric(df_feat.get("RAM (GB)", pd.Series([8])), errors="coerce")
                          .dropna().astype(int).unique().tolist()) or [4, 8, 16, 32]
        ram = st.selectbox("RAM (GB)", ram_vals, index=ram_vals.index(8) if 8 in ram_vals else 0,
                           help="Pick a RAM size (GB).")

    c4, c5, c6 = st.columns(3)
    with c4:
        w_min, w_max, w_def = _num_opts("Weight (kg)", (0.8, 4.5, 1.8))
        weight = st.number_input(
            "Weight (kg)",
            min_value=w_min, max_value=w_max, value=w_def, step=0.1, format="%.2f",
            help="Enter weight in kilograms."
        )
    with c5:
        touchscreen_lbl = st.selectbox("Touchscreen", ["No", "Yes"], help="Does the screen support touch?")
    with c6:
        ips_lbl = st.selectbox("Ips", ["No", "Yes"], help="Is it an IPS panel?")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### Display & Processor")
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    c7, c8, c9 = st.columns(3)
    with c7:
        screen_size = st.number_input(
            "Screen Size (in Inches)", min_value=10.0, max_value=20.0, value=15.6, step=0.1,
            help="Diagonal size in inches (affects PPI calculation)."
        )
    with c8:
        resolution = st.selectbox(
            "Screen Resolution",
            ['1920x1080','1366x768','1600x900','3840x2160','3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'],
            help="Use WIDTHxHEIGHT format (e.g., 1920x1080)."
        )
    with c9:
        cpu = st.selectbox("Cpu brand", _uniq("Cpu brand"), help="High-level CPU family extracted during preprocessing.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### Storage & Graphics")
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    c10, c11 = st.columns(2)
    with c10:
        hdd_vals = sorted(pd.to_numeric(df_feat.get("HDD", pd.Series([0,128,256,500,1000])),
                                        errors="coerce").dropna().astype(int).unique().tolist() or
                          [0, 128, 256, 500, 1000])
        hdd = st.selectbox("HDD", hdd_vals, help="Hard disk capacity in GB.")
    with c11:
        ssd_vals = sorted(pd.to_numeric(df_feat.get("SSD", pd.Series([0,128,256,512,1000])),
                                        errors="coerce").dropna().astype(int).unique().tolist() or
                          [0, 128, 256, 512, 1000])
        ssd = st.selectbox("SSD", ssd_vals, help="Solid-state drive capacity in GB.")

    gpu = st.selectbox("Gpu brand", _uniq("Gpu brand"), help="GPU vendor group detected in training.")
    os_ = st.selectbox("os", _uniq("os"), help="Operating system family.")

    st.markdown("</div>", unsafe_allow_html=True)

    # ---- Predict (same control & logic) ----
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    predict_col, info_col = st.columns([1, 2])
    with predict_col:
        st.markdown("##### Ready?")
        st.write("Click below to estimate price based on your configuration.")
        clicked = st.button("Predict Price")

    # (Prediction block is unchanged; just moved visually)
    if clicked:
        touchscreen = 1 if touchscreen_lbl == "Yes" else 0
        ips = 1 if ips_lbl == "Yes" else 0

        # Compute PPI from resolution + screen size
        try:
            x_res, y_res = map(int, resolution.split("x"))
            ppi = ((x_res**2 + y_res**2) ** 0.5) / max(screen_size, 1e-6)
        except Exception:
            st.error("Invalid resolution format. Use 'WIDTHxHEIGHT' (e.g., 1920x1080).")
            st.stop()

        row = {
            "Company": company,
            "TypeName": typename,
            "RAM (GB)": int(ram),
            "Weight (kg)": float(weight),
            "Touchscreen": int(touchscreen),
            "Ips": int(ips),
            "ppi": float(ppi),
            "Cpu brand": cpu,
            "HDD": int(hdd),
            "SSD": int(ssd),
            "Gpu brand": gpu,
            "os": os_,
        }

        # Ensure exact order & include any extra expected columns as None
        for col in FEATURE_COLS:
            row.setdefault(col, None)
        X = pd.DataFrame([row], columns=FEATURE_COLS)

        # If you trained on log prices (e.g., np.log or np.log1p), set one of these:
        USE_LOG = False         # True if target = np.log(price)
        USE_LOG1P = False       # True if target = np.log1p(price)

        try:
            y_hat = float(pipe.predict(X)[0])
            if USE_LOG1P:
                price_euro = np.expm1(y_hat)
            elif USE_LOG:
                price_euro = np.exp(y_hat)
            else:
                price_euro = y_hat  # direct price in Euro

            # Convert Euro to Indian Rupees (approximate rate: 1 EUR = 90 INR)
            EURO_TO_INR = 90
            price_inr = price_euro * EURO_TO_INR

            # Fancy results section (visual only)
            r1, r2, r3 = st.columns([1.2, 1, 1])
            with r1:
                st.success(f"Estimated Price")
                st.markdown(
                    f"<h2 style='margin-top:-8px;'>₹{price_inr:,.0f}</h2>"
                    f"<div class='subtle'>Approx. in Euro: €{price_euro:,.0f}</div>",
                    unsafe_allow_html=True,
                )
            with r2:
                st.metric(label="Computed PPI", value=f"{ppi:.0f}")
            with r3:
                st.metric(label="Total Storage (GB)", value=f"{int(hdd) + int(ssd)}")

            with st.expander("🔎 Features sent to the model"):
                st.dataframe(X)

            st.caption("Prices are indicative; your model parameters determine the final estimate.")

        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)

with tab_about:
    st.markdown("#### Model & Data")
    st.markdown(
        """
        - **Pipeline**: Your pre-fitted scikit-learn pipeline (loaded from `pipe.pkl`).
        - **Training Columns**: The UI enforces the exact set expected by the model for safe inference.
        - **Options Source**: Dropdowns use unique values from `df.pkl` to avoid unknown categories.
        - **Target Scale**: If model was trained on log transforms, flip `USE_LOG` / `USE_LOG1P` in code (unchanged by UI).
        """)
    st.markdown("#### Feature Notes")
    st.write(
        "- **PPI** is derived from your chosen **Screen Size** and **Resolution**.\n"
        "- **Touchscreen**/**Ips** are mapped to 0/1 internally (unchanged behavior)."
    )
    st.markdown("#### Currency")
    st.write("A simple fixed conversion (1 EUR ≈ 90 INR) is used for display only.")

with tab_help:
    st.markdown("#### How to Use")
    st.write(
        "1) Select brand, type, RAM, weight, and display settings.\n"
        "2) Choose CPU/GPU, storage, and OS to match training categories.\n"
        "3) Click **Predict Price** to view results in INR and EUR.\n"
        "4) Expand the panel to verify the exact feature row sent to your model."
    )
    st.markdown("#### Troubleshooting")
    st.write(
        "- **Model not fitted**: Ensure you saved `best_estimator_` from GridSearchCV.\n"
        "- **Unknown category**: Use values that exist in the training DataFrame.\n"
        "- **Resolution format**: Use `WIDTHxHEIGHT` like `1920x1080`."
    )

# ---------- Footer ----------
st.markdown(
    """
    <div style="margin-top:28px; display:flex; align-items:center; gap:10px; opacity:0.9;">
      <span class="pill">🧠 ML</span>
      <span class="subtle">This interface only improves visuals; your core prediction logic is unchanged.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
