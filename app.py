import base64
import os
from pathlib import Path

import streamlit as st
import joblib
import numpy as np
import pandas as pd


# ================================================================
# 0. SETTINGS  <-- CHANGE THESE
# ================================================================

# ---- Image links ----
# Each one can be either:
#   - a web link,        e.g. "https://example.com/city.jpg"
#   - a file next to app.py, e.g. "house-image.png" or "images/house.png"
#   - "" (empty) to use the built-in fallback (soft gradient / house emoji)
BACKGROUND_IMAGE = "https://homesight.org/wp-content/uploads/2024/08/Trends-in-Housing-Market-Forecasting-and-Predictions-2.png"
HOUSE_IMAGE = "house-image-cropped.png"   # house-image.png with its empty margins trimmed off

# ---- House picture size ----
HOUSE_SIZE = 1.35      # 1.0 = normal, 1.35 = about the height of the card, bigger = larger (grows to the left and up/down)
HOUSE_DOWN = 4.5       # how far down the house sits (in rem); bigger = lower

# ---- About the model (copy from the last run of priceprediction.ipynb) ----
MODEL_NAME = "Random Forest Regressor"
CONFIDENCE = 82.3      # Test R² (%) of the saved model

# ---- About the app / developer ----
APP_INFO = {
    "developer": "Lochan Rai",                        # <-- put your name here
    "project": "Capstone Project IIT ROORKEE",
}


# --------------------------------
# 1. Load Model, Scaler, Encoder and Feature Columns
# --------------------------------

# Look for the .pkl and .csv files next to app.py, wherever streamlit is started from
os.chdir(Path(__file__).parent)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")


# --------------------------------
# 2. Load City Data (for the city list and its latitude/longitude)
# --------------------------------

df = pd.read_csv("House Price.csv")
# Same fix as the notebook: the two columns are swapped in the file
df = df.rename(columns={"LONGITUDE": "LATITUDE", "LATITUDE": "LONGITUDE"})
df["Location"] = df["ADDRESS"].apply(lambda x: x.split(",")[-1])

# Typical (median) latitude and longitude of every city
city_coordinates = df.groupby("Location")[["LATITUDE", "LONGITUDE"]].median()

# Cities the model knows: one "Location_<city>" column each, plus the first city
# alphabetically, which get_dummies(drop_first=True) dropped
known_cities = [col.replace("Location_", "") for col in feature_columns if col.startswith("Location_")]
baseline_city = sorted(city_coordinates.index)[0]
cities = sorted(set(known_cities) | {baseline_city})


# --------------------------------
# 3. Page Style (colours, background, card, price box, info section)
# --------------------------------

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")


@st.cache_data
def image_source(image):
    """Turn a web link or a local file into something CSS/HTML can show (cached, so it is read once)."""
    if image.startswith("http"):
        return image
    path = Path(__file__).parent / image
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


if BACKGROUND_IMAGE:
    # White overlay keeps the text readable on top of the photo
    background_css = (
        "background: linear-gradient(rgba(240,246,252,0.78), rgba(240,246,252,0.78)), "
        f"url('{image_source(BACKGROUND_IMAGE)}') center / cover fixed;"
    )
else:
    background_css = "background: linear-gradient(180deg, #e6f0fa 0%, #f7fafd 60%, #e3edf7 100%);"

st.markdown(
    f"""
    <style>
    .stApp {{ {background_css} }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ max-width: 1150px; padding-top: 2.5rem; }}

    /* Big two-colour title */
    .hero-title {{ font-size: 3.2rem; font-weight: 800; color: #1f3b63; line-height: 1.15; text-align: center; }}
    .hero-sub   {{ font-size: 2.3rem; font-weight: 700; color: #4caf7d; line-height: 1.2;
                   margin-bottom: 1.8rem; text-align: center; }}

    /* House picture: pushed down and to the right so it overlaps the card's lower-left corner */
    [data-testid="stColumn"] {{ overflow: visible; }}
    .st-key-house_wrap {{
        position: relative; z-index: 10;      /* draw it ON TOP of the card */
        transform: translateX(5rem) scale({HOUSE_SIZE});   /* slide it right over the card's edge, then enlarge */
        transform-origin: right center;       /* grow to the left, so it never covers the input boxes */
        margin-top: {HOUSE_DOWN}rem;          /* move it down towards the card's bottom */
        pointer-events: none;                 /* clicks pass through to the card */
    }}
    .house-box img {{ width: 100%; filter: drop-shadow(0 14px 18px rgba(31,59,99,0.25)); }}
    .house-emoji {{ font-size: 10rem; line-height: 1; text-align: center; }}

    /* White "House Details" card (extra left padding leaves room for the house) */
    .st-key-details_card {{
        background: rgba(255,255,255,0.95); border-radius: 18px;
        padding: 1.4rem 1.5rem 1.2rem 8rem; border: 1px solid #e3ebf3;
        box-shadow: 0 12px 34px rgba(31,59,99,0.15);
    }}
    .card-title {{ font-size: 1.15rem; font-weight: 700; color: #1f3b63; }}

    /* Green Predict button */
    .stButton > button {{
        background: #4caf7d; color: white; border: none; border-radius: 10px;
        font-weight: 700; height: 2.8rem;
    }}
    .stButton > button:hover {{ background: #3d9a6b; color: white; }}

    /* Green "Predicted Price" box */
    .price-pill {{
        background: #e3f5ea; border: 1px solid #b6e2c8; color: #1f6b45;
        border-radius: 12px; padding: 0.9rem 1rem; margin-top: 0.8rem;
        text-align: center; font-size: 1.4rem; font-weight: 700;
    }}
    .price-note {{ text-align: center; color: #5a6b80; font-size: 0.85rem; margin-top: 0.4rem; }}

    /* Info section at the bottom */
    .section-title {{ font-size: 1.6rem; font-weight: 800; color: #1f3b63; margin: 3.5rem 0 1rem 0; }}
    .stat-tile {{
        background: rgba(255,255,255,0.93); border-radius: 14px; padding: 1rem 1.1rem;
        border: 1px solid #e3ebf3; box-shadow: 0 6px 18px rgba(31,59,99,0.10); text-align: center;
        height: 12rem;                         /* same size for every tile */
        display: flex; flex-direction: column; justify-content: center;
    }}
    .stat-icon  {{ font-size: 1.8rem; }}
    .stat-label {{ font-size: 0.9rem; color: #5a6b80; margin-top: 0.2rem; }}
    .stat-value {{ font-size: 1.45rem; font-weight: 800; color: #4caf7d; margin: 0.2rem 0; }}
    .stat-note  {{ font-size: 0.85rem; color: #5a6b80; }}
    .stat-note a {{ color: #1f3b63; }}
    .footer {{ text-align: center; color: #5a6b80; font-size: 0.85rem; margin: 2.5rem 0 1rem 0; }}

    /* On phones the columns stack, so undo the overlap */
    @media (max-width: 640px) {{
        .st-key-house_wrap {{ margin: 0; }}
        .st-key-details_card {{ padding-left: 1.5rem; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------
# 4. App Heading
# --------------------------------

st.markdown(
    '<div class="hero-title">House Price Prediction</div>'
    '<div class="hero-sub">using Machine Learning</div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.6], gap="small")

# Left side: house picture (overlaps the card, see .st-key-house_wrap above)
with left:
    with st.container(key="house_wrap"):
        if HOUSE_IMAGE:
            st.markdown(f'<div class="house-box"><img src="{image_source(HOUSE_IMAGE)}"></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="house-emoji">🏡</div>', unsafe_allow_html=True)


# --------------------------------
# 5. Input Features (inside the white card)
# --------------------------------

with right:
    with st.container(key="details_card"):
        st.markdown('<div class="card-title">House Details</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        city = c1.selectbox("Location", cities, index=cities.index("Bangalore"))
        square_ft = c2.number_input("Area (sq ft)", min_value=150.0, max_value=10000.0, value=1000.0, step=50.0)
        bhk = c3.number_input("Bedrooms (BHK)", min_value=1, max_value=10, value=2, step=1)

        c4, c5, c6 = st.columns(3)
        posted_by = c4.selectbox("Posted By", label_encoder.classes_)
        under_construction = c5.selectbox("Under Construction?", ["No", "Yes"])
        rera = c6.selectbox("RERA Approved?", ["No", "Yes"])

        c7, c8, c9 = st.columns(3)
        resale = c7.selectbox("Resale Property?", ["Yes", "No"])


        # --------------------------------
        # 6. Prediction
        # --------------------------------

        if st.button("🔍 Predict House Price", use_container_width=True):

            # Start with a row of zeros that has every column the model was trained on
            data = pd.DataFrame(0.0, index=[0], columns=feature_columns)

            # Fill in the user's inputs
            data["POSTED_BY"] = label_encoder.transform([posted_by])[0]
            data["UNDER_CONSTRUCTION"] = 1 if under_construction == "Yes" else 0
            data["RERA"] = 1 if rera == "Yes" else 0
            data["BHK_NO."] = bhk
            data["SQUARE_FT"] = square_ft
            data["RESALE"] = 1 if resale == "Yes" else 0
            data["LATITUDE"] = city_coordinates.loc[city, "LATITUDE"]
            data["LONGITUDE"] = city_coordinates.loc[city, "LONGITUDE"]
            data["log_SQUARE_FT"] = np.log(square_ft + 1)

            # One-hot city column (the baseline city has no column, so it stays all zeros)
            if "Location_" + city in data.columns:
                data["Location_" + city] = 1

            # Scale input data
            data_scaled = scaler.transform(data)

            # Predict price: the model was trained on log(price + 1),
            # so np.expm1 converts its output back to lakhs
            prediction_log = model.predict(data_scaled)
            price = np.expm1(prediction_log[0])

            if price >= 100:
                price_text = f"₹ {price / 100:.2f} Crore"
            else:
                price_text = f"₹ {price:.2f} Lakh"

            st.markdown(
                f'<div class="price-pill">🏷️ Predicted Price: {price_text}</div>'
                '<div class="price-note">1 Lakh = ₹1,00,000 &nbsp;|&nbsp; 1 Crore = 100 Lakh</div>',
                unsafe_allow_html=True,
            )


# --------------------------------
# 7. About: Model, Confidence and Developer
# --------------------------------

st.markdown('<div class="section-title">📊 About this app</div>', unsafe_allow_html=True)

tiles = [
    ("🤖", "Model used", MODEL_NAME, "Machine Learning model"),
    ("🎯", "Confidence level", f"{CONFIDENCE:.0f}%", "Accuracy on houses the model never saw"),
    ("👤", "Developer", APP_INFO["developer"], APP_INFO["project"]),
]
for col, (icon, label, value, note) in zip(st.columns(3), tiles):
    col.markdown(
        f'<div class="stat-tile"><div class="stat-icon">{icon}</div>'
        f'<div class="stat-label">{label}</div><div class="stat-value">{value}</div>'
        f'<div class="stat-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer">⚠️ Estimates are for learning purposes only and are not a professional '
    'property valuation.</div>',
    unsafe_allow_html=True,
)
