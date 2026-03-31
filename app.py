import streamlit as st
import joblib
import numpy as np
import pandas as pd # Sütun eşleme için eklendi

# 1. Page Configuration
st.set_page_config(page_title="NZ Migration Predictor", page_icon="🇳🇿", layout="centered")

# 2. Header Image & Title
st.image("https://www.yeniasya.com.tr/Sites/YeniAsya/Upload/images/Content/2021/07/09/n11111111111111111.jpg", use_container_width=True)

st.markdown("<h1 style='text-align: center; color: #1E3F66;'>🇳🇿 New Zealand Migration Forecast</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center;'>Future Trend Analysis</h3>", unsafe_allow_html=True)
st.divider()

# 3. Load Model and Columns (Senin istediğin yeni isimler)
try:
    model = joblib.load('new_zealand.pkl')
    model_columns = joblib.load('model.pkl') # Sütun listesi
except:
    st.error("Model dosyaları (new_zealand.pkl veya model.pkl) bulunamadı!")
    st.stop()

# 4. Dictionary for Region/Country Mapping
region_mapping = {
    "Africa": 0,
    "Americas": 2,
    "Australia": 5,
    "Asia": 14,
    "Europe": 20,
    "Oceania": 25,
    "Other": 10 
}

citizenship_mapping = {
    "New Zealand Citizen": 1,
    "Australian Citizen": 3,
    "Other Citizen": 5
}

# 5. Input Fields
st.markdown("#### Please select prediction parameters:")

col1, col2, col3 = st.columns(3)

with col1:
    selected_region = st.selectbox("Select Region", list(region_mapping.keys()))
    country_code = region_mapping[selected_region]

with col2:
    selected_cite = st.selectbox("Citizenship Status", list(citizenship_mapping.keys()))
    citizenship_code = citizenship_mapping[selected_cite]

with col3:
    year = st.slider("Forecast Year", 2024, 2035, 2027)

# 6. Prediction Logic
st.markdown("<br>", unsafe_allow_html=True)
if st.button("📈 Run Forecast Analysis", use_container_width=True):
    # Modelin tam olarak eğitildiği sütun sırasında bir DataFrame oluşturuyoruz
    # Bu kısım 'model.pkl' içindeki sütun sırasını baz alır
    input_df = pd.DataFrame([[country_code, citizenship_code, year]], columns=['Country', 'Citizenship', 'Year']) 
    
    # Eğer modelin 3'ten fazla sütunla eğitildiyse, eksik sütunları 0 ile doldurur:
    input_final = input_df.reindex(columns=model_columns, fill_value=0)
    
    # Predict
    prediction = model.predict(input_final)
    
    # Display Result
    st.markdown(f"<h2 style='text-align: center; color: #28A745;'>Predicted Net Migration: {int(prediction[0])} People</h2>", unsafe_allow_html=True)
    st.info(f"Model Accuracy: %77.60 | Target Year: {year}")

# 7. Professional Footer (Zeynep Tekin Signature)
st.divider()
st.markdown("""
<div style='text-align: center;'>
    <p style='font-size: 16px; font-weight: bold; color: #333;'>
        Data Scientist: ZEYNEP TEKİN
    </p>  
    <p style='font-size: 13px; color: #888; letter-spacing: 2px;'>
        2026 | TURKEY
    </p>
</div>
""", unsafe_allow_html=True)