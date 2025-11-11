import streamlit as st
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ============== PAGE CONFIG ==============
st.set_page_config(page_title="🌿 Plant Disease Detector", page_icon="🌱", layout="centered")

# ============== CUSTOM CSS ==============
st.markdown("""
    <style>
        body {
            background: linear-gradient(120deg, #a8edea, #fed6e3);
            font-family: 'Poppins', sans-serif;
        }
        .main-title {
            text-align: center;
            color: #2e7d32;
            font-size: 48px;
            font-weight: bold;
        }
        .sub-title {
            text-align: center;
            color: #4e342e;
            font-size: 20px;
        }
        .uploaded-img {
            display: block;
            margin: 20px auto;
            border-radius: 20px;
            box-shadow: 0px 0px 15px rgba(0,0,0,0.2);
        }
        .result-box {
            text-align: center;
            background-color: #ffffffb3;
            padding: 15px;
            border-radius: 15px;
            margin-top: 25px;
            font-size: 22px;
            color: #1b5e20;
            font-weight: 600;
        }
    </style>
""", unsafe_allow_html=True)

# ============== APP HEADER ==============
st.markdown("<h1 class='main-title'>🌿 Plant Disease Detection App</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Upload a leaf image to detect its disease</p>", unsafe_allow_html=True)

# ============== FILE UPLOAD ==============
uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True, output_format="JPEG")

    # Load Model (change path if needed)
    model = load_model("model/plant_disease_model.h5")

    # Preprocess
    img = img.resize((128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    preds = model.predict(img_array)
    class_index = np.argmax(preds)
    classes = ["Tomato - Early Blight", "Tomato - Late Blight", "Tomato - Healthy"]  # <-- change for your dataset
    prediction = classes[class_index]

    # Display result
    st.markdown(f"<div class='result-box'>🌱 Prediction: {prediction}</div>", unsafe_allow_html=True)
