import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("Skin Cancer Image Detection (Real vs AI-Generated)")

@st.cache_resource
def load_models():
    try:
        detector = tf.keras.models.load_model('saved_models/cnn_detector.keras')
        generator = tf.keras.models.load_model('saved_models/dcgan_generator.keras')
        return detector, generator
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

detector, generator = load_models()

option = st.sidebar.selectbox("Choose Action", ["Classify Uploaded Image", "Generate Synthetic Image"])

if option == "Classify Uploaded Image":
    st.header("Upload an Image to Analyze")
    uploaded_file = st.file_uploader("Choose a skin lesion image...", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert('RGB').resize((128, 128))
        st.image(img, caption="Uploaded Image", use_container_width=True)
        img_arr = np.array(img, dtype=np.float32)
        img_arr = (img_arr - 127.5) / 127.5
        img_arr = np.expand_dims(img_arr, axis=0)
        
        if detector is not None:
            pred = detector.predict(img_arr)[0][0]
            label = "REAL" if pred >= 0.5 else "AI-GENERATED (FAKE)"
            confidence = pred if pred >= 0.5 else (1.0 - pred)
            st.metric(label=f"Prediction: {label}", value=f"{confidence * 100:.2f}% Confidence")

elif option == "Generate Synthetic Image":
    st.header("AI Image Generator (DCGAN)")
    if st.button("Generate Image"):
        if generator is not None:
            noise = np.random.normal(0, 1, size=(1, 100))
            generated = generator.predict(noise)[0]
            generated = (generated * 127.5 + 127.5).astype(np.uint8)
            img = Image.fromarray(generated)
            st.image(img, caption="Generated Synthetic Image", use_container_width=True)