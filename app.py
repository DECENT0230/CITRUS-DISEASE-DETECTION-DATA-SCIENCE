import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
from PIL import Image

# ==============================
# APP CONFIGURATION
# ==============================
st.set_page_config(page_title="Citrus Disease Detection", page_icon="🍊", layout="centered")

st.title("🍊 Citrus Crop Disease Detection System")
st.write("Upload an image of a citrus leaf to detect possible diseases using a trained MobileNetV2 model.")

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("models/citrus_best_model.keras")
    return model

model = load_model()

# Class labels
class_labels = ['Black spot', 'Canker', 'Greening', 'Healthy', 'Melanose']

# ==============================
# IMAGE UPLOAD SECTION
# ==============================
uploaded_file = st.file_uploader("📤 Upload a citrus leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='🖼 Uploaded Leaf Image', use_container_width=True)

    if st.button("🔍 Detect Disease"):
        # Preprocess the image
        img = image.resize((224, 224))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # Make prediction
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        confidence = np.max(predictions)

        st.success(f"✅ Prediction: **{class_labels[predicted_class]}**")
        st.info(f"📊 Confidence: {confidence * 100:.2f}%")

        # Display confidence per class
        st.write("### Class Probabilities:")
        for label, prob in zip(class_labels, predictions[0]):
            st.write(f"- {label}: {prob * 100:.2f}%")

st.markdown("---")
st.caption("Developed using TensorFlow & Streamlit | Powered by MobileNetV2")
