import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load model
model = load_model("modelnew.h5")

# Label mapping
labels = {
    0: "CardBoard",
    1: "Glass",
    2: "Metal",
    3: "Paper",
    4: "Plastic",
    5: "Trash"
}

# Preprocessing function
def preprocess_image(img: Image.Image):
    img = img.resize((300, 300))
    img_array = np.array(img, dtype="uint8") / 255.0
    return np.expand_dims(img_array, axis=0)  # shape (1, 300, 300, 3)

# Streamlit App
st.set_page_config(page_title="Waste Classifier", layout="centered")
st.title("🗑️ Smart Waste Classification")
st.write("Upload an image of waste to predict its category.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    # Preprocess and Predict
    img_array = preprocess_image(image)
    prediction = model.predict(img_array)[0]
    pred_index = int(np.argmax(prediction))
    predicted_class = labels[pred_index]
    probability = round(float(np.max(prediction)) * 100, 2)

    # Display result
    st.markdown(f"### 🧠 Predicted: **{predicted_class}**")
    st.markdown(f"### 🔍 Confidence: **{probability}%**")

    # Optional: Show full probability table
    with st.expander("Show All Class Probabilities"):
        for i in range(len(labels)):
            st.write(f"{labels[i]}: {round(prediction[i] * 100, 2)}%")
