import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
from tensorflow.keras.applications.efficientnet import preprocess_input

# Page settings
st.set_page_config(page_title="Multi Cancer Detection", layout="centered")

st.title("🧬 Multi Cancer Detection System")
st.write("Upload a medical image to predict the cancer type.")

# Load model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "effnetb4_final.h5",
        custom_objects={"preprocess_input": preprocess_input},
        compile=False
    )
    return model

model = load_model()

# Load class map
with open("class_map.json") as f:
    class_map = json.load(f)

class_names = list(class_map.values())

# Upload image
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    # Display image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Resize image (MODEL EXPECTS 224x224)
    img = image.resize((224, 224))

    img_array = np.array(img)
    img_array = preprocess_input(img_array)

    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)

    pred_index = np.argmax(prediction)
    pred_class = class_names[pred_index]
    confidence = float(np.max(prediction)) * 100

    st.subheader("Prediction Result")

    st.success(f"Predicted Cancer Type: **{pred_class}**")

    st.write(f"Confidence: **{confidence:.2f}%**")

    # Probability chart
    st.subheader("Prediction Probabilities")

    prob_dict = {class_names[i]: float(prediction[0][i]) for i in range(len(class_names))}
    st.bar_chart(prob_dict)

else:
    st.info("Please upload an image to start prediction.")