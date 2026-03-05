import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

from huggingface_hub import hf_hub_download
from tensorflow.keras.applications.efficientnet import preprocess_input



st.set_page_config(page_title="Multi Cancer Detection", layout="centered")

st.title("🧬 Multi Cancer Detection System")
st.write("Upload a CT scan image to predict cancer type.")


@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id="Sumalohitha07/multi-cancer-model",
        filename="effnetb4_final.h5"
    )

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"preprocess_input": preprocess_input},
        compile=False
    )

    return model


model = load_model()



with open("class_map.json") as f:
    class_map = json.load(f)

labels = list(class_map.values())



uploaded_file = st.file_uploader(
    "Upload CT Scan Image",
    type=["jpg", "jpeg", "png"]
)



if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img = image.resize((224, 224))
    img_array = np.array(img)

    img_array = preprocess_input(img_array)

    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    predicted_label = labels[predicted_index]

    confidence = np.max(prediction) * 100


    # Display results
    st.subheader("Prediction Result")

    st.success(f"🩺 Predicted Cancer Type: **{predicted_label}**")

    st.info(f"Confidence: **{confidence:.2f}%**")


    # Show probability for all classes
    st.subheader("Prediction Probabilities")

    for i, prob in enumerate(prediction[0]):
        st.write(f"{labels[i]} : {prob*100:.2f}%")
        st.progress(float(prob))