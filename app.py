import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Organic or recyclable?")


@st.cache_resource  # load the model once, not on every click
def load_model():
    return tf.keras.models.load_model("trash_model.keras")


st.title("Organic or recyclable?")
st.write("Upload a photo of one item. This model only knows two categories, "
         "so it can't tell you when something belongs in the trash.")

file = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])

if file:
    # keep phone photos upright and in 3-color RGB
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(image, width=300)

    # same size as in training; the model rescales the pixels itself
    pixels = tf.image.resize(np.array(image), (224, 224))
    probs = load_model().predict(tf.expand_dims(pixels, 0), verbose=0)[0]

    best = int(np.argmax(probs))  # 0 = O (organic), 1 = R (recyclable)
    label = ["Organic", "Recyclable"][best]
    st.header(label)
    st.write(f"Model score: {probs[best]:.0%}. It can be confident and still wrong.")
