import base64

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="GreenSort AI", page_icon="♻️")


@st.cache_resource  # load the model once, not on every click
def load_model():
    return tf.keras.models.load_model("trash_model.keras")




def svg(body, box):
    """Turn a drawing into a CSS background image."""
    code = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">{body}</svg>'
    return f'url("data:image/svg+xml;base64,{base64.b64encode(code.encode()).decode()}")'


apples = "".join(f'<circle cx="{x}" cy="{y}" r="7" fill="#C0392B"/>' for x, y in
                 [(55, 80), (100, 45), (145, 90), (80, 130), (130, 140), (45, 120), (115, 95)])
leaves = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>' for x, y, r, c in
                 [(60, 110, 50, "#33691E"), (140, 110, 50, "#33691E"),
                  (100, 70, 60, "#558B2F"), (100, 125, 52, "#558B2F")])
tree = svg(leaves + '<path d="M88 300 L94 150 L75 125 L99 140 L103 100 L108 142 L130 122 '
           'L110 165 L116 300Z" fill="#795548"/>' + apples, "0 0 200 300")
cloud = svg('<g fill="#fff"><ellipse cx="70" cy="50" rx="60" ry="24"/><circle cx="60" cy="35" r="24"/>'
            '<circle cx="95" cy="38" r="18"/></g>', "0 0 140 80")
birds = svg('<path d="M5 30q12-14 22 0q10-14 22 0M70 12q9-11 17 0q8-11 17 0M110 45q8-9 14 0q6-9 14 0" '
            'fill="none" stroke="#37474F" stroke-width="3" stroke-linecap="round"/>', "0 0 150 60")
hills = svg('<path d="M0 90Q200 0 420 70T800 55V160H0Z" fill="#9CCC65"/>'
            '<path d="M0 125Q250 60 500 120T800 110V160H0Z" fill="#689F38"/>'
            '<path d="M0 145Q400 120 800 145V160H0Z" fill="#A1887F"/>',
            "0 0 800 160\" preserveAspectRatio=\"none")

# flat two-tone leaf: one shape, two halves
# a tree and a robot shaking hands
LOGO = svg(
    # tree: leafy head, trunk, roots, branch arm
    '<g fill="#558B2F"><circle cx="45" cy="38" r="22"/><circle cx="27" cy="52" r="17"/>'
    '<circle cx="63" cy="52" r="17"/></g>'
    '<path d="M38 55h14l3 52 9 8H26l9-8Z" fill="#795548"/>'
    '<path d="M50 72L72 86L98 78" fill="none" stroke="#795548" stroke-width="9" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    # robot: antenna, head, body, legs, arm
    '<g fill="#1E6091"><circle cx="155" cy="20" r="5"/><rect x="153" y="22" width="4" height="14"/>'
    '<rect x="134" y="34" width="42" height="32" rx="9"/><rect x="138" y="70" width="34" height="30" rx="8"/>'
    '<rect x="142" y="99" width="9" height="16" rx="3"/><rect x="159" y="99" width="9" height="16" rx="3"/></g>'
    '<g fill="#FBF6EA"><circle cx="146" cy="49" r="4"/><circle cx="162" cy="49" r="4"/></g>'
    '<path d="M141 78L122 88L102 78" fill="none" stroke="#1E6091" stroke-width="9" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    # clasped hands
    '<circle cx="100" cy="78" r="9" fill="#D7B98E"/>',
    "0 0 200 120")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;700;900&display=swap');
h1, h2, h3, p, label, button {{ font-family: 'Nunito', sans-serif !important; }}
.stApp {{
  background:
    {birds} right 12% top 90px / 150px no-repeat,
    {cloud} left 6% top 70px / 190px no-repeat,
    {cloud} right 3% top 200px / 150px no-repeat,
    {tree} left -20px bottom 20px / clamp(90px, min(22vw, 34vh), 300px) no-repeat,
    {tree} right -20px bottom 20px / clamp(90px, min(22vw, 34vh), 300px) no-repeat,
    {hills} center bottom / max(100%, 800px) 170px no-repeat,
    linear-gradient(#90CAF9, #E3F2FD 60%, #F5EBD8);
  background-attachment: fixed;
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 620px; background: #FBF6EA; border: 3px solid #D7B98E;
  border-radius: 28px; padding: 2rem; margin-top: 4rem; margin-bottom: 11rem;
  box-shadow: 0 12px 30px rgba(62,39,35,.2); }}
.logo {{ width: 210px; height: 126px; margin: 0 auto;
  background: {LOGO} center / contain no-repeat; }}
.name {{ text-align: center; font: 900 2.5rem 'Nunito', sans-serif; color: #2E5E20; }}
.tagline {{ text-align: center; font-weight: 700; color: #1B5E20; font-size: 1.15rem; }}
[data-testid="stFileUploaderDropzone"] {{ background: white; border: 2px dashed #558B2F;
  border-radius: 18px; padding: 1.5rem; }}
[data-testid="stImage"] img, [data-testid="stAlertContainer"] {{ border-radius: 18px; }}
</style>
<div class="logo"></div>
<div class="name">GreenSort AI</div>
<p class="tagline">Not sure which bin? Snap a photo and find out.</p>
""", unsafe_allow_html=True)

file = st.file_uploader("Take or upload a photo of one item", type=["jpg", "jpeg", "png"])

if file:
    # keep phone photos upright and in 3-color RGB
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.columns([1, 2, 1])[1].image(image, width="stretch")

    # same size as in training; the model rescales the pixels itself
    pixels = tf.image.resize(np.array(image), (224, 224))
    probs = load_model().predict(tf.expand_dims(pixels, 0), verbose=0)[0]

    best = int(np.argmax(probs))  # 0 = O (organic), 1 = R (recyclable)
    if best == 0:
        st.success("### 🍌 Organic\nCompost it if you have a compost bin. "
                   "If not, put it in the trash.")
    else:
        st.info("### ♻️ Recyclable\nEmpty and rinse it first. "
                "Recycling rules vary, so check your local ones.")
    st.caption(f"Model score: {probs[best]:.0%}. It can be confident and still wrong.")

st.divider()
st.caption("This model only knows organic and recyclable. It can't tell you "
           "when something belongs in the trash.")
