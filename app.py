import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist

from utils import preprocess_canvas_to_mnist, to_cnn_input, preview_28x28_uint8


# Grundinställningar för sidan
st.set_page_config(
    page_title="MNIST Digit Classifier",
    layout="centered"
)

# Styling
st.markdown("""
<style>
.main-title {
    font-size: 28px;
    font-weight: 600;
}
.section-title {
    font-size: 20px;
    font-weight: 500;
    margin-top: 20px;
}
.box {
    padding: 15px;
    border-radius: 8px;
    background-color: #f2f2f2;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">MNIST – CNN Klassificering</div>',
            unsafe_allow_html=True)
st.write("Rita en siffra mellan 0 och 9. Modellen är tränad på MNIST-datasetet.")


# Laddar sparad CNN-modell
# cache_resource gör att modellen inte laddas om varje gång man trycker
@st.cache_resource
def load_cnn():
    return load_model("../models/cnn_model.keras")


cnn_model = load_cnn()


# Laddar exempel på MNIST-ettor
# Detta gör jag för att visa hur siffran 1 brukar se ut i träningsdatan
@st.cache_resource
def load_mnist_examples():
    (x_train, y_train), _ = mnist.load_data()
    ones = x_train[y_train == 1][:6]  # tar bara 6 exempel
    return ones


mnist_ones = load_mnist_examples()


# Sidebar-inställningar
with st.sidebar:
    st.header("Inställningar")

    # Användaren kan justera hur tjock pennan ska vara
    stroke_width = st.slider("Pennstorlek", 1, 40, 18)

    # Om färgerna ska inverteras (MNIST har vit siffra på svart bakgrund)
    invert = st.checkbox("Invertera färger", value=True)

    # Threshold för att ta bort små detaljer
    threshold = st.slider("Threshold", 0, 255, 60)

    # Lite blur kan göra linjer mjukare
    blur_radius = st.slider("Blur", 0.0, 2.0, 1.0)

    # Knapp för att rensa
    clear = st.button("Rensa canvas")


# Logik för att rensa canvas
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if clear:
    st.session_state.canvas_key += 1

canvas_key = f"canvas_{st.session_state.canvas_key}_{stroke_width}_{invert}"


# Rita-området
canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=stroke_width,
    stroke_color="black",
    background_color="white",
    width=320,
    height=320,
    drawing_mode="freedraw",
    key=canvas_key
)


# Prediktion
if st.button("Prediktera"):

    # Om inget är ritat
    if canvas_result.image_data is None:
        st.warning("Rita en siffra först.")

    else:
        # Preprocessar bilden så att den matchar MNIST-formatet (28x28)
        img_28x28 = preprocess_canvas_to_mnist(
            canvas_result.image_data,
            invert=invert,
            threshold=threshold,
            blur_radius=blur_radius
        )

        # Anpassar formatet för CNN (batch, 28, 28, 1)
        X_new = to_cnn_input(img_28x28)

        # Modellen returnerar sannolikheter för varje siffra
        probs = cnn_model.predict(X_new, verbose=0)[0]

        # Högsta sannolikheten blir prediktionen
        pred = int(np.argmax(probs))
        confidence = float(np.max(probs)) * 100

        # Sorterar fram top 3
        top3_idx = np.argsort(probs)[::-1][:3]
        top3_vals = probs[top3_idx] * 100

        st.markdown('<div class="section-title">Resultat</div>',
                    unsafe_allow_html=True)

        st.markdown(
            f'<div class="box"><strong>Prediktion:</strong> {pred}<br>'
            f'<strong>Confidence:</strong> {confidence:.2f}%</div>',
            unsafe_allow_html=True
        )

        st.write("Top 3 predictions:")
        for i in range(3):
            st.write(f"{top3_idx[i]} : {top3_vals[i]:.2f}%")

        st.markdown(
            '<div class="section-title">Vad modellen ser (28x28)</div>', unsafe_allow_html=True)

        # Visar den nedskalade versionen
        st.image(preview_28x28_uint8(img_28x28), width=200)

        st.markdown(
            '<div class="section-title">Sannolikhetsfördelning</div>', unsafe_allow_html=True)

        st.bar_chart(probs)


# Visa exempel på MNIST-1:or
st.markdown('<div class="section-title">Exempel på MNIST-siffran 1</div>',
            unsafe_allow_html=True)

cols = st.columns(6)
for i in range(6):
    cols[i].image(mnist_ones[i], width=80)

st.write("MNIST-ettor är oftast smala och raka, vilket kan förklara varför vissa handskrivna 1:or förväxlas med 2.")
