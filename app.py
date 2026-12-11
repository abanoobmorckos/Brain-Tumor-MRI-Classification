import streamlit as st
from predict import predict_probabilities
from PIL import Image

# =====================
# Page Config
# =====================
st.set_page_config(
    page_title="Brain Tumor MRI Classification",
    page_icon="🧠",
    layout="wide"
)

# =====================
# Custom CSS
# =====================
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
}

.title-text {
    background: linear-gradient(90deg, #5eead4, #38bdf8);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #94a3b8;
    margin-bottom: 30px;
}

.st-key-upload_panel, .st-key-result_panel {
    background-color: #132b52;
    border: 1px solid #1f3d6b !important;
    border-radius: 16px;
    padding: 20px;
}

.card {
    background-color: #0b1f3f;
    margin-top: 12px;
    padding: 22px 25px;
    border-radius: 14px;
    border: 1px solid #1f3d6b;
}

.result-good {
    border-left: 6px solid #14b8a6;
}

.card h2 {
    color: #f8fafc;
    margin: 0 0 6px 0;
}

.card h4 {
    color: #5eead4;
    margin: 0;
}

div[data-testid="stButton"] button {
    background-color: #14b8a6;
    color: #0b1f3f;
    border: none;
    font-weight: 700;
}

div[data-testid="stButton"] button:hover {
    background-color: #0d9488;
    color: #f8fafc;
}

footer {
    text-align: center;
    font-size: 13px;
    color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)

# =====================
# Header
# =====================
st.markdown("<div class='main-title'><span class='title-icon'>🧠</span> <span class='title-text'>Brain Tumor MRI Classification</span></div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Upload an MRI image and get tumor type prediction using AI</div>",
    unsafe_allow_html=True
)

# =====================
# Layout
# =====================
left, right = st.columns([1.2, 1])

# =====================
# Upload Section
# =====================
with left.container(border=True, key="upload_panel"):
    uploaded_file = st.file_uploader(
        "📤 Upload MRI Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded MRI", use_container_width=True)


# =====================
# Prediction Section
# =====================
with right.container(border=True, key="result_panel"):

    st.markdown("### 🧪 Prediction Result")

    if uploaded_file:
        if st.button("🔍 Analyze MRI"):
            with st.spinner("Analyzing MRI image..."):
                probabilities = predict_probabilities(uploaded_file)

            predicted_class = max(probabilities, key=probabilities.get)
            confidence = probabilities[predicted_class] * 100
            st.markdown(
                f"""
                <div class="card result-good">
                    <h2>🧠 {predicted_class}</h2>
                    <h4>📊 Confidence: {confidence:.2f}%</h4>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.markdown("#### All classes")
            for name, probability in sorted(probabilities.items(), key=lambda item: -item[1]):
                st.progress(probability, text=f"{name}: {probability * 100:.1f}%")
    else:
        st.info("⬅️ Please upload an MRI image to start analysis.")


# =====================
# Footer
# =====================
st.markdown("---")
st.markdown(
    "<footer>⚠️ This application is for research and educational purposes only. Not for clinical diagnosis.</footer>",
    unsafe_allow_html=True
)
