import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# Set page configuration
st.set_page_config(
    page_title="Skin Cancer Detection AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .stTextArea>div>div>textarea {
        background-color: #ffffff;
        border-radius: 5px;
    }
    h1 {
        color: #2c3e50;
        text-align: center;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    h2, h3 {
        color: #34495e;
    }
    .report-box {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# Headers
st.markdown("<h1>🩺 Skin Cancer Detection & Analysis Dashboard</h1>", unsafe_allow_html=True)
st.markdown("---")

# Load model (cached)
@st.cache_resource
def load_analysis_model():
    try:
        model = tf.keras.models.load_model("skin_cancer_model_v2.h5")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_analysis_model()

IMG_SIZE = 224

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=100)
    st.title("Patient Data")
    uploaded_file = st.file_uploader("Upload Dermoscopic Image", type=["jpg", "png", "jpeg"])
    
    st.markdown("---")
    st.markdown("### 📝 Instructions")
    st.info(
        "1. Upload a clear dermoscopic image.\n"
        "2. The AI will analyze the image.\n"
        "3. Review the Grad-CAM visualization if malignant.\n"
        "4. Add your clinical notes below."
    )

if uploaded_file is not None:
    # Read Image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_img = cv2.imdecode(file_bytes, 1)
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    # Preprocess
    img = cv2.resize(original_img_rgb, (IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(img, axis=0)
    img_array = img_array / 255.0

    if model:
        # Prediction
        prediction = model.predict(img_array)[0][0]
        is_malignant = prediction > 0.5
        
        # Display Results
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 🖼️ Patient Image")
            st.image(original_img_rgb, caption="Uploaded Image", use_container_width=True)

        with col2:
            st.markdown("### 🔍 Analysis Report")
            with st.container():
                st.markdown(f"**Prediction Score:** `{prediction:.4f}`")
                
                if is_malignant:
                    st.error("### ⚠️ Classification: MALIGNANT")
                    st.markdown("The model has detected patterns consistent with malignant skin lesions.")
                else:
                    st.success("### ✅ Classification: BENIGN")
                    st.markdown("The model has detected patterns consistent with benign skin lesions.")

        # Advanced Visualization (Only for Malignant)
        if is_malignant:
            st.markdown("---")
            st.subheader("🧬 Tumor Localization (Grad-CAM Analysis)")
            st.write("This visualization highlights the regions most indicative of malignancy.")
            
            # Grad-CAM Logic
            try:
                base_model = model.layers[0]
                classifier_layers = model.layers[1:]

                grad_model_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
                conv_output = base_model(grad_model_input)
                x = conv_output
                for layer in classifier_layers:
                    x = layer(x)
                grad_model_output = x

                grad_model = tf.keras.models.Model(
                    inputs=grad_model_input,
                    outputs=[conv_output, grad_model_output]
                )

                # Compute gradients
                with tf.GradientTape() as tape:
                    conv_outputs, predictions = grad_model(img_array)
                    loss = predictions[:, 0]

                grads = tape.gradient(loss, conv_outputs)
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                conv_outputs = conv_outputs[0]
                
                # Generate heatmap
                heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
                heatmap = tf.squeeze(heatmap)
                heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
                heatmap = heatmap.numpy()

                # Resize and overlay
                heatmap_resized = cv2.resize(heatmap, (original_img_rgb.shape[1], original_img_rgb.shape[0]))
                heatmap_uint8 = np.uint8(255 * heatmap_resized)
                heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                
                superimposed_img = cv2.addWeighted(original_img_rgb, 0.6, heatmap_colored, 0.4, 0)
                
                # Display Grad-CAM
                gc_col1, gc_col2 = st.columns(2)
                with gc_col1:
                    st.image(heatmap_colored, caption="Heatmap Activation", use_container_width=True)
                with gc_col2:
                    st.image(superimposed_img, caption="Overlay on Original Image", use_container_width=True)
            
            except Exception as e:
                st.warning(f"Could not generate Grad-CAM visualization: {e}")

    # Doctor's Notes Section
    st.markdown("---")
    st.markdown("### 👨‍⚕️ Doctor's Notes")
    
    with st.form(key='notes_form'):
        doctor_notes = st.text_area("Enter clinical observations, diagnosis, and recommendations here:", height=150)
        submit_button = st.form_submit_button(label='💾 Save Report')
        
        if submit_button:
            if doctor_notes:
                st.success("✅ Notes have been saved locally!")
                # Create a simple report string
                report_content = f"""
                --- MEDICAL REPORT ---
                Date: {np.datetime64('today')}
                Image Analysis: {'Malignant' if is_malignant else 'Benign'} (Score: {prediction:.4f})
                
                --- DOCTOR'S NOTES ---
                {doctor_notes}
                ----------------------
                """
                # Verify saving capability (Demo purpose)
                # In a real app, this would save to a DB or PDF
                st.download_button(label="📥 Download Report", data=report_content, file_name="patient_report.txt", mime="text/plain")
            else:
                st.warning("⚠️ Please enter some notes before saving.")

else:
    st.info("👋 Please upload an image from the sidebar to begin analysis.")
