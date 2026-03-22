import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import datetime

# Set page configuration
st.set_page_config(
    page_title="PathoVision AI Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Professional CSS
st.markdown("""
<style>
    /* Main Background and Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main {
        background-color: #f8f9fa;
    }

    /* Professional Card Styling */
    .metric-card {
        background-color: #f8fcfb;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #2e7d32;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 20px;
    }
    
    .malignant-card {
        border-left-color: #d32f2f;
    }

    /* Custom Header */
    .dashboard-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        text-align: left;
        margin-bottom: 25px;
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0 0;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        border-bottom: 3px solid #1e3c72 !important;
        color: #1e3c72 !important;
    }

    /* Button Styling */
    .stButton>button {
        background-color: #1e3c72;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        background-color: #2a5298;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Dashboard Header
st.markdown("""
    <div class="dashboard-header">
        <h1 style='margin:0; font-size: 2.2rem;'>PathoVision AI™</h1>
        <p style='margin:0; opacity: 0.8;'>Intelligent Dermoscopic Lesion Analysis & Diagnostic Support</p>
    </div>
""", unsafe_allow_html=True)

# Load model (cached)
@st.cache_resource
def load_analysis_model():
    try:
        model = tf.keras.models.load_model("skin_cancer_model_v2.h5")
        return model
    except Exception as e:
        st.error(f"Error loading AI model: {e}")
        return None

model = load_analysis_model()
IMG_SIZE = 224

# Sidebar Navigation & Patient Info
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=80)
    st.markdown("## Diagnostic Console")
    
    st.markdown("### 📋 Patient Metadata")
    patient_name = st.text_input("Patient Full Name", placeholder="e.g. John Doe")
    patient_id = st.text_input("Medical Record ID", placeholder="e.g. PX-12345")
    
    st.markdown("---")
    st.markdown("### � Image Acquisition")
    uploaded_file = st.file_uploader("Upload Dermoscopic Scan", type=["jpg", "png", "jpeg"], help="Upload a high-resolution dermoscopic image for analysis.")
    
    if uploaded_file:
        st.success("Image acquired successfully.")
    
    st.markdown("---")
    st.markdown("### 📎 System Status")
    st.status("Model v2.4.1 Online", state="complete")
    st.caption("Last Calibration: Feb 2026")

# Analysis Logic
if uploaded_file is not None:
    # Read and Preprocess Image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_img = cv2.imdecode(file_bytes, 1)
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    img = cv2.resize(original_img_rgb, (IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(img, axis=0) / 255.0

    if model:
        prediction = model.predict(img_array)[0][0]
        confidence = prediction if prediction > 0.5 else 1 - prediction
        is_malignant = prediction > 0.5
        
        # Tabs for better organization
        tab1, tab2, tab3 = st.tabs(["📊 Primary Analysis", "🧬 advanced Visuals", "📝 clinical Report"])
        
        with tab1:
            st.markdown("### Initial Diagnostic Summary")
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Classification", "MALIGNANT" if is_malignant else "BENIGN", 
                          delta="Critical" if is_malignant else "Safe", delta_color="inverse" if is_malignant else "normal")
            with c2:
                st.metric("AI Confidence", f"{confidence*100:.2f}%")
            with c3:
                st.metric("Risk Score", f"{prediction:.4f}")

            st.markdown("---")
            
            col_img, col_info = st.columns([1, 1])
            with col_img:
                st.image(original_img_rgb, caption="Source Scan", use_container_width=True)
            
            with col_info:
                if is_malignant:
                    st.error("#### ⚠️ High Risk Detected")
                    st.write("""
                        The model has identified high-probability features associated with malignant lesions. 
                        Immediate clinical correlation and biopsy are recommended.
                    """)
                    st.progress(float(prediction), text=f"Malignancy Probability: {prediction*100:.1f}%")
                else:
                    st.success("#### ✅ Low Risk Detected")
                    st.write("""
                        The model has identified features consistent with benign/non-cancerous lesions. 
                        Clinical monitoring is still advised based on history.
                    """)
                    st.progress(float(1-prediction), text=f"Benign Confidence: {(1-prediction)*100:.1f}%")

        with tab2:
            st.markdown("### Regional Severity Mapping (Grad-CAM)")
            st.info("Heatmap indicates regions of highest neural network activation influencing the classification.")
            
            # Grad-CAM Logic
            try:
                base_model = model.layers[0]
                classifier_layers = model.layers[1:]
                grad_model_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
                conv_output = base_model(grad_model_input)
                x = conv_output
                for layer in classifier_layers: x = layer(x)
                
                grad_model = tf.keras.models.Model(inputs=grad_model_input, outputs=[conv_output, x])

                with tf.GradientTape() as tape:
                    conv_outputs, predictions = grad_model(img_array)
                    loss = predictions[:, 0]
                
                grads = tape.gradient(loss, conv_outputs)
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                conv_outputs = conv_outputs[0]
                heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
                heatmap = tf.squeeze(heatmap)
                heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
                heatmap = heatmap.numpy()

                heatmap_resized = cv2.resize(heatmap, (original_img_rgb.shape[1], original_img_rgb.shape[0]))
                heatmap_uint8 = np.uint8(255 * heatmap_resized)
                heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                superimposed_img = cv2.addWeighted(original_img_rgb, 0.6, heatmap_colored, 0.4, 0)
                
                gc_c1, gc_c2 = st.columns(2)
                with gc_c1:
                    st.image(heatmap_colored, caption="Neural Activation Heatmap", use_container_width=True)
                with gc_c2:
                    st.image(superimposed_img, caption="Diagnostic Overlay", use_container_width=True)
                    
            except Exception as e:
                st.warning(f"Grad-CAM generation failed: {e}")

        with tab3:
            st.markdown("### Medical Report Generation")
            
            with st.container():
                st.markdown(f"**Patient Name:** {patient_name if patient_name else 'N/A'}")
                st.markdown(f"**Record ID:** {patient_id if patient_id else 'N/A'}")
                st.markdown(f"**Scan Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
                st.markdown("---")
                
                clinical_notes = st.text_area("Clinical Observations & Consultation Notes", height=200, placeholder="Enter physician observations here...")
                
                if st.button("💾 Finalize & Generate Bio-Report"):
                    report_text = f"""
                    PATH OVISION AI - DIAGNOSTIC REPORT
                    ===================================
                    Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}
                    Patient: {patient_name} (ID: {patient_id})
                    
                    DIAGNOSTIC SUMMARY:
                    Classification: {'MALIGNANT' if is_malignant else 'BENIGN'}
                    AI Confidence: {confidence*100:.2f}%
                    Risk Score: {prediction:.4f}
                    
                    CLINICAL NOTES:
                    {clinical_notes}
                    
                    ===================================
                    Disclaimer: This is an AI-assisted analysis and must be reviewed by a board-certified dermatologist.
                    """
                    st.download_button(
                        label="📥 Download Clinical Report",
                        data=report_text,
                        file_name=f"Report_{patient_id if patient_id else 'Patient'}.txt",
                        mime="text/plain"
                    )
                    st.success("Report generated. Review below or download.")
                    st.code(report_text)

else:
    # Empty State Dashboard
    st.markdown("""
        <div style="text-align: center; padding: 100px; color: #6c757d;">
            <img src="https://cdn-icons-png.flaticon.com/512/3004/3004458.png" width="100" style="opacity: 0.3; margin-bottom: 20px;">
            <h3>Ready for Analysis</h3>
            <p>Please upload a dermoscopic image in the sidebar to begin the AI diagnostic session.</p>
        </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #7f8c8d; font-size: 0.8rem;'>"
    "© 2026 PathoVision Systems | Artificial Intelligence Forensic Dermatology Unit"
    "</div>", 
    unsafe_allow_html=True
)

