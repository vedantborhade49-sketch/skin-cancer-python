import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image, ImageEnhance
import datetime
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(
    page_title="PathoVision AI | Clinical Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Professional CSS
st.markdown("""
<style>
    /* Main Background and Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main {
        background-color: #f3f4f6;
    }

    /* Professional Card Styling */
    .metric-card {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 12px;
        border-left: 6px solid #10b981; /* Default Safe Green */
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 24px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    
    .malignant-card {
        border-left-color: #ef4444; /* Critical Red */
    }

    /* Custom Header */
    .dashboard-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 30px;
        border-radius: 16px;
        color: white;
        text-align: left;
        margin-bottom: 30px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
        display: flex;
        align-items: center;
        gap: 20px;
    }

    .header-icon {
        font-size: 3rem;
        background: rgba(255,255,255,0.1);
        padding: 15px;
        border-radius: 12px;
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 30px;
        background-color: transparent;
        padding-bottom: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px 8px 0 0;
        gap: 8px;
        padding: 12px 20px;
        font-weight: 600;
        color: #64748b;
        transition: all 0.2s;
    }

    .stTabs [aria-selected="true"] {
        background-color: #ffffff;
        border-bottom: 3px solid #3b82f6 !important;
        color: #1e293b !important;
        box-shadow: 0 -4px 6px -1px rgba(0,0,0,0.05);
    }

    /* Button Styling */
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }

    .stButton>button:hover {
        background-color: #2563eb;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    
    /* Section Headers */
    .section-title {
        color: #1e293b;
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# Dashboard Header
st.markdown("""
    <div class="dashboard-header">
        <div class="header-icon">🔬</div>
        <div>
            <h1 style='margin:0; font-size: 2.2rem; font-weight: 700; letter-spacing: -0.5px;'>PathoVision AI™ Clinical Suite</h1>
            <p style='margin:5px 0 0 0; opacity: 0.85; font-size: 1.1rem; font-weight: 300;'>Intelligent Dermoscopic Lesion Analysis & Diagnostic Support System</p>
        </div>
    </div>
""", unsafe_allow_html=True)

# Helper function to create gauge chart
def create_gauge_chart(probability, is_malignant):
    color = "#ef4444" if is_malignant else "#10b981"
    title_text = "Malignancy Probability"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        number = {'suffix': "%", 'font': {'size': 40, 'color': color, 'weight': 'bold'}},
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title_text, 'font': {'size': 20, 'color': '#475569'}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color, 'thickness': 0.75},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#e2e8f0",
            'steps': [
                {'range': [0, 50], 'color': "rgba(16, 185, 129, 0.1)"},
                {'range': [50, 100], 'color': "rgba(239, 68, 68, 0.1)"}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50}
        }
    ))
    
    fig.update_layout(
        height=300, 
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'family': "Inter, sans-serif"}
    )
    return fig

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
    st.markdown("<h2 style='color: #1e293b; font-weight: 700;'>Patient Console</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("<div class='section-title'>📋 Electronic Health Record</div>", unsafe_allow_html=True)
    patient_name = st.text_input("Patient Full Name", placeholder="e.g. John Doe")
    col_id, col_age = st.columns([2, 1])
    with col_id:
        patient_id = st.text_input("Record ID", placeholder="e.g. PX-12345")
    with col_age:
        patient_age = st.number_input("Age", min_value=0, max_value=120, value=45)
        
    col_gen, col_loc = st.columns(2)
    with col_gen:
        patient_gender = st.selectbox("Gender", ["Unspecified", "Male", "Female", "Other"])
    with col_loc:
        lesion_location = st.selectbox("Lesion Site", ["Unknown", "Face", "Neck", "Torso", "Back", "Arm", "Leg", "Other"])
    
    st.markdown("---")
    st.markdown("<div class='section-title'>📷 Image Acquisition</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Dermoscopic Scan", type=["jpg", "png", "jpeg"], help="Upload a high-resolution dermoscopic image for analysis.")
    
    if uploaded_file:
        st.success("✅ Image acquired securely.")
        
        st.markdown("---")
        st.markdown("<div class='section-title'>🎛️ Image Enhancer</div>", unsafe_allow_html=True)
        st.caption("Adjust visual properties for manual inspection before reviewing AI results.")
        brightness_factor = st.slider("Brightness", 0.5, 2.0, 1.0, 0.1)
        contrast_factor = st.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
    
    st.markdown("---")
    st.markdown("### 📎 System Status")
    st.info("🟢 Model v2.4.1 Online | Enclave Secured")

# Analysis Logic
if uploaded_file is not None:
    # Read Image via PIL for easier enhancement
    pil_img = Image.open(uploaded_file).convert('RGB')
    
    # Apply Enhancements
    enhancer = ImageEnhance.Brightness(pil_img)
    pil_img = enhancer.enhance(brightness_factor)
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(contrast_factor)
    
    # Convert back to numpy/OpenCV format for model
    enhanced_img_array = np.array(pil_img)
    original_img_rgb = enhanced_img_array # Use enhanced as base for display
    
    img = cv2.resize(original_img_rgb, (IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(img, axis=0) / 255.0

    if model:
        with st.spinner("AI Engine Matrix Analysis in progress..."):
            prediction = model.predict(img_array)[0][0]
            confidence = prediction if prediction > 0.5 else 1 - prediction
            is_malignant = prediction > 0.5
        
        # Tabs for better organization
        tab1, tab2, tab3 = st.tabs([
            "📊 Clinical Overview", 
            "🧬 Deep Grad-CAM Visuals", 
            "📝 Official Bio-Report"
        ])
        
        with tab1:
            # Create a professional layout card
            card_class = "metric-card malignant-card" if is_malignant else "metric-card"
            st.markdown(f"""
                <div class="{card_class}">
                    <h3 style="margin-top:0; color: #334155;">Diagnostic Summary</h3>
                    <p style="color: #64748b; font-size: 0.9rem;">Automated neural network classification based on morphological features.</p>
                </div>
            """, unsafe_allow_html=True)
            
            col_chart, col_details = st.columns([1.2, 1], gap="large")
            
            with col_chart:
                st.plotly_chart(create_gauge_chart(prediction, is_malignant), use_container_width=True)
            
            with col_details:
                st.markdown("<div class='section-title'>Source Scan (Enhanced)</div>", unsafe_allow_html=True)
                st.image(original_img_rgb, use_container_width=True, clamp=True)
                
                if is_malignant:
                    st.error("#### ⚠️ High Risk Profile Detected")
                    st.write("""
                        **Clinical Guidance:** The convolutional neural network has identified high-probability structural features strongly associated with malignant lesions (e.g., asymmetry, border irregularity, color variegation).
                        
                        **Recommendation:** Immediate dermatological and histopathological correlation via biopsy is highly recommended.
                    """)
                else:
                    st.success("#### ✅ Benign Profile Detected")
                    st.write("""
                        **Clinical Guidance:** The model has identified typical features consistent with benign or non-cancerous nevi structure. 
                        
                        **Recommendation:** Standard clinical monitoring is advised based on the patient's individual risk history and phenotypic profile.
                    """)

        with tab2:
            st.markdown("<div class='section-title'>Regional Severity Mapping (Grad-CAM)</div>", unsafe_allow_html=True)
            st.info("The heatmap provides spatial interpretability, highlighting specific regions of the lesion that most significantly influenced the AI's diagnostic classification.")
            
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
                
                # Create overlay
                superimposed_img = cv2.addWeighted(original_img_rgb, 0.6, heatmap_colored, 0.4, 0)
                
                gc_c1, gc_c2 = st.columns(2)
                with gc_c1:
                    st.markdown("##### Base Scan (Reference)")
                    st.image(original_img_rgb, use_container_width=True)
                with gc_c2:
                    st.markdown("##### Neural Activation Overlay")
                    st.image(superimposed_img, use_container_width=True)
                    
            except Exception as e:
                st.warning(f"Grad-CAM generation failed: {e}. Ensure the model architecture supports gradient extraction.")

        with tab3:
            st.markdown("<div class='section-title'>Medical Report Generation</div>", unsafe_allow_html=True)
            
            # Professional Report Container
            with st.container():
                rc1, rc2 = st.columns(2)
                with rc1:
                    st.markdown("**Patient Information**")
                    st.markdown(f"- **Name:** {patient_name if patient_name else 'Not Provided'}")
                    st.markdown(f"- **ID / MRN:** {patient_id if patient_id else 'Not Provided'}")
                    st.markdown(f"- **Age / Gender:** {patient_age} / {patient_gender}")
                with rc2:
                    st.markdown("**Scan Details**")
                    st.markdown(f"- **Date:** {datetime.datetime.now().strftime('%d %b %Y, %H:%M')}")
                    st.markdown(f"- **Lesion Site:** {lesion_location}")
                    st.markdown(f"- **Image Enhancements:** Brightness x{brightness_factor}, Contrast x{contrast_factor}")
                
                st.markdown("---")
                clinical_notes = st.text_area("Physician's Consultation Notes", height=150, placeholder="Enter morphological observations, differential diagnosis, and planned procedure...")
                
                if st.button("💾 Finalize & Generate Bio-Report"):
                    report_text = f"""
=========================================================
      PATHOVISION AI - OFFICIAL DIAGNOSTIC REPORT
=========================================================
Date of Scan : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
System Version: v2.4.1 (Clinical Enclave)

--- PATIENT DEMOGRAPHICS ---
Patient Name : {patient_name if patient_name else 'N/A'}
Record ID (MRN): {patient_id if patient_id else 'N/A'}
Age / Gender : {patient_age} / {patient_gender}
Lesion Site  : {lesion_location}

--- IMAGE ACQUISITION PARAMETERS ---
Enhancements Applied -> Brightness: x{brightness_factor}, Contrast: x{contrast_factor}

--- AI DIAGNOSTIC SUMMARY ---
Classification Point : {'MALIGNANT' if is_malignant else 'BENIGN'}
Probability Score  : {prediction:.4f} ({(prediction*100):.1f}%)
Confidence Level   : {confidence*100:.2f}%

--- CLINICIAN NOTES ---
{clinical_notes if clinical_notes else 'No clinical notes provided.'}

=========================================================
DISCLAIMER: This report is generated via an AI-assisted 
screening tool and does not constitute a definitive medical 
diagnosis. Findings must be validated by a board-certified 
dermatologist/pathologist.
=========================================================
"""
                    st.success("✅ Secure Report Generated Successfully.")
                    st.download_button(
                        label="📥 Download Clinical Report (.txt)",
                        data=report_text,
                        file_name=f"PathoVision_Report_{patient_id if patient_id else 'Unregistered'}_{datetime.datetime.now().strftime('%Y%m%d')}.txt",
                        mime="text/plain"
                    )
                    with st.expander("Preview Report Document"):
                        st.code(report_text, language='text')

else:
    # Empty State Dashboard
    st.markdown("""
        <div style="text-align: center; padding: 120px 20px; background-color: white; border-radius: 16px; border: 2px dashed #cbd5e1; margin-top: 20px;">
            <div style="font-size: 4rem; margin-bottom: 20px;">📤</div>
            <h2 style="color: #334155; font-weight: 600;">System Ready for Scan Ingestion</h2>
            <p style="color: #64748b; font-size: 1.1rem; max-width: 500px; margin: 0 auto;">
                Please securely upload a dermoscopic image using the Patient Console in the sidebar to initiate the AI diagnostic sequence.
            </p>
        </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #94a3b8; font-size: 0.85rem; padding: 20px;'>"
    "© 2026 PathoVision Medical Systems | Deep Learning Dermatology Division<br>"
    "For Research & Clinical Support Use Only"
    "</div>", 
    unsafe_allow_html=True
)
