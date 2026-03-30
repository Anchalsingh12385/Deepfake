import streamlit as st
import tempfile
import os
from predict import load_trained_model, predict_audio

# Set Streamlit page configuration for a premium look
st.set_page_config(
    page_title="Deepfake Audio Detector", 
    page_icon="🎧", 
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS directly injected into Streamlit to make it look visually stunning
st.markdown("""
    <style>
    /* Global modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Background and containers */
    .stApp {
        background-color: #0f172a; /* Slate 900 */
        color: #f8fafc;
    }
    
    /* Stylish container for the result */
    .result-fake {
        background: linear-gradient(135deg, #ef4444 0%, #991b1b 100%);
        color: white;
        padding: 30px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(239, 68, 68, 0.4);
        margin-top: 20px;
        animation: fadeIn 0.5s ease-in-out;
    }
    
    .result-real {
        background: linear-gradient(135deg, #10b981 0%, #047857 100%);
        color: white;
        padding: 30px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(16, 185, 129, 0.4);
        margin-top: 20px;
        animation: fadeIn 0.5s ease-in-out;
    }
    
    .label-text {
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 10px;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .confidence-text {
        font-size: 18px;
        font-weight: 600;
        opacity: 0.9;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Upload button styling */
    .stFileUploader > div > div {
        background-color: #1e293b;
        border: 2px dashed #3b82f6;
        border-radius: 12px;
        padding: 24px;
    }
    .stFileUploader label {
        color: #94a3b8;
    }
    </style>
""", unsafe_allow_html=True)

# Main Application Header
st.markdown("<h1 style='text-align: center; color: #38bdf8; font-weight: 800; font-size: 48px;'>🎙️ VoiceGuard</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: #94a3b8; font-weight: 400; margin-bottom: 40px;'>AI-Powered Audio Deepfake Detection</h3>", unsafe_allow_html=True)

# Application logic
@st.cache_resource
def get_model():
    """Cache the model so it doesn't reload on every interaction, improving performance."""
    return load_trained_model()

# Load the CNN model
model = get_model()

if model is None:
    st.error("⚠️ **Model not found!** Ensure you have run `python train.py` to train the CNN and generate `model.h5`.")
else:
    st.markdown("### Upload Audio for Analysis")
    uploaded_file = st.file_uploader("Only .wav files are supported", type=["wav"])
    
    if uploaded_file is not None:
        st.markdown("---")
        st.markdown("### Audio Preview")
        # Display built-in audio player
        st.audio(uploaded_file, format='audio/wav')
        
        # Action button to start analysis
        if st.button("🔍 Analyze Audio", use_container_width=True, type="primary"):
            # Save uploaded file temporarily for processing through our utils pipeline
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_file_path = tmp_file.name
                
            with st.spinner("Extracting Advanced Spectrogram features and Running CNN..."):
                # Run the prediction
                label, confidence, chunks_analyzed = predict_audio(tmp_file_path, model)
                
            # Clean up temporary file
            os.remove(tmp_file_path)
            
            # Display highly stylized Results
            st.markdown("### Verification Result")
            if label == "Fake":
                st.markdown(f"""
                <div class="result-fake">
                    <div class="label-text">🔴 AI-GENERATED (FAKE)</div>
                    <div class="confidence-text">Confidence Level: {confidence:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
                st.warning("⚠️ This audio exhibits artificial characteristics and is likely a deepfake.")
                st.info(f"🧠 Advanced Analysis Details: The CNN extracted and analyzed {chunks_analyzed} distinct 4-second overlapping spectrogram features across the full length of this audio track.")
                
            elif label == "Real":
                st.markdown(f"""
                <div class="result-real">
                    <div class="label-text">🟢 AUTHENTIC HUMAN (REAL)</div>
                    <div class="confidence-text">Confidence Level: {confidence:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
                st.success("✅ This audio matches the spectral patterns of authentic human speech.")
                st.info(f"🧠 Advanced Analysis Details: The CNN extracted and analyzed {chunks_analyzed} distinct 4-second overlapping spectrogram features across the full length of this audio track.")
                
            else:
                st.error("❌ Error analyzing the audio file. Please ensure it's a valid WAV format.")