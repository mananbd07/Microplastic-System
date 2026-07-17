# FILE NAME: app.py
# RUNS ON: Your MAIN (RTX 4050) Laptop

import streamlit as st
import tensorflow as tf
import numpy as np
import pennylane as qml
import cv2
from PIL import Image
import time
import os
import sys
import requests # New library for network communication
import io

# --- 1. IMPORT PATH FIX & AI COMPONENTS ---
script_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(script_path)

try:
    from eye import build_classical_feature_extractor, IMG_SHAPE
    from brain import quantum_classifier_head, get_quantum_weights_variable, N_QUBITS
except ImportError as e:
    st.error(f"FATAL ERROR: Could not find 'eye.py' or 'brain.py'.")
    st.stop()

# --- 2. LOAD OUR "EXPERT" TRAINED MODELS ---
@st.cache_resource
def load_expert_model():
    print("AI SERVER: Building model architectures...")
    classical_model = build_classical_feature_extractor()
    quantum_weights = get_quantum_weights_variable()
    print("AI SERVER: Loading EXPERT weights from files...")
    try:
        classical_model.load_weights("expert_classical_eye.weights.h5")
        q_weights_saved = np.load("expert_quantum_brain.npy")
        quantum_weights.assign(q_weights_saved)
        print("✅ AI SERVER: All EXPERT trained weights loaded.")
        return classical_model, quantum_weights
    except Exception as e:
        st.error(f"FATAL ERROR LOADING WEIGHTS: Could not find 'expert_classical_eye.weights.h5' or 'expert_quantum_brain.npy'.")
        st.error("Please run 'train_classifier.py' to generate these files.")
        return None, None

# --- 3. THE PREDICTION FUNCTION ---
def predict_single_particle(cropped_image, c_model, q_weights):
    """Takes a 64x64 cropped particle and runs it through the full H-QNN."""
    resized_crop = cv2.resize(cropped_image, (IMG_SHAPE[0], IMG_SHAPE[1]))
    img_tensor = tf.convert_to_tensor(resized_crop, dtype=tf.float64)
    img_batch = tf.expand_dims(img_tensor, axis=0) 
    features = c_model(img_batch, training=False)
    q_prediction = quantum_classifier_head(features, q_weights)
    probability = (q_prediction.numpy()[0] + 1) / 2.0
    return probability

# --- 4. STATIC INFO DATABASE ---
PROJECT_BACKGROUND = """
**Background:** Microplastics (particles < 5 mm) are a global environmental threat, contaminating ecosystems and posing risks to aquatic life and human health.
**Problem:** Current detection methods (FTIR, Raman spectroscopy) are accurate but slow, expensive, and lab-based, preventing real-time, field-deployable monitoring.
**Our Solution:** This project is a low-cost, portable sensor that combines advanced **optical detection** (cross-polarization) with a novel **Hybrid Quantum-Classical Neural Network (H-QNN)**. It provides a rapid, automated, and "expert" classification of particles in water samples.
"""
HEALTH_DATA = {
    "General": "Details on the primary dangers of microplastics (physical, chemical, toxin sponge).",
    "Filter/Remediation": "Details on how to filter (activated carbon, MBRs, DAF)."
}

# ==========================================================
# === 5. THE STREAMLIT WEB APPLICATION UI (2-Laptop Version) ===
# ==========================================================

st.set_page_config(layout="wide", page_title="Quantum Microplastic Detector")

# --- Load the AI Models ---
with st.spinner("Warming up the Quantum AI... Loading models..."):
    classical_model_g, quantum_weights_g = load_expert_model()
    if classical_model_g is None:
        st.stop()

# --- THE SIDEBAR (Our Controls) ---
st.sidebar.title("Quantum Detector Controls")
st.sidebar.header("1. Sensor Rig Control")

SENSOR_IP = st.sidebar.text_input("Enter Sensor Rig IP Address:", "192.168.1.10", help="Find this on your Secondary Laptop (run 'ipconfig').")
SENSOR_URL_BASE = f"http://{SENSOR_IP}:5001"

if st.sidebar.button("Run Pump (2 sec)"):
    try:
        with st.spinner("Sending command to Sensor Rig..."):
            response = requests.post(f"{SENSOR_URL_BASE}/run_pump")
            response.raise_for_status() 
        st.sidebar.success(response.json().get("status", "Pump cycle complete."))
    except Exception as e:
        st.sidebar.error(f"Failed to connect to Sensor Rig at {SENSOR_URL_BASE}.")

st.sidebar.header("2. AI Settings")
brightness_threshold = st.sidebar.slider("Scanner Sensitivity (Brightness)", 0, 255, 100)
quantum_threshold = st.sidebar.slider("Quantum Confidence (% Plastic)", 0.0, 1.0, 0.90)

# --- THE MAIN PAGE ---
st.title("🔬 Hybrid Quantum-Classical Microplastic Detector")
tab1, tab2 = st.tabs(["📊 Live Detector", "📖 Project Details"])

with tab1:
    st.header("Analysis Dashboard")
    
    if st.button("▶️ START SCAN (Acquire Image from Sensor)"):
        try:
            # 1. Get the image from the Sensor Rig
            with st.spinner(f"Requesting image from Sensor Rig at {SENSOR_URL_BASE}..."):
                response = requests.get(f"{SENSOR_URL_BASE}/get_image")
                response.raise_for_status()
                
            pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
            original_image_np = np.array(pil_image) 
            output_image_to_draw = original_image_np.copy()
            st.success("Image acquired!")

            # 2. Run OpenCV Scanner (locally on this AI Server)
            with st.spinner("Running OpenCV Scanner to find candidate blobs..."):
                img_gray = cv2.cvtColor(original_image_np, cv2.COLOR_RGB2GRAY)
                ret, thresh = cv2.threshold(img_gray, brightness_threshold, 255, cv2.THRESH_BINARY)
                contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 3. Run Quantum Loop (locally on this AI Server)
            if contours:
                progress_text = f"Running Quantum Brain on {len(contours)} candidates... (This is slow)"
                progress_bar = st.progress(0, text=progress_text)
                plastic_count = 0
                
                for i, cnt in enumerate(contours):
                    x, y, w, h = cv2.boundingRect(cnt)
                    particle_crop = original_image_np[y:y+h, x:x+w]
                    
                    if particle_crop.size == 0: continue
                    
                    # --- AI CALL ---
                    prediction_prob = predict_single_particle(particle_crop, classical_model_g, quantum_weights_g)
                    
                    if prediction_prob >= quantum_threshold: 
                        plastic_count += 1
                        cv2.rectangle(output_image_to_draw, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(output_image_to_draw, f"{(prediction_prob*100):.0f}%", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                    progress_bar.progress((i + 1) / len(contours), text=progress_text)
                
                progress_bar.empty()
                st.success(f"Quantum analysis complete! Found {plastic_count} plastics.")

                # 4. Display Final Output
                st.subheader(f"Detection Report: {plastic_count} Plastic Particles Found")
                col_res_1, col_res_2 = st.columns(2)
                col_res_1.image(original_image_np, caption="Original Image from Sensor", use_column_width=True)
                col_res_2.image(output_image_to_draw, caption="Image with Quantum-Verified Detections", use_column_width=True)
            else:
                st.info("Scanner did not find any candidate particles at this sensitivity.")
        except Exception as e:
            st.error(f"Failed to connect to or get data from Sensor Rig at {SENSOR_URL_BASE}.")
            st.exception(e)
    else:
        st.info("Click 'START SCAN' to acquire and analyze an image from your hardware sensor.")

with tab2:
    st.header("Project Details (for SIH)")
    st.markdown(PROJECT_BACKGROUND)
    st.subheader("Health & Remediation Information")
    st.markdown(HEALTH_DATA["General"])
    st.markdown(HEALTH_DATA["Filter/Remediation"])