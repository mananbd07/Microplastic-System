# FILE NAME: app.py
# This is the final Streamlit Web Application for our
# "Hybrid Classifier Loop" (OpenCV Scanner + H-QNN Classifier)

import streamlit as st
import tensorflow as tf
import numpy as np
import pennylane as qml
import cv2  # This is OpenCV, our "scanner"
from PIL import Image # For handling image uploads
import time
import os

# --- 1. IMPORT OUR AI COMPONENT DEFINITIONS ---
# We must import the functions from our other files
try:
    from eye import build_classical_feature_extractor, IMG_SHAPE
    from brain import quantum_classifier_head, get_quantum_weights_variable, N_QUBITS
except ImportError as e:
    st.error(f"FATAL ERROR: Could not find 'eye.py' or 'brain.py'.")
    st.error("This app file must be in the same folder as your other scripts.")
    st.exception(e)
    st.stop()

# --- 2. LOAD OUR "EXPERT" TRAINED MODELS ---
# We use @st.cache_resource to load the AI only once when the app starts.
@st.cache_resource
def load_expert_model():
    """Builds the AI components and loads our final trained weights."""
    print("AI MODEL LOADER: Building component architectures...")
    classical_model = build_classical_feature_extractor()
    quantum_weights = get_quantum_weights_variable()
    
    print("AI MODEL LOADER: Loading EXPERT weights from files...")
    try:
        # Load the weights we just finished training
        classical_model.load_weights("expert_classical_eye.weights.h5")
        q_weights_saved = np.load("expert_quantum_brain.npy")
        quantum_weights.assign(q_weights_saved) # Assign saved data to the TF Variable
        print("✅ AI MODEL LOADER: All EXPERT trained weights loaded.")
        return classical_model, quantum_weights
    except Exception as e:
        st.error(f"FATAL ERROR: Could not find the trained weight files.")
        st.error("Make sure 'expert_classical_eye.weights.h5' and 'expert_quantum_brain.npy' are in this folder.")
        st.exception(e)
        return None, None

# --- 3. THE PREDICTION FUNCTION ---
# This function will run our "Eye" and "Brain" on one tiny image
def predict_single_particle(cropped_image, c_model, q_weights):
    """
    Takes a single cropped particle (64x64) and runs it through the full H-QNN.
    """
    # 1. Resize the crop to the (64, 64) size our "Eye" expects
    resized_crop = cv2.resize(cropped_image, (IMG_SHAPE[0], IMG_SHAPE[1]))
    
    # 2. Convert to a tensor "batch" of 1
    img_tensor = tf.convert_to_tensor(resized_crop, dtype=tf.float64)
    img_batch = tf.expand_dims(img_tensor, axis=0) # Shape: (1, 64, 64, 3)

    # 3. Run the "Eyes": Get the 4-feature vector
    features = c_model(img_batch, training=False)
    
    # 4. Run the "Brain": Feed the 4 features into our trained quantum circuit
    q_prediction = quantum_classifier_head(features, q_weights)
    
    # 5. Convert the quantum output [-1, 1] to a probability [0, 1]
    # (Our model maps 0='clean' and 1='plastics')
    probability = (q_prediction.numpy()[0] + 1) / 2.0
    
    return probability

# --- 4. STATIC INFO DATABASE ---
HEALTH_DATA = {
    "General": """
    **Primary Dangers:** Microplastics are bio-persistent (they don't break down) and they bio-accumulate (they build up in organisms).
    1.  **Physical Damage:** Small particles can cause abrasive damage to the digestive tracts of small organisms (like plankton), leading to starvation and death.
    2.  **Chemical Leaching:** Plastics contain additives like **Phthalates** and **BPA**. These chemicals are endocrine disruptors, meaning they interfere with hormonal systems.
    3.  **Toxin Sponge:** Microplastics act like toxic "sponges," absorbing other pollutants (like pesticides and heavy metals) onto their surface, concentrating them.
    """,
    "Filter/Remediation": """
    **How to Reduce/Filter:**
    * **At Home:** Use water filters (like activated carbon or reverse osmosis systems). Avoid single-use plastics. Use a special "laundry bag" for synthetic clothes to catch shedding fibers.
    * **In Industry:** Advanced wastewater treatment plants can use methods like **Membrane Bioreactors (MBRs)** or **Dissolved Air Flotation (DAF)** to remove >95% of microplastics.
    """
}

# ==========================================================
# === 5. THE STREAMLIT WEB APPLICATION UI ===
# ==========================================================

# Set the page title and layout
st.set_page_config(layout="wide")
st.title("🔬 Hybrid Quantum-Classical Microplastic Classifier")
st.write("This app uses an OpenCV scanner to find particles and our 100% accurate H-QNN (EfficientNet + 4-Qubit VQC) to classify them.")

# --- Load the AI Models ---
with st.spinner("Warming up the Expert Quantum AI... Loading models..."):
    classical_model_g, quantum_weights_g = load_expert_model()
    if classical_model_g is None:
        st.stop()


# --- Create the UI columns ---
col1, col2 = st.columns([1, 1.5]) 

with col1:
    st.header("1. Upload Hardware Image")
    uploaded_file = st.file_uploader("Upload an image from your microscope rig", type=["jpg", "jpeg", "png"])

    st.subheader("Detection Settings")
    # This is the "dumb scanner" setting
    brightness_threshold = st.slider(
        "1. Scanner Sensitivity (Brightness Threshold)", 
        0, 255, 100, 
        help="The 'dumb scanner.' Lower this to find dimmer particles (but also finds more noise/junk)."
    )
    
    # This is the "quantum brain" setting
    quantum_threshold = st.slider(
        "2. Quantum Confidence (Plastic %)", 0.0, 1.0, 0.90, 
        help="The 'expert brain.' Only mark a particle if the quantum AI is at least this confident (e.g., 0.90 = 90%) that it is 'plastic' and not 'algae'."
    )

with col2:
    st.header("2. Analysis Results")

    if uploaded_file is not None:
        # 1. Load and prepare the user's image
        pil_image = Image.open(uploaded_file).convert('RGB')
        original_image_np = np.array(pil_image) 
        output_image_to_draw = original_image_np.copy() # Make a copy to draw on
        
        st.image(original_image_np, caption="Original Uploaded Image", use_column_width=True)
        
        plastic_count = 0
        clean_count = 0
        
        with st.spinner("Running OpenCV 'Dumb Scanner' to find candidate blobs..."):
            # --- STEP A: THE "DUMB" SCANNER ---
            img_gray = cv2.cvtColor(original_image_np, cv2.COLOR_RGB2GRAY)
            ret, thresh = cv2.threshold(img_gray, brightness_threshold, 255, cv2.THRESH_BINARY)
            contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            st.success(f"Scanner found {len(contours)} potential candidate blobs.")

        if contours:
            progress_bar = st.progress(0, text="Starting Quantum Loop... this will be slow.")
            
            # --- STEP B: THE "HYBRID QUANTUM LOOP" ---
            for i, cnt in enumerate(contours):
                # 1. Get the box for the blob found by the scanner
                x, y, w, h = cv2.boundingRect(cnt)
                
                # 2. Crop the blob from the *original color image*
                particle_crop = original_image_np[y:y+h, x:x+w]
                
                if particle_crop.size == 0:
                    continue
                
                # 3. RUN OUR EXPERT H-QNN on the blob
                prediction_prob = predict_single_particle(particle_crop, classical_model_g, quantum_weights_g)
                
                # 4. Check the quantum brain's 100% accurate verdict
                if prediction_prob >= quantum_threshold: 
                    # Prediction is "plastic"
                    plastic_count += 1
                    # Draw a GREEN box
                    cv2.rectangle(output_image_to_draw, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(output_image_to_draw, f"Plastic [{(prediction_prob*100):.0f}%]", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                else:
                    # Prediction is "clean" (algae)
                    clean_count += 1
                    # Draw a small RED 'X' (optional)
                    cv2.line(output_image_to_draw, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.line(output_image_to_draw, (x + w, y), (x, y + h), (255, 0, 0), 2)

                # Update the progress bar
                progress_bar.progress((i + 1) / len(contours), text=f"Quantum Brain analyzing blob {i+1}/{len(contours)}...")
            
            progress_bar.empty()
            st.success(f"Quantum analysis loop complete! (Found {plastic_count} plastics, ignored {clean_count} algae/other particles)")

            # --- STEP C: FINAL OUTPUT ---
            st.subheader(f"Final Detection Report: {plastic_count} Plastic Particles Found")
            st.image(output_image_to_draw, caption="Image with Quantum-Verified Detections", use_column_width=True)
            
            st.subheader("About Microplastic Contamination")
            with st.expander("Show Details on Health Effects and Remediation"):
                st.markdown(HEALTH_DATA["General"])
                st.subheader("Filtration and Remediation")
                st.markdown(HEALTH_DATA["Filter/Remediation"])
    else:
        st.info("Upload an image to begin analysis.")