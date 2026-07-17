from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import pennylane as qml
import cv2
from PIL import Image
import io, os, sys, base64
import requests

# -------------------------------------------------
# PATH SAFETY
# -------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

# -------------------------------------------------
# IMPORT LOCAL MODULES
# -------------------------------------------------
try:
    from eye import build_classical_feature_extractor, IMG_SHAPE
    from brain import quantum_classifier_head, get_quantum_weights_variable, N_QUBITS
except ImportError as e:
    print("❌ FATAL ERROR: eye.py or brain.py not found")
    print(e)
    sys.exit(1)

# -------------------------------------------------
# LOAD TRAINED EXPERT MODELS
# -------------------------------------------------
print("AI SERVER: Loading models and expert weights...")

try:
    classical_model = build_classical_feature_extractor()
    quantum_weights = get_quantum_weights_variable()

    CLASSICAL_WEIGHTS_PATH = os.path.join(
        SCRIPT_DIR, "expert_classical_eye.weights.h5"
    )
    QUANTUM_WEIGHTS_PATH = os.path.join(
        SCRIPT_DIR, "expert_quantum_brain.npy"
    )

    if not os.path.exists(CLASSICAL_WEIGHTS_PATH):
        raise FileNotFoundError(CLASSICAL_WEIGHTS_PATH)

    if not os.path.exists(QUANTUM_WEIGHTS_PATH):
        raise FileNotFoundError(QUANTUM_WEIGHTS_PATH)

    # 🔑 TensorFlow-version-safe loading
    try:
        classical_model.load_weights(CLASSICAL_WEIGHTS_PATH)
    except Exception:
        classical_model.load_weights(
            CLASSICAL_WEIGHTS_PATH,
            skip_mismatch=True
        )

    q_saved = np.load(QUANTUM_WEIGHTS_PATH, allow_pickle=True)

    if quantum_weights.shape != q_saved.shape:
        raise ValueError(
            f"Quantum weight shape mismatch: "
            f"{quantum_weights.shape} vs {q_saved.shape}"
        )

    quantum_weights.assign(q_saved)

    print("✅ AI SERVER: Expert weights loaded successfully.")

except Exception as e:
    print("❌ FATAL ERROR while loading expert weights:")
    print(e)
    sys.exit(1)

# -------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------
def predict_single_particle(cropped_image, c_model, q_weights):
    resized = cv2.resize(
        cropped_image, (IMG_SHAPE[1], IMG_SHAPE[0])
    )

    img_tensor = tf.convert_to_tensor(
        resized, dtype=tf.float32
    )

    img_batch = tf.expand_dims(img_tensor, axis=0)

    features = c_model(img_batch, training=False)
    q_out = quantum_classifier_head(features, q_weights)

    probability = (q_out.numpy()[0] + 1.0) / 2.0
    return float(probability)

# -------------------------------------------------
# FLASK SERVER
# -------------------------------------------------
app = Flask(__name__, template_folder="templates")
PIXELS_PER_UM = 1.08

@app.route("/")
def home():
    return render_template("landing.html")

@app.route("/detector")
def detector_page():
    return render_template("detector.html")

@app.route("/research")
def research_page():
    return render_template("research.html")

@app.route("/analyze", methods=["POST"])
def analyze_image():

    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    image_bytes = request.files["image"].read()
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(pil_img)
    output_img = img_np.copy()

    brightness = int(request.form.get("brightness", 100))
    confidence = float(request.form.get("confidence", 0.9))
    volume = float(request.form.get("volume", 1.0))
    erosion = int(request.form.get("erosion", 1))
    dilation = int(request.form.get("dilation", 1))

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

    clahe = cv2.createCLAHE(2.0, (8, 8))
    enhanced = clahe.apply(denoised)

    _, thresh = cv2.threshold(
        enhanced, brightness, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(thresh, kernel, iterations=erosion)
    dilated = cv2.dilate(eroded, kernel, iterations=dilation)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    plastic_count = 0
    particles = []

    for i, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        crop = img_np[y:y+h, x:x+w]
        if crop.size == 0:
            continue

        prob = predict_single_particle(crop, classical_model, quantum_weights)

        if prob >= confidence:
            plastic_count += 1
            size_um = max(w, h) / PIXELS_PER_UM

            particles.append({
                "id": i + 1,
                "size_um": round(size_um, 2),
                "confidence": round(prob, 4)
            })

            cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 128, 255), 2)

    _, buf = cv2.imencode(".jpg", output_img)
    processed = base64.b64encode(buf).decode()

    _, dbg = cv2.imencode(".jpg", dilated)
    debug = base64.b64encode(dbg).decode()

    concentration = plastic_count / volume if volume > 0 else 0
    sizes = [p["size_um"] for p in particles]

    return jsonify({
        "totalCandidates": len(contours),
        "processedImage": f"data:image/jpeg;base64,{processed}",
        "scannerViewImage": f"data:image/jpeg;base64,{debug}",
        "particles": particles,
        "concentration": f"{concentration:.2f}",
        "avgSize": f"{np.mean(sizes):.2f}" if sizes else "0.00",
        "minSize": f"{np.min(sizes):.2f}" if sizes else "0.00",
        "maxSize": f"{np.max(sizes):.2f}" if sizes else "0.00"
    })

# -------------------------------------------------
# START SERVER
# -------------------------------------------------
if __name__ == "__main__":
    print("\n--- Starting Quantum AI Flask Server ---")
    app.run(host="0.0.0.0", port=5000, debug=True)
