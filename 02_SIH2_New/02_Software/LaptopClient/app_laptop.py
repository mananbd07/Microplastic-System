import os
from dotenv import load_dotenv
import requests

load_dotenv()
from flask import Flask, render_template
from flask_socketio import SocketIO
import threading
import torch
import joblib
import numpy as np
from model import SpectroNet

app = Flask(__name__)
# WARNING: The default SECRET_KEY is for development only!
# Production deployments MUST set SECRET_KEY in the environment.
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev_key')
socketio = SocketIO(app, cors_allowed_origins="*")

# --- CONFIGURATION ---
# IMPORTANT: Change this to your Raspberry Pi's actual IP address!
PI_IP = os.environ.get('RPI_HOST', '192.168.1.50')
PI_URL = f"http://{PI_IP}:5001"

thread = None
thread_lock = threading.Lock()

# --- AI MODEL LOADING ---
print(">>> Attempting to load AI Inference Engine... <<<")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SpectroNet().to(device)
    model.load_state_dict(torch.load('spectro_model.pth', map_location=device))
    model.eval()
    scaler = joblib.load('scaler.pkl')
    ai_ready = True
    print(f">>> AI Engine ONLINE (Using {device}) <<<")
except Exception as e:
    ai_ready = False
    print(f">>> AI Engine OFFLINE (Model not trained yet) <<<")

def background_telemetry_thread():
    """Fetches real telemetry data from the Raspberry Pi APIs."""
    while True:
        socketio.sleep(1) # Fetch every 1 second
        
        try:
            # Request live data from Pi APIs
            imu_response = requests.get(f"{PI_URL}/api/imu", timeout=1)
            spec_response = requests.get(f"{PI_URL}/api/spectrometer", timeout=1)
            
            imu_data = imu_response.json() if imu_response.status_code == 200 else {"error": "IMU data offline"}
            spec_data = spec_response.json() if spec_response.status_code == 200 else {"error": "Spectrometer data offline"}
            
            # Provide fallback/dummy values for things not yet on the Pi
            lat = 26.9530
            lon = 75.8460
            battery = 85.4
            
            # Use spectrometer readings if available, else dummy data
            spectral_bands = spec_data.get('readings', []) if 'readings' in spec_data and spec_data['readings'] else [0] * 18
            
            # --- AI INFERENCE ---
            ai_class_name = "Awaiting Model..."
            ai_confidence = 0.0
            
            if ai_ready and len(spectral_bands) == 18:
                try:
                    classes = ["Clean Water", "Chlorophyll", "PE (Polyethylene)", "PP (Polypropylene)", "PET", "PS (Polystyrene)"]
                    
                    # Preprocess data
                    input_data = np.array(spectral_bands).reshape(1, -1)
                    input_scaled = scaler.transform(input_data)
                    input_tensor = torch.FloatTensor(input_scaled).to(device)
                    
                    # Run Model
                    with torch.no_grad():
                        output = model(input_tensor)
                        probabilities = torch.nn.functional.softmax(output, dim=1)
                        confidence, predicted_idx = torch.max(probabilities, 1)
                        
                        ai_class_name = classes[predicted_idx.item()]
                        ai_confidence = round(confidence.item() * 100, 1)
                except Exception as e:
                    ai_class_name = "Inference Error"

            payload = {
                "telemetry": {
                    "latitude": lat,
                    "longitude": lon,
                    "battery": battery,
                    "status": "Mission Mode (Live)",
                    "imu": imu_data  # Kept in case we update UI to use IMU later
                },
                "ai_prediction": {
                    "class": ai_class_name,
                    "confidence": ai_confidence
                },
                "spectral_bands": spectral_bands
            }
            socketio.emit('update_data', payload)
            
        except requests.exceptions.RequestException as e:
            # If the Pi is unreachable
            socketio.emit('update_data', {"error": f"Could not connect to Pi at {PI_IP}"})

# --- FLASK ROUTES FOR SEPARATE PAGES ---
@app.route('/')
def index():
    return render_template('index.html', active_page='home')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', active_page='dashboard')

@app.route('/map')
def map_view():
    return render_template('map.html', active_page='map')

@app.route('/control')
def control():
    return render_template('control.html', active_page='control')

@socketio.on('connect')
def test_connect():
    global thread
    with thread_lock:
        if thread is None:
            thread = socketio.start_background_task(background_telemetry_thread)
    print("Client Connected to Laptop Dashboard.")

@socketio.on('robot_command')
def handle_command(data):
    """Intercepts UI commands and proxies them to the Raspberry Pi"""
    cmd = data.get('cmd')
    print(f"Forwarding command '{cmd}' to Pi...")
    try:
        requests.get(f"{PI_URL}/action/{cmd}", timeout=1)
    except requests.exceptions.RequestException as e:
        print(f"Failed to send command to Pi: {e}")

if __name__ == '__main__':
    print(f"Starting Laptop Client... Looking for Pi at {PI_URL}")
    socketio.run(app, debug=True, host='0.0.0.0', port=5002)
