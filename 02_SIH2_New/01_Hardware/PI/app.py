import os
from dotenv import load_dotenv
from flask import Flask, Response, render_template, jsonify

load_dotenv()
from flask_cors import CORS

# Import our custom modules
from drivetrain import Drivetrain
from camera import Camera
from imu import IMU
from spectrometer import Spectrometer
import gps  # The module is just a placeholder for now

app = Flask(__name__)
CORS(app)

# Initialize Hardware Modules
print(">>> Initializing Hardware Modules <<<")
serial_port = os.environ.get('RPI_SERIAL_PORT', '/dev/ttyACM0')
drivetrain = Drivetrain(port=serial_port, baudrate=115200)
camera = Camera(size=(640, 480))
imu = IMU(address=0x68)
spectrometer = Spectrometer()
# gps is left out of initialization for now as requested

# --- WEB ENDPOINTS ---

@app.route('/')
def index():
    """Serves the Control Dashboard."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Streams the raw video data."""
    return Response(camera.generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/action/<cmd>')
def action(cmd):
    """Takes a command from the web UI and sends it to the Drivetrain."""
    success = drivetrain.send_command(cmd)
    if success:
        return f"Command {cmd.upper()} sent to Drivetrain", 200
    return "Drivetrain offline", 500

@app.route('/api/imu')
def api_imu():
    """Returns the latest IMU data as JSON."""
    data = imu.get_data()
    if data:
        return jsonify(data)
    return jsonify({"error": "IMU data not available"}), 503

@app.route('/api/spectrometer')
def api_spectrometer():
    """Returns the latest Spectrometer data for microplastic detection."""
    data = spectrometer.get_data()
    if data and "error" not in data:
        return jsonify(data)
    elif data and "error" in data:
        return jsonify(data), 503
    return jsonify({"error": "Spectrometer data not available"}), 503

if __name__ == '__main__':
    print("Broadcasting Q-Guardian Command Center on port 5001...")
    app.run(host='0.0.0.0', port=5001, threaded=True)
