# Microplastic Detection System

## 1. Project Overview
This repository contains the Microplastic Detection System, an AI-powered hardware-software integration designed to detect and classify microplastics in water samples using spectral and motion analysis. The system is currently in its second major iteration (SIH2 Phase).

## 2. Microplastic Detection Objective
The objective is to accurately identify microplastic concentrations versus organic materials in water by capturing near-infrared (NIR) and visible spectrum signatures using a multi-spectral sensor array, combined with IMU data to ensure stable and repeatable measurements.

## 3. Canonical Architecture
The canonical system is located in the `02_SIH2_New` directory. It is divided into:
- **Hardware Integration** (`02_SIH2_New/01_Hardware`): The embedded devices and sensor drivers.
- **Software Integration** (`02_SIH2_New/02_Software/LaptopClient`): The PyTorch AI inference engine and Flask-based UI.

## 4. Hardware Architecture
The hardware stack consists of:
- A Raspberry Pi as the central edge hub.
- ESP32/Arduino microcontrollers managing motor drivetrains.
- Multi-spectral optical sensors and IMU sensors.

## 5. Raspberry Pi Role
The Raspberry Pi serves as the primary sensor gateway. It runs a Flask API (`PI/app.py`) that queries attached I2C and Serial sensors and exposes `/api/spectrometer` and `/api/imu` endpoints to the local network.

## 6. AS7265x Spectrometer Role
The AS7265x 18-channel multi-spectral sensor captures precise wavelength reflections from the water samples. These 18 bands form the core feature vector used for microplastic classification.

## 7. LaptopClient
The `LaptopClient` is a Flask + SocketIO application running on a more powerful machine. It polls the Raspberry Pi for live telemetry and sensor data, processes it, and renders a live dashboard.

## 8. SpectroNet Model
`SpectroNet` is a PyTorch-based Deep Neural Network located in `model.py`. It consumes the 18-band spectral data (scaled via `scaler.pkl`) and classifies the sample type based on trained weights in `spectro_model.pth`.

## 9. Data Flow
1. AS7265x captures spectral readings.
2. Raspberry Pi serves these readings over HTTP.
3. LaptopClient polls the Pi API.
4. Data is scaled and fed into the SpectroNet PyTorch model.
5. Inferences are pushed to the Web UI via WebSockets.

## 10. Communication Architecture
- **I2C / Serial**: Internal hardware communication between Pi, ESP32, and sensors.
- **HTTP REST**: LaptopClient polling the Pi.
- **WebSockets**: Real-time telemetry streaming from the Flask backend to the web frontend.

## 11. Installation
1. Clone the repository.
2. Ensure you have Python 3.9+ installed.
3. Install dependencies using the provided requirements file.
   ```bash
   pip install -r requirements.txt
   ```

## 12. Requirements
See `requirements.txt` in the root directory for the canonical LaptopClient dependencies, which include PyTorch, Flask, Joblib, scikit-learn, and python-dotenv.

## 13. Configuration/Environment Variables
The system uses `python-dotenv` for portability. Create a `.env` file in the `LaptopClient` or root directory with the following variables:
- `RPI_HOST`: The IP address of the Raspberry Pi (default: `192.168.1.50`).
- `RPI_SERIAL_PORT`: The serial port for the drivetrain on the Pi (default: `/dev/ttyACM0`).
- `SECRET_KEY`: Flask secret key (default provided).

## 14. Running the Laptop Client
Navigate to the client directory and run the app:
```bash
cd 02_SIH2_New/02_Software/LaptopClient
python app_laptop.py
```
*(The client can run locally even if the Raspberry Pi is offline, defaulting to fallback data).*

## 15. Hardware Setup
Deploy the code in `02_SIH2_New/01_Hardware/PI` to your Raspberry Pi. Ensure the AS7265x is connected via I2C and the drivetrain microcontroller is connected via USB/Serial (`/dev/ttyACM0`).
Start the Pi API:
```bash
cd 02_SIH2_New/01_Hardware/PI
python app.py
```

## 16. Model Files
The canonical model files are protected and must not be altered:
- `02_SIH2_New/02_Software/LaptopClient/spectro_model.pth`: PyTorch weights.
- `02_SIH2_New/02_Software/LaptopClient/scaler.pkl`: Feature scaler.

## 17. Dataset Organization
Datasets are organized under the respective components. The primary generated real-world dataset is `synthetic_spectro_data.csv` (ignored by Git due to size), with smaller captures located in `Real_Dataset/`.

## 18. Legacy 01_SIH1_Old Status
The `01_SIH1_Old` directory contains the Phase 1 prototype, which utilized a heavier Quantum-classical hybrid architecture using TensorFlow and PennyLane. It has been archived and its massive image datasets are now untracked from Git to maintain repository health, though they remain on disk for research purposes.

## 19. Limitations
- The system assumes a static internal network (the Raspberry Pi IP must be known).
- Environmental lighting heavily affects AS7265x readings.
- The LaptopClient polls at 1Hz, which may introduce slight latency compared to a pure push-based WebSocket architecture from the Pi.

## 20. Current Verification Status
- Syntax and environment logic validated.
- IP and Serial port hardcoding mitigated via `.env`.
- PyTorch models and Keras legacy weights preserved.
- Git repository sanitized of ~21,000 legacy JPG training files.

## 21. Future Roadmap
- Transition Pi-to-Laptop polling to a pure WebSocket/MQTT push model.
- Further optimize `SpectroNet` for direct on-edge (Raspberry Pi) inference.
- Incorporate GPS module logic currently templated in `app.py`.
