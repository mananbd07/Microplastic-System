from flask import Flask, request
import os

app = Flask(__name__)

# This is where the images from the Pi will land
UPLOAD_FOLDER = 'received_images'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return "No file part", 400
    
    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400

    # Save the file to the received_images folder
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)
    
    print(f"📥 Received and saved: {file.filename}")
    return "File uploaded successfully", 200

if __name__ == '__main__':
    # '0.0.0.0' allows the Raspberry Pi to find the laptop on the network
    print("🚀 Upload Server is running...")
    app.run(host='0.0.0.0', port=5000)