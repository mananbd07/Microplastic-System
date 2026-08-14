import os
from dotenv import load_dotenv
import serial

load_dotenv()
import time

class Drivetrain:
    def __init__(self, port=os.environ.get('RPI_SERIAL_PORT', '/dev/ttyACM0'), baudrate=115200):
        self.esp32 = None
        try:
            self.esp32 = serial.Serial(port, baudrate, timeout=1)
            time.sleep(2)  # Give the ESP32 a second to reset upon connection
            print(f">>> Link to Drivetrain Established on {port} <<<")
        except Exception as e:
            print(f">>> WARNING: Drivetrain offline: {e} <<<")

    def is_connected(self):
        return self.esp32 and self.esp32.is_open

    def send_command(self, cmd):
        if self.is_connected():
            command_str = cmd.upper()
            self.esp32.write(command_str.encode())
            return True
        return False
