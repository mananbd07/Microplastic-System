import time
import os
import csv
from datetime import datetime
import serial
import serial.tools.list_ports

def choose_serial_port():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("No COM ports found. Please connect your Arduino to your PC via USB.")
        return None
    
    print("\n--- Available COM Ports ---")
    for i, port in enumerate(ports):
        print(f"[{i}] {port.device} - {port.description}")
        
    while True:
        try:
            choice = input("\nEnter the number of your Arduino COM port (or press Enter to auto-select the first one): ").strip()
            if choice == "":
                return ports[0].device
            idx = int(choice)
            if 0 <= idx < len(ports):
                return ports[idx].device
            else:
                print("Invalid number. Try again.")
        except ValueError:
            print("Please enter a valid number.")

def main():
    port_name = choose_serial_port()
    if not port_name:
        return

    print(f"\nConnecting to {port_name}...")
    try:
        # Arduino Uno reboots upon serial connection. Timeout set to 2 seconds.
        ser = serial.Serial(port_name, 115200, timeout=2)
        time.sleep(2) # Wait for Arduino to finish restarting
        print("Successfully connected to Arduino!")
    except Exception as e:
        print(f"Failed to connect to {port_name}. Make sure the port is correct and not open in Arduino IDE.")
        print(f"Error details: {e}")
        return

    object_name = input("\nEnter the object name you are collecting data for: ").strip()
    if not object_name:
        print("Object name cannot be empty. Exiting.")
        ser.close()
        return

    # Create dataset directory (this runs on your PC)
    dataset_dir = os.path.join("dataset", object_name)
    os.makedirs(dataset_dir, exist_ok=True)
    print(f"Data will be saved in: {os.path.abspath(dataset_dir)}")

    channels = list("ABCDEFGHIJKLRSTUVW")
    csv_header = ["Timestamp"] + channels

    for position in range(1, 7):
        input(f"\n--- Position {position} of 6 ---\nPlease place the object in position {position} and press Enter to collect 5 samples...")
        
        filepath = os.path.join(dataset_dir, f"{position}.csv")
        
        with open(filepath, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(csv_header)
            
            print(f"Collecting 5 samples for position {position}...")
            samples_collected = 0
            
            while samples_collected < 5:
                # Send 'R' command to request data from Arduino
                ser.write(b'R')
                
                # Read the response line
                line = ser.readline().decode('utf-8').strip()
                
                if line:
                    try:
                        # Validate we got 18 comma-separated values
                        values = [float(val) for val in line.split(',')]
                        if len(values) == 18:
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                            row = [timestamp] + values
                            writer.writerow(row)
                            print(f"[LOG]: Sample {samples_collected + 1}/5 collected.")
                            samples_collected += 1
                        else:
                            print(f"Warning: Received corrupted data line (expected 18 values, got {len(values)}): {line}")
                    except ValueError:
                        print(f"Warning: Could not parse data line: {line}")
                else:
                    print("No data received from Arduino, retrying...")
                
                if samples_collected < 5:
                    time.sleep(1) # Wait 1 sec before requesting the next sample
            
        print(f"Saved {filepath}")

    print("\nData collection complete! 30 total samples collected across 6 positions.")
    ser.close()

if __name__ == "__main__":
    main()
