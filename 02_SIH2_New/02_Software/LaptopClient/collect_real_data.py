import os
from dotenv import load_dotenv
import time

load_dotenv()
import requests
import csv
import os

PI_IP = os.environ.get('RPI_HOST', '192.168.1.50')
API_URL = f"http://{PI_IP}:5001/api/spectrometer"
DATASET_DIR = "Real_Dataset"

def main():
    print("==========================================")
    print("   Q-Guardian Real Data Collection Tool   ")
    print("==========================================")
    
    # Ensure the main dataset directory exists
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        
    object_name = input("\nEnter the name of the object you are scanning (e.g., 'wood', 'pet_plastic', 'tap_water'): ").strip().lower()
    object_name = object_name.replace(" ", "_")
    
    if not object_name:
        print("Invalid name. Exiting.")
        return
        
    # Create a subfolder for this object
    object_dir = os.path.join(DATASET_DIR, object_name)
    if not os.path.exists(object_dir):
        os.makedirs(object_dir)
        
    # Create the CSV file
    csv_file_path = os.path.join(object_dir, f"{object_name}_scans.csv")
    file_exists = os.path.exists(csv_file_path)
    
    with open(csv_file_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        
        # Write headers if it's a new file
        if not file_exists:
            headers = [f'Band_{i}' for i in range(1, 19)]
            writer.writerow(headers)
            
        print(f"\n[READY] Point the spectrometer at the {object_name}.")
        print("We recommend holding it for 30-60 seconds, gently varying the distance/angle slightly to capture a robust profile.")
        print("Press CTRL+C when you are done collecting data for this object.")
        print("Starting in 3 seconds...\n")
        time.sleep(3)
        
        scans_collected = 0
        try:
            while True:
                response = requests.get(API_URL, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if 'readings' in data and len(data['readings']) == 18:
                        writer.writerow(data['readings'])
                        # Flush the file to ensure data is saved immediately in case of a crash
                        file.flush()
                        scans_collected += 1
                        print(f"Collected scan #{scans_collected}", end='\r')
                else:
                    try:
                        err_data = response.json()
                        print(f"\nPi Error (HTTP {response.status_code}): {err_data.get('error', 'Unknown Error')}")
                    except:
                        print(f"\nError from Pi: HTTP {response.status_code}")
                
                # Fetch data twice per second
                time.sleep(0.5)
                
        except KeyboardInterrupt:
            print(f"\n\n[DONE] Successfully collected {scans_collected} scans for '{object_name}'.")
            print(f"Data saved to: {csv_file_path}")
        except requests.exceptions.RequestException as e:
            print(f"\n[ERROR] Could not connect to Pi at {PI_IP}: {e}")

if __name__ == '__main__':
    main()
