from sensor.as7265x import AS7265X
from utils.logger import log
import time
import os
import csv
from datetime import datetime

def main():
    sensor = AS7265X()
    sensor.init_sensor()

    object_name = input("\nEnter the object name you are collecting data for: ").strip()
    if not object_name:
        print("Object name cannot be empty. Exiting.")
        return

    # Create dataset directory
    dataset_dir = os.path.join("dataset", object_name)
    os.makedirs(dataset_dir, exist_ok=True)
    print(f"Data will be saved in: {dataset_dir}")

    channels = list("ABCDEFGHIJKLMNOPQR")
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
                data = sensor.read_all_channels()
                
                if data is not None:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    row = [timestamp] + [data[ch] for ch in channels]
                    writer.writerow(row)
                    log(f"Sample {samples_collected + 1}/5 collected.")
                    samples_collected += 1
                else:
                    print("No data received, retrying...")
                
                if samples_collected < 5:
                    time.sleep(1) # wait 1 sec before next sample
            
        print(f"Saved {filepath}")

    print("\nData collection complete! 30 total samples collected across 6 positions.")

if __name__ == "__main__":
    main()
