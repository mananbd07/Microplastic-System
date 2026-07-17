import os
import csv
import json
import time
from datetime import datetime

import serial
import serial.tools.list_ports


EXPECTED_ID = "ESP32_AS7265X_NODE"

CHANNELS = list("ABCDEFGHIJKLRSTUVW")

POSITIONS = 6
SAMPLES_PER_POSITION = 10


# -----------------------------------------------------
# DEVICE DISCOVERY
# -----------------------------------------------------

def find_device():
    ports = serial.tools.list_ports.comports()

    print("\nSearching for ESP32 AS7265X Node...")

    for port in ports:
        try:
            ser = serial.Serial(port.device, 115200, timeout=2)

            time.sleep(2)

            ser.reset_input_buffer()

            ser.write(b"ID\n")

            response = ser.readline().decode().strip()

            if response == EXPECTED_ID:
                print(f"\nFound device on {port.device}")
                return ser

            ser.close()

        except Exception:
            pass

    return None


# -----------------------------------------------------
# GET INFO
# -----------------------------------------------------

def get_device_info(ser):

    ser.reset_input_buffer()

    ser.write(b"INFO\n")

    response = ser.readline().decode().strip()

    try:
        return json.loads(response)
    except:
        return {}


# -----------------------------------------------------
# READ SINGLE SPECTRUM
# -----------------------------------------------------

def read_spectrum(ser):

    ser.reset_input_buffer()

    ser.write(b"R\n")

    line = ser.readline().decode().strip()

    values = [float(x) for x in line.split(",")]

    if len(values) != 18:
        raise ValueError(
            f"Expected 18 channels, got {len(values)}"
        )

    return values


# -----------------------------------------------------
# SAVE AVERAGE FILE
# -----------------------------------------------------

def save_average(filepath, averages):

    with open(filepath, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(CHANNELS)

        writer.writerow(averages)


# -----------------------------------------------------
# MAIN
# -----------------------------------------------------

def main():

    ser = find_device()

    if ser is None:
        print("ESP32_AS7265X_NODE not found.")
        return

    info = get_device_info(ser)

    object_name = input(
        "\nObject Name: "
    ).strip()

    category = input(
        "Category (optional): "
    ).strip()

    description = input(
        "Description (optional): "
    ).strip()

    dataset_dir = os.path.join(
        "dataset",
        object_name
    )

    os.makedirs(dataset_dir, exist_ok=True)

    # -----------------------------------------
    # METADATA
    # -----------------------------------------

    metadata = {
        "object_name": object_name,
        "category": category,
        "description": description,
        "created": datetime.now().isoformat(),
        "positions": POSITIONS,
        "samples_per_position": SAMPLES_PER_POSITION,
        "device_info": info
    }

    with open(
        os.path.join(dataset_dir, "metadata.json"),
        "w"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    # -----------------------------------------
    # DATA COLLECTION
    # -----------------------------------------

    for position in range(1, POSITIONS + 1):

        input(
            f"\nPlace object at Position {position} and press ENTER..."
        )

        raw_file = os.path.join(
            dataset_dir,
            f"position_{position}.csv"
        )

        avg_file = os.path.join(
            dataset_dir,
            f"position_{position}_average.csv"
        )

        all_samples = []

        with open(raw_file, "w", newline="") as f:

            writer = csv.writer(f)

            writer.writerow(
                ["Timestamp"] + CHANNELS
            )

            print(
                f"\nCollecting {SAMPLES_PER_POSITION} samples..."
            )

            for sample_no in range(
                SAMPLES_PER_POSITION
            ):

                try:

                    spectrum = read_spectrum(ser)

                    timestamp = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S.%f"
                    )[:-3]

                    writer.writerow(
                        [timestamp] + spectrum
                    )

                    all_samples.append(
                        spectrum
                    )

                    print(
                        f"[{sample_no+1}/{SAMPLES_PER_POSITION}] OK"
                    )

                except Exception as e:

                    print(
                        f"Error: {e}"
                    )

                    sample_no -= 1

                time.sleep(1)

        averages = []

        for channel_index in range(18):

            avg = sum(
                sample[channel_index]
                for sample in all_samples
            ) / len(all_samples)

            averages.append(avg)

        save_average(
            avg_file,
            averages
        )

        print(
            f"\nSaved:"
            f"\n  {raw_file}"
            f"\n  {avg_file}"
        )

    # -----------------------------------------
    # DATASET LOG
    # -----------------------------------------

    log_file = "dataset_log.csv"

    file_exists = os.path.exists(
        log_file
    )

    with open(
        log_file,
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        if not file_exists:

            writer.writerow([
                "Timestamp",
                "Object"
            ])

        writer.writerow([
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            object_name
        ])

    ser.close()

    print(
        "\nDataset collection complete."
    )


if __name__ == "__main__":
    main()