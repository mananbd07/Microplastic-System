from mpu6050 import mpu6050

class IMU:
    def __init__(self, address=0x68):
        self.sensor = None
        try:
            self.sensor = mpu6050(address)
            print(">>> IMU Online. <<<")
        except Exception as e:
            print(f">>> WARNING: IMU Offline or not detected: {e} <<<")

    def get_data(self):
        if self.sensor:
            try:
                accel_data = self.sensor.get_accel_data()
                return {
                    'x': round(accel_data['x'], 2),
                    'y': round(accel_data['y'], 2),
                    'z': round(accel_data['z'], 2)
                }
            except Exception as e:
                print(f"IMU Read Error: {e}")
        return None
