try:
    import qwiic_as7265x
    has_library = True
except ImportError:
    has_library = False

class Spectrometer:
    def __init__(self):
        self.sensor = None
        self.connected = False
        
        if has_library:
            print(">>> Initializing AS7265x Spectrometer... <<<")
            self.sensor = qwiic_as7265x.QwiicAS7265x()
            if self.sensor.begin():
                print(">>> Spectrometer Online! <<<")
            else:
                print(">>> ERROR: AS7265x not detected on I2C bus. Check wiring. <<<")
        else:
            print(">>> ERROR: sparkfun-qwiic-as7265x library not installed. <<<")
            print(">>> Run: pip install sparkfun-qwiic-as7265x <<<")

    def get_data(self):
        """Returns the 18-channel spectral data."""
        if not self.connected:
            return {"error": "Spectrometer not connected. Did it fail to initialize?"}
            
        try:
            # Trigger a reading
            self.sensor.take_measurements()
            
            # Retrieve calibrated readings for all 18 bands (must be lowercase!)
            readings = [
                self.sensor.get_calibrated_a(), self.sensor.get_calibrated_b(),
                self.sensor.get_calibrated_c(), self.sensor.get_calibrated_d(),
                self.sensor.get_calibrated_e(), self.sensor.get_calibrated_f(),
                self.sensor.get_calibrated_g(), self.sensor.get_calibrated_h(),
                self.sensor.get_calibrated_i(), self.sensor.get_calibrated_j(),
                self.sensor.get_calibrated_k(), self.sensor.get_calibrated_l(),
                self.sensor.get_calibrated_r(), self.sensor.get_calibrated_s(),
                self.sensor.get_calibrated_t(), self.sensor.get_calibrated_u(),
                self.sensor.get_calibrated_v(), self.sensor.get_calibrated_w()
            ]
            
            return {
                'status': 'online',
                'readings': readings
            }
        except Exception as e:
            return {"error": f"Error reading from spectrometer: {e}"}
