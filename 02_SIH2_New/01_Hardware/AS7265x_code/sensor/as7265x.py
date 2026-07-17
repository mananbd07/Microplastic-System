import smbus2
import time
from config import I2C_BUS, AS7265X_ADDR

# Physical registers
STATUS_REG = 0x00
WRITE_REG = 0x01
READ_REG = 0x02


class AS7265X:
    def __init__(self):
        self.bus = smbus2.SMBus(I2C_BUS)
        self.addr = AS7265X_ADDR

    # -----------------------------
    # LOW LEVEL FUNCTIONS
    # -----------------------------
    def _read_status(self):
        return self.bus.read_byte_data(self.addr, STATUS_REG)

    def _virtual_write(self, reg, value):
        while self._read_status() & 0x02:
            time.sleep(0.001)

        self.bus.write_byte_data(self.addr, WRITE_REG, reg | 0x80)

        while self._read_status() & 0x02:
            time.sleep(0.001)

        self.bus.write_byte_data(self.addr, WRITE_REG, value)

    def _virtual_read(self, reg):
        while self._read_status() & 0x02:
            time.sleep(0.001)

        self.bus.write_byte_data(self.addr, WRITE_REG, reg)

        while not (self._read_status() & 0x01):
            time.sleep(0.001)

        return self.bus.read_byte_data(self.addr, READ_REG)

    # -----------------------------
    # SENSOR CONTROL
    # -----------------------------
    def init_sensor(self):
        print("Initializing AS7265x sensor...")

        # Reset
        self._virtual_write(0x04, 0x80)
        time.sleep(1)

        # Balanced integration time
        self._virtual_write(0x05, 150)

        # Max gain
        self._virtual_write(0x06, 0x03)

        # Turn ON LED
        self._virtual_write(0x07, 0x08)

        # LED stabilization
        time.sleep(0.5)

        # Continuous mode
        self._virtual_write(0x04, 0x02)

        print("Sensor initialized (STABLE optimized mode).")

    def data_ready(self):
        status = self._virtual_read(0x04)
        return (status & 0x02) != 0

    def wait_for_data(self):
        timeout = 0
        while not self.data_ready():
            time.sleep(0.02)
            timeout += 1
            if timeout > 300:  # ~6 seconds
                print("Timeout waiting for data")
                return False
        return True

    # -----------------------------
    # BANK SWITCHING
    # -----------------------------
    def set_bank(self, bank):
        mode = 0x02
        self._virtual_write(0x04, (mode & 0x03) | (bank << 2))
        time.sleep(0.1)

    # -----------------------------
    # DATA READING
    # -----------------------------
    def read_channel(self, high_reg, low_reg):
        high = self._virtual_read(high_reg)
        low = self._virtual_read(low_reg)
        return (high << 8) | low

    def read_bank(self):
        return [
            self.read_channel(0x08, 0x09),
            self.read_channel(0x0A, 0x0B),
            self.read_channel(0x0C, 0x0D),
            self.read_channel(0x0E, 0x0F),
            self.read_channel(0x10, 0x11),
            self.read_channel(0x12, 0x13),
        ]

    def read_all_channels(self):
        samples = 5
        accum = [0] * 18

        for _ in range(samples):

            # BANK 0
            self.set_bank(0)
            if not self.wait_for_data():
                return None
            data0 = self.read_bank()

            # BANK 1
            self.set_bank(1)
            if not self.wait_for_data():
                return None
            data1 = self.read_bank()

            # BANK 2
            self.set_bank(2)
            if not self.wait_for_data():
                return None
            data2 = self.read_bank()

            full = data0 + data1 + data2

            for i in range(18):
                accum[i] += full[i]

        # Average
        for i in range(18):
            accum[i] //= samples

        labels = list("ABCDEFGHIJKLMNOPQR")
        return dict(zip(labels, accum))
