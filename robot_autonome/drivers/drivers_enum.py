from enum import Enum

from robot_autonome.drivers.driver import Driver
from robot_autonome.drivers.driver_classes import SerialDriver, I2CDriver, BluetoothDriver, WifiDriver


class Drivers(Enum):
    """Énumération des drivers de communication disponibles."""
    value: type[Driver]

    SERIAL = SerialDriver
    I2C = I2CDriver
    BLUETOOTH = BluetoothDriver
    WIFI = WifiDriver
