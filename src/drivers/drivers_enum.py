from enum import Enum

from .driver import Driver
from .driver_classes import SerialDriver, I2CDriver, BluetoothDriver, WifiDriver


class Drivers(Enum):
    value: type[Driver]

    SERIAL = SerialDriver
    I2C = I2CDriver
    BLUETOOTH = BluetoothDriver
    WIFI = WifiDriver
