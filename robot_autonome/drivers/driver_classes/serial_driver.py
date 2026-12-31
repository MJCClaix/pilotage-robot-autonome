from typing import override

import serial
from serial import Serial

from robot_autonome.config_manager import Config
from robot_autonome.drivers.driver import Driver
from robot_autonome.utils import Command


class SerialDriver(Driver):
    """Driver pour la communication série (UART/USB) avec le robot."""

    def __init__(self, config: Config):
        """Ouvre le port série."""
        super().__init__(config)
        self.logger.info("Initialisation du bus série...")
        self.serial_bus = Serial(port=self.config.protocols.serial.port_name, baudrate=self.config.protocols.serial.baud_rate, parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE, bytesize=serial.EIGHTBITS, timeout=self.config.protocols.serial.timeout, )
        self.logger.info("Bus série initialisé.")

    @override
    def send_command(self, command: Command) -> bool:
        """Écrit la commande sur le port série."""
        self.serial_bus.write(bytes(command))
        return True

    @override
    def stop(self) -> None:
        """Ferme la connexion Redis et le port série."""
        super().stop()
        self.serial_bus.close()
