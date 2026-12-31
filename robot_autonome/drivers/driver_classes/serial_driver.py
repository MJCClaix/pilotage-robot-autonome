from typing import Literal, override

import serial
from serial import Serial

from robot_autonome.config_manager import Config
from robot_autonome.drivers.driver import Driver
from robot_autonome.utils import ProcessNames, Command


class SerialDriver(Driver):
    """Driver pour la communication série (UART/USB) avec le robot."""

    def __init__(self, config: Config, process_name: Literal[ProcessNames.TRAJECTORY_CALCULATOR, ProcessNames.RC_CONTROL]):
        """Ouvre le port série (RC Control uniquement)."""
        super().__init__(config, process_name)

        if process_name == ProcessNames.RC_CONTROL:
            self.logger.info("Initialisation du bus série...")
            self.serial_bus = Serial(
                port=config.protocols.serial.port_name,
                baudrate=config.protocols.serial.baud_rate,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS,
                timeout=config.protocols.serial.timeout,
            )
            self.logger.info("Bus série initialisé.")

    @override
    def _send_command(self, command: Command) -> bool:
        """Écrit la commande sur le port série."""
        self.serial_bus.write(bytes(command))
        return True

    @override
    def stop(self):
        """Ferme la connexion Redis et le port série."""
        super().stop()
        if self.process_name == ProcessNames.RC_CONTROL: self.serial_bus.close()
