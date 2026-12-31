import socket
import struct
from binascii import crc_hqx
from typing import Literal, override

from robot_autonome.config_manager import Config
from robot_autonome.drivers.driver import Driver
from robot_autonome.utils import ProcessNames, Command

SYNC = b"\xaa\x55"  # octets de début de trame
DEVICE_ID = 0x52  # destinataire des trames (le robot)
ACK_SIZE = 5  # en octets
ACK_TIMEOUT = 1.0  # en secondes


class WifiDriver(Driver):
    """Driver pour la communication Wi-Fi TCP avec le robot.

    Trame envoyée (12 octets, big-endian) :
        AA 55 | destinataire | séquence | forward (int16) | translate (int16) | rotate (int16) | CRC-16
    ACK reçu (5 octets) :
        AA 55 | séquence | CRC-16
    """

    def __init__(self, config: Config, process_name: Literal[ProcessNames.TRAJECTORY_CALCULATOR, ProcessNames.RC_CONTROL]):
        """Se connecte au robot en TCP (RC Control uniquement)."""
        super().__init__(config, process_name)

        if process_name == ProcessNames.RC_CONTROL:
            self.sequence = 0
            self.tcp_client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.tcp_client.connect((self.config.protocols.wifi.host, config.protocols.wifi.port))
            self.tcp_client.settimeout(ACK_TIMEOUT)
            self.ack_reader = self.tcp_client.makefile("rb")

    @staticmethod
    def _build_frame(body: bytes) -> bytes:
        """Ajoute la synchro et le CRC-16/CCITT-FALSE (calculé sur body) autour de body."""
        return SYNC + body + struct.pack(">H", crc_hqx(body, 0xFFFF))

    @override
    def _send_command(self, command: Command) -> bool:
        """Envoie la commande et attend l'ACK du robot.

        Raises:
            ConnectionError: Si l'ACK est absent ou incorrect.
            TimeoutError: Si le robot ne répond pas avant ACK_TIMEOUT.
        """
        self.tcp_client.sendall(self._build_frame(struct.pack(
            ">BBhhh", DEVICE_ID, self.sequence, int(command.forward), int(command.translate), int(command.rotate),
        )))

        if self.ack_reader.read(ACK_SIZE) != self._build_frame(bytes([self.sequence])):
            raise ConnectionError("ACK absent ou incorrect")

        # Le numéro de séquence tient sur un octet
        self.sequence = (self.sequence + 1) % 256
        return True

    @override
    def stop(self) -> None:
        """Ferme les connexions Redis et TCP."""
        super().stop()
        if self.process_name == ProcessNames.RC_CONTROL:
            self.tcp_client.shutdown(socket.SHUT_RDWR)
            self.ack_reader.close()
            self.tcp_client.close()
