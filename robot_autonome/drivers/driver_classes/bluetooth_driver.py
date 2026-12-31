import asyncio
import threading
from typing import Literal, override

from bleak import BleakClient

from robot_autonome.config_manager import Config
from robot_autonome.drivers.driver import Driver
from robot_autonome.utils import ProcessNames, Command


class BluetoothDriver(Driver):
    """Driver pour la communication Bluetooth BLE avec le robot.

    bleak est asynchrone, contrairement au reste du programme : il tourne donc dans
    une boucle asyncio dédiée, dans un thread séparé.
    """

    def __init__(self, config: Config, process_name: Literal[ProcessNames.TRAJECTORY_CALCULATOR, ProcessNames.RC_CONTROL]):
        """Prépare le client BLE et sa boucle asyncio (RC Control uniquement)."""
        super().__init__(config, process_name)

        if process_name == ProcessNames.RC_CONTROL:
            self.loop = asyncio.new_event_loop()
            self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
            self.thread.start()
            self.client = BleakClient(self.config.protocols.bluetooth.address)

    @override
    def _send_command(self, command: Command) -> bool:
        """Planifie l'envoi de la commande, sans attendre son résultat."""
        asyncio.run_coroutine_threadsafe(self._send_ble(command), self.loop)
        return True

    async def _send_ble(self, command: Command) -> None:
        """Écrit la commande sur la caractéristique GATT, en se connectant si besoin."""
        if not self.client.is_connected: await self.client.connect()
        await self.client.write_gatt_char(self.config.protocols.bluetooth.char_uuid, bytes(command))

    @override
    def stop(self) -> None:
        """Déconnecte le robot, puis arrête la boucle asyncio et son thread."""
        super().stop()
        if self.process_name == ProcessNames.TRAJECTORY_CALCULATOR: return

        # Déconnexion, exécutée dans la boucle asyncio
        future = asyncio.run_coroutine_threadsafe(self.client.disconnect(), self.loop)
        try:
            future.result(timeout=5)
        except Exception as e:
            print(f"Erreur lors de la déconnexion BLE: {e}")

        # Le thread se termine quand sa boucle s'arrête
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
