from multiprocessing.managers import SyncManager

from robot_autonome.config_manager import Config
from robot_autonome.drivers import Driver


class RobotManager(SyncManager):
    """Manager hébergeant les variables partagées et le driver."""

    def create_driver(self, config: Config) -> Driver:
        """Crée le driver dans le processus du manager et retourne un proxy vers lui.

        Déclarée ici pour le typage uniquement : RobotManager.register() la remplace
        par la vraie méthode, et doit être appelé avant start().

        Args:
            config: Configuration globale du système.

        Returns:
            Proxy vers le driver, qui ne donne accès qu'à ses méthodes publiques.
        """
        raise NotImplementedError