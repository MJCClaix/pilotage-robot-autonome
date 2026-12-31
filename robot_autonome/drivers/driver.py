from abc import ABC, abstractmethod
from typing import Literal, cast

from loguru import logger
from redis import StrictRedis

from robot_autonome.config_manager import Config
from robot_autonome.utils import ProcessNames, Position, Command


class Driver(ABC):
    """Classe abstraite pour gérer la communication avec le robot et l'accès à Redis.

    Les méthodes publiques dépendent du processus appelant et sont assignées dans
    __init__ ; appeler celle d'un autre processus lève AttributeError :
        RC_CONTROL            : send_command
        TRAJECTORY_CALCULATOR : get_robot_position, get_target_position
    """
    def __init__(self, config: Config, process_name: Literal[ProcessNames.TRAJECTORY_CALCULATOR, ProcessNames.RC_CONTROL]):
        """Ouvre la connexion Redis et expose les méthodes du processus appelant.

        Args:
            config: Configuration globale du système.
            process_name: Processus qui utilise le driver.
        """
        self.config = config
        self.process_name = process_name
        self.logger = logger.bind(cls=self.__class__.__name__)

        self.redis = StrictRedis(host=config.redis.host, port=config.redis.port, db=config.redis.db,
                                 decode_responses=True)

        match process_name:
            case ProcessNames.RC_CONTROL:
                self.send_command = self._send_command
            case ProcessNames.TRAJECTORY_CALCULATOR:
                self.get_robot_position = self._get_robot_position
                self.get_target_position = self._get_target_position

    def _get_target_position(self) -> Position | None:
        """Récupère la position cible depuis Redis.

        Returns:
            Position cible, ou None si elle est absente ou incomplète.
        """
        raw_x = cast(str | None, self.redis.get("target_x"))
        raw_y = cast(str | None, self.redis.get("target_y"))
        raw_direction = cast(str | None, self.redis.get("target_direction"))

        x = float(raw_x) if raw_x is not None else None
        y = float(raw_y) if raw_y is not None else None
        direction = float(raw_direction) if raw_direction is not None else None
        return Position(x=cast(float, x), y=cast(float, y), direction=cast(float, direction)) if None not in [x, y, direction] else None

    @abstractmethod
    def _send_command(self, command: Command) -> bool:
        """Envoie une commande de mouvement au robot.

        Args:
            command: Commande à envoyer.

        Returns:
            True si le robot est toujours actif, False sinon.
        """
        ...

    def _get_robot_position(self) -> Position:
        """Récupère la position courante du robot depuis Redis.

        Returns:
            Position courante du robot.

        Raises:
            ValueError: Si une des clés de position est absente de Redis.
        """
        raw_x = cast(str | None, self.redis.get("robot_x"))
        raw_y = cast(str | None, self.redis.get("robot_y"))
        raw_direction = cast(str | None, self.redis.get("robot_direction"))

        if None in [raw_x, raw_y, raw_direction]:
            raise ValueError("Position ou direction absente de Redis")

        return Position(x=float(cast(str, raw_x)), y=float(cast(str, raw_y)), direction=float(cast(str, raw_direction)))

    def stop(self) -> None:
        """Arrête le driver : ferme la connexion Redis."""
        self.redis.close()

    def has_target(self) -> bool:
        """Indique si une cible complète est présente dans Redis."""
        return self._get_target_position() is not None
