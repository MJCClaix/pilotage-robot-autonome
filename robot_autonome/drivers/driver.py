from abc import ABC, abstractmethod
from typing import Literal, cast

from loguru import logger
from redis import StrictRedis
from redis.client import Pipeline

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
                self.read_redis_data = self._read_redis_data

    def _read_redis_data(self) -> tuple[Position, Position | None]:
        with self.redis.pipeline() as pipe:
            return self._get_robot_position(pipe), self._get_target_position(pipe)

    @staticmethod
    def _get_target_position(pipe: Pipeline) -> Position | None:
        """Récupère la position cible depuis Redis.

        Returns:
            Position cible, ou None si elle est absente ou incomplète.
        """
        pipe.get("target_x")
        pipe.get("target_y")
        pipe.get("target_direction")
        target_pos = pipe.execute()

        raw_x = target_pos[0]
        raw_y = target_pos[1]
        raw_direction = target_pos[2]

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

    @staticmethod
    def _get_robot_position(pipe: Pipeline) -> Position:
        """Récupère la position courante du robot depuis Redis.

        Returns:
            Position courante du robot.

        Raises:
            ValueError: Si une des clés de position est absente de Redis.
        """
        pipe.get("robot_x")
        pipe.get("robot_y")
        pipe.get("robot_direction")
        robot_pos = pipe.execute()

        raw_x = robot_pos[0]
        raw_y = robot_pos[1]
        raw_direction = robot_pos[2]

        if None in [raw_x, raw_y, raw_direction]:
            raise ValueError("Position ou direction absente de Redis")

        return Position(x=float(raw_x), y=float(raw_y), direction=float(raw_direction))

    def stop(self) -> None:
        """Arrête le driver : ferme la connexion Redis."""
        self.redis.close()

    def has_target(self) -> bool:
        """Indique si une cible complète est présente dans Redis."""
        with self.redis.pipeline() as pipe:
            return self._get_target_position(pipe) is not None
