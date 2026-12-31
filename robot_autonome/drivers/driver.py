from abc import ABC, abstractmethod
from typing import cast

from loguru import logger
from redis import StrictRedis
from redis.client import Pipeline

from robot_autonome.config_manager import Config
from robot_autonome.utils import Position, Command


class Driver(ABC):
    """Classe abstraite pour gérer la communication avec le robot et l'accès à Redis.

    Dans le programme principal, une seule instance est créée, dans le processus de
    RobotManager. Les autres processus appellent ses méthodes publiques via un proxy,
    parfois en même temps : chacun est servi par son propre thread.
    """
    def __init__(self, config: Config):
        """Prépare la connexion Redis.

        Args:
            config: Configuration globale du système.
        """
        self.config = config

        self.logger = logger.bind(cls=self.__class__.__name__)
        self.redis = StrictRedis(host=self.config.redis.host, port=self.config.redis.port, db=self.config.redis.db, decode_responses=True)

    def read_redis_data(self) -> tuple[Position, Position | None]:
        """Lit la position du robot et la cible dans Redis.

        Returns:
            Position courante du robot, et position cible ou None si elle est
            absente ou incomplète.

        Raises:
            ValueError: Si une des clés de position du robot est absente de Redis.
        """
        with self.redis.pipeline() as pipe:
            return self._get_robot_position(pipe), self._get_target_position(pipe)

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
    def send_command(self, command: Command) -> bool:
        """Envoie une commande de mouvement au robot.

        Args:
            command: Commande à envoyer.

        Returns:
            True si le robot est toujours actif, False sinon.
        """
        ...

    def stop(self) -> None:
        """Arrête le driver : ferme la connexion Redis."""
        self.redis.close()

    def has_target(self) -> bool:
        """Indique si une cible complète est présente dans Redis."""
        with self.redis.pipeline() as pipe:
            return self._get_target_position(pipe) is not None
