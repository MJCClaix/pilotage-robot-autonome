from abc import ABC, abstractmethod
from dataclasses import dataclass

import time

from loguru import logger

from src.utils import Position, AllCommandBuffers
from src.config_manager import MovementCoeffConfig


@dataclass
class StrategyConfig:
    """Configuration pour les stratégies de trajectoire.

    Contient les paramètres de mouvement nécessaires aux stratégies.
    """
    movement_coeff: MovementCoeffConfig
    rc_control_dt: float


class TrajectoryStrategy(ABC):
    """Classe abstraite pour les stratégies de calcul de trajectoire.

    Chaque stratégie implémente son propre algorithme pour planifier
    une trajectoire du robot vers une cible.
    """

    def __init__(self, config: StrategyConfig) -> None:
        """Initialise la stratégie avec sa configuration.

        Args:
            config: Configuration de la stratégie (coefficients, facteurs, etc.)
        """
        self.config = config
        self.previous_time = time.time()
        self.logger = logger.bind(cls=self.__class__.__name__)

    @abstractmethod
    def compute(
        self,
        target_position: Position,
        robot_position: Position,
    ) -> AllCommandBuffers:
        """Calcule les buffers de commandes pour atteindre la cible.

        Args:
            target_position: Position cible (x, y, direction)
            robot_position: Position courante du robot

        Returns:
            AllCommandBuffers contenant les buffers forward, translate, rotate
        """
        pass

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Nom explicite de la stratégie pour les logs."""
        pass
