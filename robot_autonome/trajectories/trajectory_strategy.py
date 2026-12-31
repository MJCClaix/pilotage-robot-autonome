from abc import ABC, abstractmethod
from dataclasses import dataclass

from loguru import logger

from robot_autonome.config_manager import MovementCoeffConfig
from robot_autonome.utils import Position, AllCommandBuffers


@dataclass
class StrategyConfig:
    """Configuration des stratégies de trajectoire.

    Attributes:
        movement_coeff: Coefficients de mouvement de chaque axe.
        rc_control_dt: Pause entre deux itérations de RC Control (en secondes).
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
            config: Configuration de la stratégie.
        """
        self.config = config
        self.logger = logger.bind(cls=self.__class__.__name__)

    @abstractmethod
    def compute(
        self,
        target_position: Position,
        robot_position: Position,
    ) -> AllCommandBuffers:
        """Calcule les buffers de commandes pour atteindre la cible.

        Args:
            target_position: Position cible.
            robot_position: Position courante du robot.

        Returns:
            Buffers de commandes des trois axes.
        """
        pass

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Nom de la stratégie, affiché dans les logs."""
        pass
