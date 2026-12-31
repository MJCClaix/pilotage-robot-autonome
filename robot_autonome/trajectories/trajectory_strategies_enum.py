from enum import Enum

from robot_autonome.trajectories.strategy_classes import TurnThenMoveStrategy, ForwardAndTranslate
from robot_autonome.trajectories.trajectory_strategy import TrajectoryStrategy


class TrajectoryStrategies(Enum):
    """Énumération des stratégies de trajectoire disponibles."""
    value: type[TrajectoryStrategy]

    # Rotation vers la cible, puis avance
    TURN_THEN_MOVE = TurnThenMoveStrategy

    # Avance et translation simultanées, sans rotation
    FORWARD_AND_TRANSLATE = ForwardAndTranslate
