import time
from typing import cast, Optional, override

from robot_autonome.trajectories import TrajectoryStrategy, StrategyConfig
from robot_autonome.utils import LoggerUtils
from robot_autonome.utils import Position, ProcessNames, AllCommandBuffers
from ..robot_process import RobotProcess, SharedResources, ProcessConfig


class TrajectoryCalculatorProcess(RobotProcess):
    """Processus de calcul de trajectoire.

    Lit la position du robot et la cible, calcule les buffers de commandes
    à appliquer pour atteindre la cible.
    """

    def __init__(self, shared: SharedResources, config: ProcessConfig, strategy_class: type[TrajectoryStrategy]) -> None:
        super().__init__(shared, config, daemon=True)
        self._robot_position: Optional[Position] = None
        self._strategy_class = strategy_class
        self._strategy: Optional[TrajectoryStrategy] = None

    @override
    @property
    def process_name(self) -> ProcessNames:
        return ProcessNames.TRAJECTORY_CALCULATOR

    @override
    @property
    def exit_code_on_error(self) -> int:
        return 1

    @property
    def robot_position(self) -> Position:
        assert self._robot_position is not None
        return self._robot_position

    @robot_position.setter
    def robot_position(self, position: Position) -> None:
        self._robot_position = position

    @property
    def strategy(self) -> TrajectoryStrategy:
        """Stratégie de trajectoire initialisée lazily."""
        if self._strategy is None:
            # Initialisation paresseuse : instanciation à la première utilisation
            strategy_config = StrategyConfig(
                movement_coeff=self.config.movement_coeff,
                rc_control_dt=self.config.others.rc_control_dt,
            )
            self._strategy = self._strategy_class(strategy_config)
            self.logger.info(f"Stratégie de trajectoire initialisée : {cast(TrajectoryStrategy, self._strategy).strategy_name}")

        return cast(TrajectoryStrategy, self._strategy)

    def _update_command_buffers(self, command_buffers: AllCommandBuffers) -> None:
        """Écrit les buffers de commandes dans le partage multiprocessing."""
        with self.shared.command_buffers_lock:
            self.shared.command_buffers.clear()
            self.shared.command_buffers.update(command_buffers.asdict())

    def _planify_trajectory(self, target_position: Position,) -> AllCommandBuffers:
        """Calcule les buffers de commandes via la stratégie configurée."""
        return self.strategy.compute(
            target_position=target_position,
            robot_position=self.robot_position,
        )

    @override
    def stop(self) -> None:
        self.shared.stop_event.set()
        self.driver.stop()

    @override
    def _run_impl(self) -> None:
        while not self.shared.stop_event.is_set():
            time.sleep(0.02)

            target_position = self.driver.get_target_position()
            if target_position is None:
                continue

            try:
                self.robot_position = self.driver.get_robot_position()
            except ValueError as e:
                self.logger.error(LoggerUtils.format_traceback(e))
                continue

            command_buffers = self._planify_trajectory(target_position)

            self._update_command_buffers(command_buffers)
