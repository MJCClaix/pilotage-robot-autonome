from typing import override

import numpy as np
from numba import njit
from numpy.typing import NDArray

from src.utils import Position, AllCommandBuffers, CommandBuffer, CommandBufferItem
from ..trajectory_strategy import TrajectoryStrategy

DEBUG = False

MAX_FORWARD_SPEED: float = 100.0
MAX_TRANSLATE_SPEED: float = 100.0

# Distance à la cible, sur chaque axe, à partir de laquelle le robot ralentit
SLOWDOWN_DISTANCE: float = 100.0
# Nombre de consignes décroissantes dans la zone de ralentissement
SLOWDOWN_STEPS: int = 10


@njit(cache=True, fastmath=True)
def compute_trajectory_core(
        x_target: float,
        y_target: float,
        x_position: float,
        y_position: float,
        forward_scale: float,
        translate_scale: float,
) -> tuple[
    float, float,
    NDArray[np.float64], NDArray[np.float64],
    NDArray[np.float64], NDArray[np.float64],
    float, float,
]:
    """Noyau de calcul compilé (numba) pour la stratégie ForwardAndTranslate.

    Calcule les consignes, leurs temps de fin et les directions pour les axes forward et
    translate. Chaque axe avance à vitesse maximale, puis ralentit dans SLOWDOWN_DISTANCE.

    Retour (dans l'ordre) :
        abs_dx, abs_dy              : distances absolues à la cible
        forward_finish_times        : temps de fin de chaque consigne forward (s)
        translate_finish_times      : temps de fin de chaque consigne translate (s)
        forward_commands            : consignes forward successives (sans le signe)
        translate_commands          : consignes translate successives (sans le signe)
        x_dir                       : signe de la direction vers la cible en X (+1 / -1)
        y_dir                       : signe de la direction vers la cible en Y (+1 / -1)
    """

    dx = x_target - x_position
    dy = y_position - y_target

    # Consigne linéaire en fonction de la distance, bornée à la vitesse maximale
    translate_command_speed = MAX_TRANSLATE_SPEED * min(1.0, abs(dx) / SLOWDOWN_DISTANCE)
    forward_command_speed = MAX_FORWARD_SPEED * min(1.0, abs(dy) / SLOWDOWN_DISTANCE)

    # Temps passé à vitesse maximale avant la zone de ralentissement
    translate_cruise_time = max(0.0, abs(dx) - SLOWDOWN_DISTANCE) * translate_scale / MAX_TRANSLATE_SPEED
    forward_cruise_time = max(0.0, abs(dy) - SLOWDOWN_DISTANCE) * forward_scale / MAX_FORWARD_SPEED

    # Durée d'une consigne, pour que leur somme parcoure exactement la distance restante
    translate_step_time = 2 * SLOWDOWN_DISTANCE * translate_scale / (MAX_TRANSLATE_SPEED * (SLOWDOWN_STEPS + 1))
    forward_step_time = 2 * SLOWDOWN_DISTANCE * forward_scale / (MAX_FORWARD_SPEED * (SLOWDOWN_STEPS + 1))

    # Discrétisation de la décroissance (la première consigne couvre aussi la vitesse maximale)
    steps = np.arange(SLOWDOWN_STEPS, dtype=np.float64)
    translate_finish_times = translate_cruise_time + translate_step_time * (steps + 1)
    translate_commands = translate_command_speed * (1 - steps / SLOWDOWN_STEPS)
    forward_finish_times = forward_cruise_time + forward_step_time * (steps + 1)
    forward_commands = forward_command_speed * (1 - steps / SLOWDOWN_STEPS)

    x_dir = dx / max(abs(dx), 1e-4)
    y_dir = dy / max(abs(dy), 1e-4)

    return (
        abs(dx),
        abs(dy),
        forward_finish_times,
        translate_finish_times,
        forward_commands,
        translate_commands,
        x_dir,
        y_dir,
    )


class ForwardAndTranslate(TrajectoryStrategy):
    """Stratégie moderne : mouvement mixte simultané.

    Cette stratégie calcule les mouvements d'avance et de translation indépendamment
    et les exécute simultanément pour un mouvement plus naturel et rapide.
    """

    @override
    def compute(
        self,
        target_position: Position,
        robot_position: Position,
    ) -> AllCommandBuffers:
        """Implémentation avec axes indépendants (forward + translate simultanés)."""

        forward_buffer: CommandBuffer = []
        translate_buffer: CommandBuffer = []
        rotate_buffer: CommandBuffer = []

        # noinspection bad-argument-type
        (
            abs_dx,
            abs_dy,
            forward_finish_times,
            translate_finish_times,
            forward_commands,
            translate_commands,
            x_dir,
            y_dir,
        ) = compute_trajectory_core(
            float(target_position.x),
            float(target_position.y),
            float(robot_position.x),
            float(robot_position.y),
            float(self.config.movement_coeff.forward),
            float(self.config.movement_coeff.translate),
        )

        # Construction des buffers simultanément (mouvement mixte)
        for finish_time, command in zip(translate_finish_times.tolist(), translate_commands.tolist()):
            translate_buffer.append(CommandBufferItem(finish_time=finish_time, command=command * x_dir))

        for finish_time, command in zip(forward_finish_times.tolist(), forward_commands.tolist()):
            forward_buffer.append(CommandBufferItem(finish_time=finish_time, command=command * y_dir))

        if DEBUG:
            self.logger.debug(
                f"""Stratégie {self.strategy_name}:
                   target position : {target_position.x} {target_position.y}
                   distance X     : {abs_dx}
                   distance Y     : {abs_dy}
                   direction X    : {x_dir}
                   direction Y    : {y_dir}
                   buffer forward : {forward_buffer}
                   buffer translate: {translate_buffer}"""
            )

        return AllCommandBuffers(
            forward=forward_buffer,
            translate=translate_buffer,
            rotate=rotate_buffer,
        )

    @property
    @override
    def strategy_name(self) -> str:
        return "MixedMovement"
