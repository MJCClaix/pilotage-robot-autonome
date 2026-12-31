from math import sqrt, pi, atan2
from typing import override

import numpy as np
from numba import njit
from numpy.typing import NDArray

from robot_autonome.trajectories.trajectory_strategy import TrajectoryStrategy
from robot_autonome.utils import Position, AllCommandBuffers, CommandBuffer, CommandBufferItem

MAX_FORWARD_SPEED: float = 255.0
MAX_ROTATE_SPEED: float = 255.0

# Distance à la cible à partir de laquelle l'avance ralentit
SLOWDOWN_DISTANCE: float = 255.0
# Écart angulaire (en degrés) à partir duquel la rotation ralentit
SLOWDOWN_ANGLE: float = 30.0
# Nombre de consignes décroissantes dans la zone de ralentissement
SLOWDOWN_STEPS: int = 10


@njit(cache=True, fastmath=True)
def compute_trajectory_core(
    x_target: float,
    y_target: float,
    x_position: float,
    y_position: float,
    current_direction_deg: float,
    rotate_scale: float,
    forward_scale: float,
) -> tuple[
    float, float, float,
    NDArray[np.float64], NDArray[np.float64],
    NDArray[np.float64], NDArray[np.float64],
    float,
]:
    """Noyau de calcul compilé (numba) pour la stratégie TurnThenMove.

    Regroupe plusieurs petits calculs pour réduire l'overhead d'appel et laisser
    numba optimiser un bloc plus gros. La rotation puis l'avance se font à vitesse
    maximale, puis ralentissent à l'approche de l'objectif.

    Retour (dans l'ordre) :
    - target_distance        : distance euclidienne jusqu'à la cible
    - target_direction       : angle vers la cible (radians)
    - delta_angle            : écart angulaire à corriger (radians)
    - rotate_finish_times    : temps de fin de chaque consigne de rotation (secondes)
    - rotate_commands        : consignes de rotation successives (sans le signe)
    - forward_finish_times   : temps de fin de chaque consigne d'avance, rotation comprise (secondes)
    - forward_commands       : consignes d'avance successives
    - angle_sign                   : signe de delta_angle (+1 / -1 / 0)
    """

    # 1) Target distance + direction
    dx = x_target - x_position
    dy = y_target - y_position
    target_distance = sqrt(dx * dx + dy * dy)
    target_direction = atan2(dx, -dy)  # 0° : vers -Y, sens horaire positif

    # 2) Delta angle (alignement vers la cible)
    delta_angle = target_direction - current_direction_deg * pi / 180.0
    delta_angle = (delta_angle + pi) % (2 * pi) - pi

    # Signe (même logique que `calculate_angle_sign`)
    abs_delta_angle = abs(delta_angle)
    angle_sign = delta_angle / abs_delta_angle if abs_delta_angle > 1e-6 else 0.0

    # Pour chaque phase :
    # - command_speed : consigne linéaire en fonction de la distance, bornée à la vitesse maximale
    # - cruise_time   : temps passé à vitesse maximale avant la zone de ralentissement
    # - step_time     : durée d'une consigne, pour que leur somme parcoure exactement la distance restante
    # La décroissance est ensuite discrétisée (la première consigne couvre aussi la vitesse maximale).
    steps = np.arange(SLOWDOWN_STEPS, dtype=np.float64)

    # 3) Rotation
    rotate_finish_times = np.zeros(SLOWDOWN_STEPS)
    rotate_commands = np.zeros(SLOWDOWN_STEPS)
    deg = abs(delta_angle) * 180.0 / pi
    if deg > 5:
        command_speed = MAX_ROTATE_SPEED * min(1.0, deg / SLOWDOWN_ANGLE)
        cruise_time = max(0.0, deg - SLOWDOWN_ANGLE) * rotate_scale / MAX_ROTATE_SPEED
        step_time = 2 * SLOWDOWN_ANGLE * rotate_scale / (MAX_ROTATE_SPEED * (SLOWDOWN_STEPS + 1))
        rotate_finish_times = cruise_time + step_time * (steps + 1)
        rotate_commands = command_speed * (1 - steps / SLOWDOWN_STEPS)

    # 4) Avance, après la rotation
    forward_finish_times = np.zeros(SLOWDOWN_STEPS)
    forward_commands = np.zeros(SLOWDOWN_STEPS)
    if target_distance >= 10:
        command_speed = MAX_FORWARD_SPEED * min(1.0, target_distance / SLOWDOWN_DISTANCE)
        cruise_time = max(0.0, target_distance - SLOWDOWN_DISTANCE) * forward_scale / MAX_FORWARD_SPEED
        step_time = 2 * SLOWDOWN_DISTANCE * forward_scale / (MAX_FORWARD_SPEED * (SLOWDOWN_STEPS + 1))
        forward_finish_times = rotate_finish_times[-1] + cruise_time + step_time * (steps + 1)
        forward_commands = command_speed * (1 - steps / SLOWDOWN_STEPS)

    return (
        target_distance,
        target_direction,
        delta_angle,
        rotate_finish_times,
        rotate_commands,
        forward_finish_times,
        forward_commands,
        angle_sign
    )


class TurnThenMoveStrategy(TrajectoryStrategy):
    """Stratégie classique : rotation d'abord, puis avance (séquentiel).

    Cette stratégie tourne d'abord le robot pour l'aligner avec la cible,
    puis l'avance tout droit sans translation latérale.
    """

    @override
    def compute(
        self,
        target_position: Position,
        robot_position: Position,
    ) -> AllCommandBuffers:
        """Implémentation avec rotation séquentielle puis avance."""
        forward_buffer: CommandBuffer = []
        translate_buffer: CommandBuffer = []
        rotate_buffer: CommandBuffer = []

        # noinspection bad-argument-type
        (
            target_distance,
            target_direction,
            delta_angle,
            rotate_finish_times,
            rotate_commands,
            forward_finish_times,
            forward_commands,
            angle_sign,
        ) = compute_trajectory_core(
            float(target_position.x),
            float(target_position.y),
            float(robot_position.x),
            float(robot_position.y),
            float(robot_position.direction),
            float(self.config.movement_coeff.rotate),
            float(self.config.movement_coeff.forward),
        )

        # Construction des buffers : d'abord rotation, puis avance
        # Rotation d'abord si l'angle delta est significatif
        for finish_time, command in zip(rotate_finish_times.tolist(), rotate_commands.tolist()):
            rotate_buffer.append(CommandBufferItem(finish_time=finish_time, command=command * angle_sign))
        forward_buffer.append(CommandBufferItem(finish_time=float(rotate_finish_times[-1]), command=0))

        # Puis avance après la rotation (décalée temporellement)
        for finish_time, command in zip(forward_finish_times.tolist(), forward_commands.tolist()):
            forward_buffer.append(CommandBufferItem(finish_time=finish_time, command=command))

        self.logger.debug(
            f"""Stratégie {self.strategy_name}:
               target position : {target_position.x} {target_position.y}
               target distance : {target_distance}
               delta angle : {delta_angle}
               buffer rotate  : {rotate_buffer}
               buffer forward : {forward_buffer}"""
        )

        return AllCommandBuffers(
            forward=forward_buffer,
            translate=translate_buffer,
            rotate=rotate_buffer,
        )

    @property
    @override
    def strategy_name(self) -> str:
        return "TurnThenMove"
