from math import cos, pi, sin
from typing import override

import numpy as np
from numba import njit
from numpy.typing import NDArray

from robot_autonome.trajectories.trajectory_strategy import TrajectoryStrategy
from robot_autonome.utils import Position, AllCommandBuffers, CommandBuffer, CommandBufferItem

# Commande maximale envoyée sur chaque axe
MAX_FORWARD_SPEED: float = 255.0
MAX_TRANSLATE_SPEED: float = 255.0

# Distance à la cible, sur chaque axe, à partir de laquelle le robot ralentit
SLOWDOWN_DISTANCE: float = 255.0
# Nombre de consignes décroissantes dans la zone de ralentissement
SLOWDOWN_STEPS: int = 10


@njit(cache=True, fastmath=True)
def compute_trajectory_core(
        x_target: float,
        y_target: float,
        x_position: float,
        y_position: float,
        current_direction_deg: float,
        forward_scale: float,
        translate_scale: float,
) -> tuple[
    float, float,
    NDArray[np.float64], NDArray[np.float64],
    NDArray[np.float64], NDArray[np.float64],
    float, float,
]:
    """Noyau de calcul compilé (numba) pour la stratégie ForwardAndTranslate.

    Calcule les consignes, leurs temps de fin et leur signe pour les axes forward et
    translate. Chaque axe avance à vitesse maximale, puis ralentit dans SLOWDOWN_DISTANCE.

    Retour (dans l'ordre) :
        abs_forward_distance        : distance absolue à la cible sur l'axe forward du robot
        abs_translate_distance      : distance absolue à la cible sur l'axe translate du robot
        forward_finish_times        : temps de fin de chaque consigne forward (s)
        translate_finish_times      : temps de fin de chaque consigne translate (s)
        forward_commands            : consignes forward successives (sans le signe)
        translate_commands          : consignes translate successives (sans le signe)
        forward_dir                 : signe de la consigne forward (+1 / -1)
        translate_dir               : signe de la consigne translate (+1 / -1)
    """

    # Écart à la cible dans le repère de la piste
    dx = x_target - x_position
    dy = y_position - y_target

    # Projection dans le repère du robot (0° : vers -Y, sens horaire positif)
    direction = current_direction_deg * pi / 180.0
    forward_distance = dx * sin(direction) + dy * cos(direction)
    translate_distance = dx * cos(direction) - dy * sin(direction)
    abs_forward_distance = abs(forward_distance)
    abs_translate_distance = abs(translate_distance)

    # Consigne linéaire en fonction de la distance, bornée à la vitesse maximale
    translate_command_speed = MAX_TRANSLATE_SPEED * min(1.0, abs_translate_distance / SLOWDOWN_DISTANCE)
    forward_command_speed = MAX_FORWARD_SPEED * min(1.0, abs_forward_distance / SLOWDOWN_DISTANCE)

    # Temps passé à vitesse maximale avant la zone de ralentissement
    translate_cruise_time = max(0.0, abs_translate_distance - SLOWDOWN_DISTANCE) * translate_scale / MAX_TRANSLATE_SPEED
    forward_cruise_time = max(0.0, abs_forward_distance - SLOWDOWN_DISTANCE) * forward_scale / MAX_FORWARD_SPEED

    # Durée d'une consigne, pour que leur somme parcoure exactement la distance restante
    translate_step_time = 2 * SLOWDOWN_DISTANCE * translate_scale / (MAX_TRANSLATE_SPEED * (SLOWDOWN_STEPS + 1))
    forward_step_time = 2 * SLOWDOWN_DISTANCE * forward_scale / (MAX_FORWARD_SPEED * (SLOWDOWN_STEPS + 1))

    # Discrétisation de la décroissance (la première consigne couvre aussi la vitesse maximale)
    steps = np.arange(SLOWDOWN_STEPS, dtype=np.float64)
    translate_finish_times = translate_cruise_time + translate_step_time * (steps + 1)
    translate_commands = translate_command_speed * (1 - steps / SLOWDOWN_STEPS)
    forward_finish_times = forward_cruise_time + forward_step_time * (steps + 1)
    forward_commands = forward_command_speed * (1 - steps / SLOWDOWN_STEPS)

    forward_dir = forward_distance / max(abs_forward_distance, 1e-4)
    translate_dir = translate_distance / max(abs_translate_distance, 1e-4)

    return (
        abs_forward_distance,
        abs_translate_distance,
        forward_finish_times,
        translate_finish_times,
        forward_commands,
        translate_commands,
        forward_dir,
        translate_dir,
    )


class ForwardAndTranslate(TrajectoryStrategy):
    """Stratégie avançant et translatant en même temps, sans tourner le robot.

    Les deux axes sont calculés indépendamment : chacun s'arrête quand sa propre
    distance est parcourue. La direction de la cible est ignorée.
    """

    @override
    def compute(
        self,
        target_position: Position,
        robot_position: Position,
    ) -> AllCommandBuffers:
        """Calcule les buffers forward et translate ; celui de rotation reste vide."""

        forward_buffer: CommandBuffer = []
        translate_buffer: CommandBuffer = []
        rotate_buffer: CommandBuffer = []

        # noinspection bad-argument-type
        (
            abs_forward_distance,
            abs_translate_distance,
            forward_finish_times,
            translate_finish_times,
            forward_commands,
            translate_commands,
            forward_dir,
            translate_dir,
        ) = compute_trajectory_core(
            float(target_position.x),
            float(target_position.y),
            float(robot_position.x),
            float(robot_position.y),
            float(robot_position.direction),
            float(self.config.movement_coeff.forward),
            float(self.config.movement_coeff.translate),
        )

        # Les deux buffers démarrent en même temps
        for finish_time, command in zip(translate_finish_times.tolist(), translate_commands.tolist()):
            translate_buffer.append(CommandBufferItem(finish_time=finish_time, command=command * translate_dir))

        for finish_time, command in zip(forward_finish_times.tolist(), forward_commands.tolist()):
            forward_buffer.append(CommandBufferItem(finish_time=finish_time, command=command * forward_dir))

        self.logger.debug(
            f"""Stratégie {self.strategy_name}:
               target position : {target_position.x} {target_position.y}
               robot direction : {robot_position.direction}
               distance forward   : {abs_forward_distance}
               distance translate : {abs_translate_distance}
               sens forward   : {forward_dir}
               sens translate : {translate_dir}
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
        """Nom de la stratégie, affiché dans les logs."""
        return "MixedMovement"
