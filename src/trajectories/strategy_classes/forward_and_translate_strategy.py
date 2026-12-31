import time
from typing import override

from loguru import logger
from numba import njit

from src.utils import Position, AllCommandBuffers, CommandBuffer, CommandBufferItem
from ..trajectory_strategy import TrajectoryStrategy

DEBUG = False

MAX_FORWARD_SPEED: float = 100.0
MAX_TRANSLATE_SPEED: float = 100.0

@njit(cache=True, fastmath=True)
def compute_trajectory_core(
        dt: float,
        x_target: float,
        y_target: float,
        x_position: float,
        y_position: float,
        forward_scale: float,
        translate_scale: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Noyau de calcul compilé (numba) pour la stratégie ForwardAndTranslate.

    Calcule les vitesses, durées et directions pour les axes forward et translate.

    Retour (dans l'ordre) :
        abs_dx, abs_dy              : distances absolues à la cible
        forward_finish_time         : temps de fin pour le buffer forward (s)
        translate_finish_time       : temps de fin pour le buffer translate (s)
        forward_command_speed       : vitesse de consigne forward
        translate_command_speed     : vitesse de consigne translate
        x_dir                       : signe de la direction vers la cible en X (+1 / -1)
        y_dir                       : signe de la direction vers la cible en Y (+1 / -1)
    """

    dx = x_target - x_position
    dy = y_position - y_target

    translate_command_speed = min(MAX_TRANSLATE_SPEED, max(abs(dx), 1e-4) * translate_scale / max(dt, 1e-4))
    translate_finish_time = abs(dx) / translate_command_speed * translate_scale

    forward_command_speed = min(MAX_FORWARD_SPEED, max(abs(dy), 1e-4) * forward_scale / max(dt, 1e-4))
    forward_finish_time = abs(dy) / forward_command_speed * forward_scale

    x_dir = dx / max(abs(dx), 1e-4)
    y_dir = dy / max(abs(dy), 1e-4)

    return (
        abs(dx),
        abs(dy),
        forward_finish_time,
        translate_finish_time,
        forward_command_speed,
        translate_command_speed,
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

        current_time = time.time()
        dt = current_time - self.previous_time
        self.previous_time = current_time

        # noinspection bad-argument-type
        (
            abs_dx,
            abs_dy,
            forward_finish_time,
            translate_finish_time,
            forward_command_speed,
            translate_command_speed,
            x_dir,
            y_dir,
        ) = compute_trajectory_core(
            dt,
            float(target_position.x),
            float(target_position.y),
            float(robot_position.x),
            float(robot_position.y),
            float(self.config.movement_coeff.forward),
            float(self.config.movement_coeff.translate),
        )

        # Construction des buffers simultanément (mouvement mixte)
        translate_buffer.append(CommandBufferItem(
            finish_time=translate_finish_time,
            command=translate_command_speed * x_dir,
        ))

        forward_buffer.append(CommandBufferItem(
            finish_time=forward_finish_time,
            command=forward_command_speed * y_dir,
        ))

        if DEBUG:
            logger.debug(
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
