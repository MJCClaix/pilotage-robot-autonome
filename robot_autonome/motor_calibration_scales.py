import time
from math import sqrt
from pathlib import Path

from robot_autonome.config_manager import Config
from robot_autonome.drivers import Driver, Drivers
from robot_autonome.utils import Command, ProcessNames

driver_class = Drivers.WIFI.value

SPEED = 100  # commande envoyée pendant les mesures
DURATION = 2  # durée de chaque mesure, en secondes
STOP_DURATION = 1  # attente de l'arrêt complet du robot après chaque mesure, en secondes

def calibrate(command: Command, rc_driver: Driver, tc_driver: Driver, rotate: bool = False) -> float:
    """Mesure le coefficient de mouvement d'un axe en faisant bouger le robot.

    Args:
        command: Commande à mesurer, avec un seul axe à SPEED.
        rc_driver: Driver qui envoie les commandes.
        tc_driver: Driver qui lit la position du robot.
        rotate: True pour mesurer un angle, False pour une distance.

    Returns:
        SPEED divisé par la vitesse mesurée (en unités/s, ou en °/s pour la rotation).
    """
    start_position = tc_driver.get_robot_position()
    end_position = start_position
    traveled_angle = 0.0

    rc_driver.send_command(command)
    start_time = time.perf_counter()
    elapsed_time = 0.0
    while elapsed_time < DURATION:
        time.sleep(0.02)
        position = tc_driver.get_robot_position()
        elapsed_time = time.perf_counter() - start_time
        # Cumul des petits écarts, ramenés entre -180 et 180, pour compter aussi les tours complets
        traveled_angle += (position.direction - end_position.direction + 180) % 360 - 180
        end_position = position

    # Arrêt du robot, pour que son élan ne fausse pas la mesure suivante
    rc_driver.send_command(Command(forward=0, translate=0, rotate=0))
    time.sleep(STOP_DURATION)

    traveled_distance = abs(traveled_angle) if rotate else sqrt((end_position.x - start_position.x) ** 2 + (end_position.y - start_position.y) ** 2)
    return SPEED / max(traveled_distance / elapsed_time, 1e-4)

def main():
    """Mesure puis affiche les coefficients des trois axes, à reporter dans configs/config.yml."""
    config = Config.load_from_yml(Path(__file__).parent.parent / "configs" / "config.yml")
    # Deux drivers, car les méthodes disponibles dépendent du processus déclaré
    rc_driver = driver_class(config=config, process_name=ProcessNames.RC_CONTROL)
    tc_driver = driver_class(config=config, process_name=ProcessNames.TRAJECTORY_CALCULATOR)

    print(f"forward scale: {calibrate(Command(forward=SPEED, translate=0, rotate=0), rc_driver, tc_driver)}")
    print(f"translate scale: {calibrate(Command(forward=0, translate=SPEED, rotate=0), rc_driver, tc_driver)}")
    print(f"rotate scale: {calibrate(Command(forward=0, translate=0, rotate=SPEED), rc_driver, tc_driver, rotate=True)}")

if __name__ == '__main__':
    main()
