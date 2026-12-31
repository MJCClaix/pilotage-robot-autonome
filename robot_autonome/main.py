import multiprocessing as mp
import sys
import time
from pathlib import Path

from loguru import logger
from redis import StrictRedis

from robot_autonome.config_manager import Config
from robot_autonome.drivers import Drivers
from robot_autonome.processes import ProcessConfig, SharedResources, RCControlProcess, TrajectoryCalculatorProcess
from robot_autonome.trajectories import TrajectoryStrategies
from robot_autonome.utils import AllCommandBuffers, CommandBufferItem, bind_context

CONFIG_FILE = Path(__file__).parent.parent / "configs" / "config.yml"
# Driver et stratégie utilisés, à choisir dans les énumérations Drivers et TrajectoryStrategies
driver_class = Drivers.WIFI.value
trajectory_strategy_class = TrajectoryStrategies.FORWARD_AND_TRANSLATE.value

log_dir_path = Path(__file__).parent.parent / "logs"
log_dir_path.mkdir(parents=True, exist_ok=True)

# Configuration au niveau du module, et non dans main() : sous Windows, chaque processus
# enfant réimporte ce fichier, ce qui y configure aussi le logger
logger.remove()
logger.configure(patcher=bind_context)
logger.add(
    log_dir_path / "latest.log",
    format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{extra[context]: <55}</cyan> | "
            "<level>{message}</level>"
        ),
    colorize=False,
    enqueue=True,
    backtrace=True,
    diagnose=True,
    level="INFO"
)
logger.add(
    sys.stdout,
    format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{extra[context]: <55}</cyan> | "
            "<level>{message}</level>"
        ),
    colorize=True,
    enqueue=True,
    backtrace=True,
    diagnose=True,
    level="DEBUG"
)

def main() -> None:
    """Point d'entrée principal du programme.

    Crée les ressources partagées, lance les processus de calcul de trajectoire
    et de contrôle RC, attend leur fin, puis vide la base Redis. Le programme se
    termine avec le code 0, ou -1 si un des processus a planté.
    """
    logger.info("Initialisation du manager et des variables partagées...")

    manager = mp.Manager()

    stop_event = mp.Event()
    process_exit_code = manager.Value("i", 0)
    
    # Consignes nulles en attendant la première trajectoire
    command_buffers = manager.dict()
    command_buffers.update(
        AllCommandBuffers(
            forward=[CommandBufferItem(finish_time=time.time(), command=0),],
            translate=[CommandBufferItem(finish_time=time.time(), command=0),],
            rotate=[CommandBufferItem(finish_time=time.time(), command=0),]
        ).asdict()
    )

    shared_resources = SharedResources(
        stop_event=stop_event,
        process_exit_code=process_exit_code,
        command_buffers=command_buffers,
        command_buffers_lock=mp.Lock(),
    )

    process_config = ProcessConfig(
        config_file_path=CONFIG_FILE,
        driver_class=driver_class,

    )

    logger.info("Manager et variables partagées initialisés.")
    logger.info("Lancement des processus...")

    trajectory_calculator_process = TrajectoryCalculatorProcess(shared_resources, process_config, trajectory_strategy_class)
    trajectory_calculator_process.start()

    rc_control_process = RCControlProcess(shared_resources, process_config)
    rc_control_process.start()

    logger.info("Processus lancés.")

    try:
        trajectory_calculator_process.join()
        rc_control_process.join()
    except KeyboardInterrupt:
        # Ctrl+C : arrêt normal, on laisse les processus se terminer proprement
        stop_event.set()
        process_exit_code.set(0)
        trajectory_calculator_process.join()
        rc_control_process.join()

    # Efface la position et la cible, pour ne pas les réutiliser au prochain lancement
    config = Config.load_from_yml(CONFIG_FILE)
    redis = StrictRedis(host=config.redis.host, port=config.redis.port, db=config.redis.db,
                                 decode_responses=True)
    redis.flushdb()
    redis.close()

    if process_exit_code.value == 0:
        logger.info("Arrêt du programme.")
        sys.exit(0)
    else:
        logger.critical(f"Le programme a planté. Code de sortie : {process_exit_code.value}. Arrêt.")
        sys.exit(-1)


if __name__ == "__main__":
    main()
