from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from multiprocessing import Process
from multiprocessing.managers import ValueProxy, DictProxy
from multiprocessing.synchronize import Lock as MpLock, Event as MpEvent
from pathlib import Path
from typing import TYPE_CHECKING, cast

from loguru import logger

from robot_autonome.config_manager import Config
from robot_autonome.drivers import Driver
from robot_autonome.utils import CommandBufferItem, LoggerUtils

if TYPE_CHECKING:
    from loguru import Logger


@dataclass
class SharedResources:
    """Ressources partagées entre les processus.

    Attributes:
        stop_event: Demande l'arrêt propre de tous les processus.
        process_exit_code: Code d'erreur du processus qui a planté, 0 sinon.
        command_buffers: Contenu de AllCommandBuffers, sous forme de dictionnaire.
        command_buffers_lock: Verrou à prendre pour accéder à command_buffers.
        driver: Proxy vers le driver hébergé par RobotManager.
    """
    stop_event: MpEvent
    process_exit_code: ValueProxy[int]
    command_buffers: DictProxy[str, list[CommandBufferItem]]
    command_buffers_lock: MpLock
    driver: Driver


class RobotProcess(Process, ABC):
    """Classe de base abstraite pour les processus du robot.

    Fournit le logger, la configuration et le driver, et gère les erreurs.
    Les sous-classes implémentent exit_code_on_error, _run_impl() et stop().
    """

    def __init__(self, shared: SharedResources, config_file_path: Path, daemon: bool = False) -> None:
        """Initialise le processus, sans le démarrer.

        Args:
            shared: Ressources partagées entre les processus.
            config_file_path: Chemin d'accès vers le fichier de configuration globale du système.
            daemon: True pour que le processus s'arrête avec le processus principal.
        """
        super().__init__(daemon=daemon)
        self.shared = shared
        self._config_path = config_file_path
        self.driver = shared.driver

        # Créés à la première utilisation, donc dans le processus enfant
        self._config: Config | None = None
        self._logger: Logger | None = None

    @property
    def logger(self) -> Logger:
        """Logger associé au nom de la classe."""
        if self._logger is None:
            self._logger = logger.bind(cls=self.__class__.__name__)
        return cast("Logger", self._logger)

    @property
    def config(self) -> Config:
        """Configuration chargée du fichier YAML."""
        if self._config is None:
            self._config = Config.load_from_yml(self._config_path)
        return cast(Config, self._config)

    @property
    @abstractmethod
    def exit_code_on_error(self) -> int:
        """Code transmis au processus principal si ce processus plante."""
        pass

    def run(self) -> None:
        """Point d'entrée du processus : exécute _run_impl(), signale un éventuel plantage, puis appelle stop()."""
        try:
            self._run_impl()
        except KeyboardInterrupt:
            pass  # Ctrl+C : arrêt normal, géré par le processus principal
        except BaseException as e:
            logger.critical(LoggerUtils.format_traceback(e))
            self.shared.process_exit_code.set(self.exit_code_on_error)
        finally:
            self.stop()

    @abstractmethod
    def _run_impl(self) -> None:
        """Logique métier du processus."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Demande l'arrêt des autres processus."""
        pass
