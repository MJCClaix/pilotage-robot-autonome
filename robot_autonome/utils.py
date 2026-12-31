from __future__ import annotations

import copy
import struct
import traceback
from abc import ABC
from dataclasses import asdict, astuple
from enum import Enum
from multiprocessing.managers import ListProxy
from typing import TYPE_CHECKING, Any, Protocol

from colorama import init
from pydantic.dataclasses import dataclass
from pygments import highlight
from pygments.formatters import TerminalFormatter
from pygments.lexers import PythonTracebackLexer

if TYPE_CHECKING:
    from loguru import Record

init()  # IMPORTANT pour Windows CMD (active les codes ANSI dans le terminal)

# ============================================================================
# ÉNUMÉRATIONS
# ============================================================================


class ProcessNames(str, Enum):
    """Noms des processus du programme."""
    RC_CONTROL = "RC contrôle"
    TRAJECTORY_CALCULATOR = "Trajectory calculator"
    MAIN = "Main"


# ============================================================================
# DATACLASSES
# ============================================================================


class DataclassInstance(Protocol):
    """Protocole décrivant n'importe quelle instance de dataclass."""
    __dataclass_fields__: dict


class DataClassUtils[T](ABC):
    """Classe de base des dataclasses, avec des méthodes de copie et de conversion."""
    def copy(self, use_deepcopy: bool=True) -> DataClassUtils:
        """Retourne une copie de l'instance, profonde par défaut."""
        return copy.deepcopy(self) if use_deepcopy else copy.copy(self)

    def astuple(self: T) -> tuple[Any, ...]:
        """Convertit récursivement l'instance en tuple."""
        return astuple(self)

    def aslist(self: T) -> list[Any]:
        """Convertit l'instance en liste de ses valeurs."""
        return list(astuple(self))

    def asdict(self: T) -> dict[str, Any]:
        """Convertit récursivement l'instance en dictionnaire."""
        return asdict(self)



@dataclass(frozen=True)
class Position(DataClassUtils):
    """Position sur la piste, avec une direction en degrés (0° : vers -Y, sens horaire positif)."""
    x: float
    y: float
    direction: float


@dataclass(frozen=True)
class Observation(DataClassUtils):
    """Observation complète : position courante du robot et cible optionnelle."""
    robot_position: Position
    target_position: Position | None


@dataclass(frozen=True)
class Command(DataClassUtils):
    """Commande de mouvement : forward, translate, rotate."""
    forward: float
    translate: float
    rotate: float

    def __bytes__(self) -> bytes:
        """Encode la commande en trois int32 big-endian (parties décimales tronquées)."""
        return struct.pack(">iii", int(self.forward), int(self.translate), int(self.rotate))


@dataclass(frozen=True)
class CommandBufferItem(DataClassUtils):
    """Consigne d'un axe, active jusqu'à finish_time (en secondes depuis le début du buffer)."""
    finish_time: float
    command: float


@dataclass(frozen=True)
class AllCommandBuffers(DataClassUtils):
    """Buffers de commandes des trois axes, exécutés en parallèle."""
    forward: CommandBuffer
    translate: CommandBuffer
    rotate: CommandBuffer


# ============================================================================
# LOGGING
# ============================================================================

class LoggerUtils:
    """Utilitaires de formatage pour le logger."""

    @staticmethod
    def format_traceback(e: BaseException) -> str:
        """Formate une exception avec coloration syntaxique pour l'affichage terminal.

        Args:
            e: Exception à formater.

        Returns:
            Traceback formaté avec coloration ANSI.
        """
        return highlight(
            "".join(traceback.TracebackException.from_exception(e).format()),
            PythonTracebackLexer(),
            TerminalFormatter()
        )


# ============================================================================
# PATCHER POUR LE LOGGER
# ============================================================================

def bind_context(record: Record) -> None:
    """Injecte le contexte d'appel (fichier, classe, fonction, ligne) dans chaque log.

    Utilisé comme patcher loguru via logger.configure(patcher=bind_context).
    Ajoute la clé ``extra['context']`` au record sous la forme
    ``fichier::classe::fonction:ligne`` ou ``fichier::fonction:ligne``.

    Args:
        record: Enregistrement de log loguru à enrichir.
    """
    file = record["file"].name
    line = record["line"]
    func = record["function"]

    cls = record["extra"].get("cls")

    # Code exécuté hors de toute fonction
    if func == "<module>":
        func = "main"

    if cls:
        record["extra"]["context"] = f"{file}::{cls}::{func}:{line}"
    else:
        record["extra"]["context"] = f"{file}::{func}:{line}"


# ============================================================================
# ALIAS DE TYPES
# ============================================================================

type CommandBuffer = list[CommandBufferItem]
type SharedCommandBuffer = ListProxy[CommandBufferItem]
