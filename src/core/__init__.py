"""
Módulo core: Componentes fundamentales de infraestructura.
Incluye configuración, gestión de base de datos y logging.
"""

from .config import config, AppConfig, AutoTuningConfig
from .database_manager import DatabaseManager
from .log_manager import LogManager, get_logger

__all__ = [
    'config',
    'AppConfig',
    'AutoTuningConfig',
    'DatabaseManager',
    'LogManager',
    'get_logger'
]
