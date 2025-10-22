"""
Módulo core: Componentes fundamentales de infraestructura.
Incluye gestión de base de datos y logging.
"""

from .database_manager import DatabaseManager
from .log_manager import LogManager, get_logger

__all__ = [
    'DatabaseManager',
    'LogManager',
    'get_logger'
]
