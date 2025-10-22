"""
Predictor de Ventas para SAP Business One
Paquete que implementa predicciones de series temporales usando Prophet.
"""

# Exportar componentes principales para facilitar imports
from .config import get_config, get_connection_string, get_db_timeout
from .core import DatabaseManager, LogManager, get_logger

__version__ = "1.0.0"
__author__ = "Tu Nombre"
__email__ = "tu.email@empresa.com"

__all__ = [
    'get_config',
    'get_connection_string',
    'get_db_timeout',
    'DatabaseManager',
    'LogManager',
    'get_logger'
]