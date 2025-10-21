"""
Predictor de Ventas para SAP Business One
Paquete que implementa predicciones de series temporales usando Prophet.
"""

# Exportar componentes principales para facilitar imports
from .core import config, AppConfig, DatabaseManager, LogManager, get_logger
from .models import ModelManager
from .repositories import SalesRepository, ProductRepository
from .visualization import SalesVisualizer

__version__ = "1.0.0"
__author__ = "Tu Nombre"
__email__ = "tu.email@empresa.com"

__all__ = [
    'config',
    'AppConfig',
    'DatabaseManager',
    'LogManager',
    'get_logger',
    'ModelManager',
    'SalesRepository',
    'ProductRepository',
    'SalesVisualizer'
]