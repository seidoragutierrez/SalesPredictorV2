"""
Clase DatabaseManager: gestiona la conexión y la lectura de datos desde la base de datos SAP Business One.
Solo expone métodos genéricos para ejecutar consultas y devolver resultados como DataFrame.
No contiene lógica de negocio ni procesamiento de datos.
"""

import pandas as pd
from .log_manager import get_logger
import pyodbc
from typing import Any, List, Optional, cast

from ..config import get_connection_string, get_db_timeout

logger = get_logger(__name__)

class DatabaseManager:
    """
    Clase singleton para gestionar la conexión y la lectura de datos de la base de datos.
    No depende de ninguna clase abstracta ni interfaz.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(DatabaseManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.connection = None
        self._initialized = True

    def connect(self):
        """Establece la conexión a la base de datos usando la configuración."""
        if self.connection:
            logger.info("Ya existe una conexión activa a la base de datos.")
            return
        try:
            conn_str = get_connection_string()
            # El timeout ya está en el connection string, pero también configuramos a nivel de conexión
            timeout = get_db_timeout()
            self.connection = pyodbc.connect(conn_str, timeout=timeout)
            # Configurar timeout de query (en segundos) - aplica a todas las queries
            self.connection.timeout = timeout
            logger.info(f"Conexión a base de datos establecida correctamente (timeout={timeout}s).")
        except Exception as e:
            logger.error(f"Error al conectar a la base de datos: {e}")
            raise

    def disconnect(self):
        """Cierra la conexión a la base de datos."""
        if self.connection:
            self.connection.close()
            self.connection = None
            logger.info("Conexión a base de datos cerrada.")

    def read_query(self, query: str, params: Optional[List[Any]] = None) -> pd.DataFrame:
        """
        Ejecuta una consulta SQL de solo lectura y devuelve un DataFrame.
        Args:
            query: Consulta SQL (SELECT ...)
            params: Lista de parámetros opcionales
        Returns:
            DataFrame con los resultados
        """
        if not self.connection:
            raise ConnectionError("No hay conexión activa a la base de datos")
        try:
            # Cast a 'Any' para evitar advertencias del verificador de tipos
            # ya que pyodbc.Connection no coincide con los tipos esperados por pandas
            df = pd.read_sql(query, cast(Any, self.connection), params=params)
            logger.info(f"Consulta ejecutada correctamente: {len(df)} filas")
            return df
        except Exception as e:
            logger.error(f"Error al ejecutar consulta: {e}")
            raise

    # Alias con nombre más explícito para consumir DataFrame desde repositorios
    def execute_query_df(self, query: str, params: Optional[List[Any]] = None) -> pd.DataFrame:
        """
        Ejecuta una consulta SQL de solo lectura y devuelve un DataFrame.
        Alias de conveniencia para `read_query`.
        """
        return self.read_query(query, params=params)

    def test_connection(self) -> bool:
        """
        Prueba la conexión ejecutando una consulta simple.
        Si no hay conexión activa, intenta conectar automáticamente.
        Returns:
            True si la conexión es válida, False en caso contrario.
        """
        try:
            if not self.connection:
                logger.info("No hay conexión activa, intentando conectar...")
                self.connect()
            
            test_query = "SELECT 1 AS test"
            df = self.read_query(test_query)
            # Evita FutureWarning: acceder por posición en una Series/DataFrame
            # usando .iat (acceso por posición rápida y no ambigua).
            return not df.empty and df.iat[0, 0] == 1
        except Exception as e:
            logger.error(f"Test de conexión fallido: {e}")
            return False
