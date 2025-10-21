"""
Módulo de repositorios para acceso a datos SAP Business One.
Contiene clases especializadas para consultas de ventas y productos.
"""

from typing import Optional
import pandas as pd

from ..core.database_manager import DatabaseManager
from ..core.log_manager import get_logger
from ..schemas.product_columns import ProductColumns, ProductQueryValues


logger = get_logger(__name__)


class ProductRepository:
    """Repositorio para operaciones de datos de productos."""
    def __init__(self, db_manager: DatabaseManager):
        """
        Inicializa el repositorio con una instancia de DatabaseManager.
        Args:
            db_manager: Instancia de DatabaseManager
        """
        self.db = db_manager

    def get_product_list(self) -> pd.DataFrame:
        """
        Obtiene lista de productos de la base de datos.
        Args:
            active_only: Si es True, solo productos activos
        Returns:
            DataFrame con información de productos
        Example:
            >>> repo = ProductRepository(db)
            >>> products = repo.get_product_list(active_only=True)
        """
        try:
            query = f"""
            SELECT 
                {ProductColumns.ITEM_CODE},
                {ProductColumns.ITEM_NAME},
                {ProductColumns.ITMS_GRP_COD} as {ProductColumns.ITEM_GROUP},
                {ProductColumns.VALID_FOR} as IsActive
            FROM {ProductColumns.TABLE_OITM}
            WHERE {ProductColumns.VALID_FOR} = '{ProductQueryValues.ACTIVE}'
            ORDER BY {ProductColumns.ITEM_CODE}
            """
            df = self.db.execute_query_df(query)
            logger.info(f"Se obtuvieron {len(df)} productos")
            return df
        except Exception as e:
            logger.error(f"Error al obtener lista de productos: {e}")
            raise

    def get_product_by_code(self, item_code: str) -> Optional[pd.Series]:
        try:
            query = f"""
            SELECT 
                {ProductColumns.ITEM_CODE},
                {ProductColumns.ITEM_NAME},
                {ProductColumns.ITMS_GRP_COD} as {ProductColumns.ITEM_GROUP},
                {ProductColumns.VALID_FOR} as IsActive
            FROM {ProductColumns.TABLE_OITM}
            WHERE {ProductColumns.ITEM_CODE} = ?
            """
            df = self.db.execute_query_df(query, params=[item_code])
            if df.empty:
                logger.warning(f"Producto {item_code} no encontrado")
                return None
            return df.iloc[0]
        except Exception as e:
            logger.error(f"Error al obtener producto {item_code}: {e}")
            raise