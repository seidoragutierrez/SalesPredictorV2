"""
Módulo de repositorios para acceso a datos SAP Business One.
Contiene clases especializadas para consultas de ventas y productos.
"""

import pandas as pd

from ..core.database_manager import DatabaseManager
from ..core.log_manager import get_logger
from ..schemas.sales_columns import SalesColumns, SalesQueryValues
from typing import Optional

logger = get_logger(__name__)


class SalesRepository:
    """Repositorio para operaciones de datos de ventas."""
    
    def __init__(self, db_manager: DatabaseManager):
        """
        Inicializa el repositorio con una instancia de DatabaseManager.
        
        Args:
            db_manager: Instancia de DatabaseManager para ejecutar queries
        """
        self.db_manager = db_manager


    def get_monthly_sales(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Obtiene las cantidades vendidas agrupadas por mes y artículo.
        
        Args:
            item_codes: Lista opcional de códigos de productos específicos
            
        Returns:
            DataFrame con columnas: ItemCode, YearMonth, Year, Month, MonthlyQuantity
            
        Example:
            >>> repo = SalesRepository(db_manager, config)
            >>> monthly_sales = repo.get_monthly_sales()
            >>> monthly_sales_filtered = repo.get_monthly_sales(item_codes=['AA7002'])
        """
        
        # Para ventas mensuales, SIEMPRE usar todo el histórico (sin filtro last_sale)
        # Esto permite obtener suficientes datos para análisis de tendencias a largo plazo
        
        logger.info(f"Consultando ventas mensuales desde {start_date} hasta {end_date} (todo el histórico)")
        
        try:
            query = self._build_monthly_sales_query(start_date, end_date)
            
            df = self.db_manager.execute_query_df(query)
            
            if df.empty:
                logger.warning("No se encontraron datos de ventas mensuales")
                return pd.DataFrame({
                    SalesColumns.ITEM_CODE: [],
                    SalesColumns.YEAR_MONTH: [],
                    SalesColumns.YEAR: [],
                    SalesColumns.MONTH: [],
                    SalesColumns.MONTHLY_QUANTITY: []
                })  # type: ignore[return-value]
                
            logger.info(f"Se obtuvieron {len(df)} registros de ventas mensuales")
            return df
            
        except Exception as e:
            logger.error(f"Error al obtener datos de ventas mensuales: {e}")
            raise

    def _build_monthly_sales_query(self, start_date: Optional[str], end_date: Optional[str]) -> str:
        """
        Construye la query SQL para obtener ventas agrupadas por mes.
        
        Args:
            start_date: Fecha de inicio en formato YYYY-MM-DD (opcional)
            end_date: Fecha de fin en formato YYYY-MM-DD (opcional)
            
        Returns:
            Query SQL como string
        """
        # Construir condiciones WHERE dinámicamente
        where_conditions = [
            f"T0.{SalesColumns.CANCELED} = '{SalesQueryValues.NOT_CANCELED}'",
            f"T1.{SalesColumns.QUANTITY} > 0"
        ]
        
        if start_date:
            where_conditions.append(f"T0.{SalesColumns.DOC_DATE} >= CONVERT(DATE, '{start_date}', 23)")
        
        if end_date:
            where_conditions.append(f"T0.{SalesColumns.DOC_DATE} <= CONVERT(DATE, '{end_date}', 23)")
        
        where_clause = "\n        AND ".join(where_conditions)
        
        query = f"""
        SELECT 
            T1.{SalesColumns.ITEM_CODE},
            FORMAT(T0.{SalesColumns.DOC_DATE}, 'yyyy-MM') AS {SalesColumns.YEAR_MONTH},
            YEAR(T0.{SalesColumns.DOC_DATE}) AS {SalesColumns.YEAR},
            MONTH(T0.{SalesColumns.DOC_DATE}) AS {SalesColumns.MONTH},
            SUM(T1.{SalesColumns.QUANTITY}) AS {SalesColumns.MONTHLY_QUANTITY}
        FROM {SalesColumns.TABLE_OINV} T0
        INNER JOIN {SalesColumns.TABLE_INV1} T1 ON T0.{SalesColumns.DOC_ENTRY} = T1.{SalesColumns.DOC_ENTRY}
        WHERE {where_clause}
        GROUP BY T1.{SalesColumns.ITEM_CODE}, 
                 FORMAT(T0.{SalesColumns.DOC_DATE}, 'yyyy-MM'),
                 YEAR(T0.{SalesColumns.DOC_DATE}),
                 MONTH(T0.{SalesColumns.DOC_DATE})
        ORDER BY T1.{SalesColumns.ITEM_CODE}, {SalesColumns.YEAR_MONTH}
        """
        return query

  