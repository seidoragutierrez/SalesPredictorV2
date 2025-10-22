"""
Programa principal para obtener datos de ventas desde SAP Business One.
"""

from src.core.database_manager import DatabaseManager
from src.repositories.sales_repository import SalesRepository
from src.core.log_manager import get_logger

logger = get_logger(__name__)


def main():
    """
    Función principal que obtiene el datasource de ventas.
    """
    db_manager = None
    
    try:
        # Inicializar el gestor de base de datos
        logger.info("Inicializando conexión a base de datos...")
        db_manager = DatabaseManager()
        db_manager.connect()
        
        # Verificar conexión
        if not db_manager.test_connection():
            logger.error("No se pudo establecer conexión con la base de datos")
            return
        
        logger.info("Conexión establecida correctamente")
        
        # Crear repositorio de ventas
        sales_repo = SalesRepository(db_manager)
        
        # Obtener datos de ventas mensuales
        logger.info("Obteniendo datos de ventas mensuales...")
        sales_df = sales_repo.get_monthly_sales()
        
        # Mostrar información del datasource
        logger.info(f"Datasource obtenido con éxito: {len(sales_df)} registros")
        logger.info(f"Columnas: {list(sales_df.columns)}")
        logger.info(f"Rango de fechas: {sales_df['YearMonth'].min()} a {sales_df['YearMonth'].max()}")
        logger.info(f"Número de artículos únicos: {sales_df['ItemCode'].nunique()}")
        
        # Mostrar primeras filas
        print("\nPrimeras filas del datasource:")
        print(sales_df.head())
        
        print("\nEstadísticas básicas:")
        print(sales_df.describe())
        
        return sales_df
        
    except Exception as e:
        logger.error(f"Error en la ejecución del programa: {e}")
        raise
        
    finally:
        # Cerrar conexión
        if db_manager:
            db_manager.disconnect()
            logger.info("Conexión cerrada")


if __name__ == "__main__":
    main()
