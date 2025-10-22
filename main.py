"""
Programa principal para obtener datos de ventas desde SAP Business One.
"""

from src.core.database_manager import DatabaseManager
from src.repositories.sales_repository import SalesRepository
from src.predictors.prophet_predictor import ProphetPredictor
from src.utils.plotter import TimeSeriesPlotter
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
        
        # ========== PREDICCIÓN GLOBAL CON PROPHET ==========
        logger.info(f"\n{'='*60}")
        logger.info("Generando predicción de VENTAS GLOBALES")
        logger.info(f"{'='*60}")
        
        # Agregar ventas por mes (sumando todos los artículos)
        ventas_globales = sales_df.groupby('YearMonth')['MonthlyQuantity'].sum().reset_index()
        logger.info(f"Registros históricos (meses): {len(ventas_globales)}")
        logger.info(f"Total ventas acumuladas: {ventas_globales['MonthlyQuantity'].sum():.2f}")
        
        # Crear y entrenar predictor
        predictor = ProphetPredictor()
        predictor.fit(ventas_globales, date_col='YearMonth', value_col='MonthlyQuantity')
        logger.info("Modelo entrenado exitosamente")
        
        # Predecir próximos 12 meses
        periods = 12
        forecast = predictor.get_forecast_future_only(periods=periods, freq='MS')
        
        logger.info(f"\nPredicción para los próximos {periods} meses:")
        print("\n" + "="*80)
        print("FORECAST - VENTAS GLOBALES (Todos los artículos)")
        print("="*80)
        print(forecast.to_string(index=False))
        print("="*80)
        
        # Resumen de la predicción
        print(f"\nResumen de predicción:")
        print(f"  - Promedio mensual predicho: {forecast['yhat'].mean():.2f}")
        print(f"  - Mínimo esperado: {forecast['yhat_lower'].min():.2f}")
        print(f"  - Máximo esperado: {forecast['yhat_upper'].max():.2f}")
        print(f"  - Total predicho (12 meses): {forecast['yhat'].sum():.2f}")
        
        # ========== VISUALIZACIÓN ==========
        logger.info("\nGenerando visualización...")
        plotter = TimeSeriesPlotter(figsize=(16, 7))
        
        # Renombrar columnas para el plotter
        ventas_globales_plot = ventas_globales.rename(columns={
            'YearMonth': 'ds',
            'MonthlyQuantity': 'y'
        })
        
        plotter.plot_forecast(
            historical_df=ventas_globales_plot,
            forecast_df=forecast,
            date_col='ds',
            value_col='y',
            title='Predicción de Ventas Globales - Próximos 12 Meses',
            ylabel='Cantidad Vendida',
            save_path='src/logs/forecast_ventas_globales.png'
        )
        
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
