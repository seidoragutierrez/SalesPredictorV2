"""
Programa principal para obtener datos de ventas desde SAP Business One.
"""

import pandas as pd
from src.core.database_manager import DatabaseManager
from src.repositories.sales_repository import SalesRepository
from src.predictors.prophet_predictor import ProphetPredictor
from src.utils.plotter import TimeSeriesPlotter
from src.core.log_manager import get_logger

logger = get_logger(__name__)


def remove_outliers_iqr(df: pd.DataFrame, column: str, multiplier: float = 1.5) -> pd.DataFrame:
    """
    Elimina outliers usando el método IQR (Interquartile Range).
    
    Args:
        df: DataFrame con los datos
        column: Nombre de la columna para detectar outliers
        multiplier: Multiplicador del IQR (1.5 es estándar, 3.0 es más conservador)
        
    Returns:
        DataFrame sin outliers
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    # Contar outliers
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    logger.info(f"Outliers detectados: {len(outliers)} registros")
    logger.info(f"Límite inferior: {lower_bound:.2f}, Límite superior: {upper_bound:.2f}")
    
    if len(outliers) > 0:
        logger.info(f"Valores extremos encontrados: min={outliers[column].min():.2f}, max={outliers[column].max():.2f}")
    
    # Filtrar outliers
    df_clean = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)].copy()
    logger.info(f"Registros después de eliminar outliers: {len(df_clean)} (eliminados: {len(df) - len(df_clean)})")
    
    return df_clean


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
        logger.info(f"Total ventas acumuladas (antes de limpiar): {ventas_globales['MonthlyQuantity'].sum():.2f}")
        
        # ========== ELIMINAR OUTLIERS ==========
        logger.info("\nEliminando outliers usando método IQR...")
        ventas_globales_clean = remove_outliers_iqr(ventas_globales, 'MonthlyQuantity', multiplier=1.5)
        logger.info(f"Total ventas acumuladas (después de limpiar): {ventas_globales_clean['MonthlyQuantity'].sum():.2f}")
        
        # Mostrar estadísticas comparativas
        print("\n" + "="*80)
        print("COMPARACIÓN ANTES Y DESPUÉS DE ELIMINAR OUTLIERS")
        print("="*80)
        print(f"Registros originales: {len(ventas_globales)}")
        print(f"Registros después de limpieza: {len(ventas_globales_clean)}")
        print(f"Outliers eliminados: {len(ventas_globales) - len(ventas_globales_clean)}")
        print(f"\nPromedio mensual antes: {ventas_globales['MonthlyQuantity'].mean():.2f}")
        print(f"Promedio mensual después: {ventas_globales_clean['MonthlyQuantity'].mean():.2f}")
        print(f"Desviación estándar antes: {ventas_globales['MonthlyQuantity'].std():.2f}")
        print(f"Desviación estándar después: {ventas_globales_clean['MonthlyQuantity'].std():.2f}")
        print("="*80 + "\n")
        
        # Crear y entrenar predictor con datos limpios
        predictor = ProphetPredictor()
        predictor.fit(ventas_globales_clean, date_col='YearMonth', value_col='MonthlyQuantity')
        logger.info("Modelo entrenado exitosamente con datos limpios")
        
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
        
        # Renombrar columnas para el plotter (usar datos limpios)
        ventas_globales_plot = ventas_globales_clean.rename(columns={
            'YearMonth': 'ds',
            'MonthlyQuantity': 'y'
        })
        
        plotter.plot_forecast(
            historical_df=ventas_globales_plot,
            forecast_df=forecast,
            date_col='ds',
            value_col='y',
            title='Predicción de Ventas Globales - Próximos 12 Meses (Sin Outliers)',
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
