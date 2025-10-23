"""
Programa principal para obtener datos de ventas semanales desde SAP Business One.
"""

import pandas as pd
from datetime import date, timedelta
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
    Función principal que obtiene el datasource de ventas semanales.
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
        
        # Obtener datos de ventas semanales
        logger.info("Obteniendo datos de ventas semanales...")
        # Calcular fecha de inicio: inicio de la semana (lunes) que ocurrió hace 3 años
        today = date.today()
        try:
            three_years_ago = today.replace(year=today.year - 3)
        except ValueError:
            # Manejo simple para años bisiestos (ej. 29 feb) usando resta aproximada de 3 años
            three_years_ago = today - timedelta(days=365 * 3)

        # Obtener el lunes de esa semana
        start_of_week = three_years_ago - timedelta(days=three_years_ago.weekday())
        start_date_str = start_of_week.isoformat()  # YYYY-MM-DD
        logger.info(f"Usando start_date calculado (inicio de semana hace 3 años): {start_date_str}")

        sales_df = sales_repo.get_weekly_sales(start_date=start_date_str)
        
        # Mostrar información del datasource
        logger.info(f"Datasource obtenido con éxito: {len(sales_df)} registros")
        logger.info(f"Columnas: {list(sales_df.columns)}")
        logger.info(f"Rango de fechas: {sales_df['WeekStartDate'].min()} a {sales_df['WeekStartDate'].max()}")
        
        # Mostrar primeras filas
        print("\nPrimeras filas del datasource:")
        print(sales_df.head())
        
        print("\nEstadísticas básicas:")
        print(sales_df.describe())
        
        # ========== PREDICCIÓN GLOBAL CON PROPHET ==========
        logger.info(f"\n{'='*60}")
        logger.info("Generando predicción de VENTAS GLOBALES SEMANALES")
        logger.info(f"{'='*60}")
        
        # Agregar ventas por semana (sumando todos los artículos)
        ventas_globales = sales_df.groupby('WeekStartDate')['WeeklyQuantity'].sum().reset_index()
        logger.info(f"Registros históricos (semanas): {len(ventas_globales)}")
        logger.info(f"Total ventas acumuladas (antes de limpiar): {ventas_globales['WeeklyQuantity'].sum():.2f}")
        
        # ========== ELIMINAR OUTLIERS ==========
        logger.info("\nEliminando outliers usando método IQR...")
        ventas_globales_clean = remove_outliers_iqr(ventas_globales, 'WeeklyQuantity', multiplier=1.5)
        logger.info(f"Total ventas acumuladas (después de limpiar): {ventas_globales_clean['WeeklyQuantity'].sum():.2f}")
        
        # Mostrar estadísticas comparativas
        print("\n" + "="*80)
        print("COMPARACIÓN ANTES Y DESPUÉS DE ELIMINAR OUTLIERS")
        print("="*80)
        print(f"Registros originales: {len(ventas_globales)}")
        print(f"Registros después de limpieza: {len(ventas_globales_clean)}")
        print(f"Outliers eliminados: {len(ventas_globales) - len(ventas_globales_clean)}")
        print(f"\nPromedio semanal antes: {ventas_globales['WeeklyQuantity'].mean():.2f}")
        print(f"Promedio semanal después: {ventas_globales_clean['WeeklyQuantity'].mean():.2f}")
        print(f"Desviación estándar antes: {ventas_globales['WeeklyQuantity'].std():.2f}")
        print(f"Desviación estándar después: {ventas_globales_clean['WeeklyQuantity'].std():.2f}")
        print("="*80 + "\n")
        
        # Crear y entrenar predictor con datos limpios
        predictor = ProphetPredictor()
        predictor.fit(ventas_globales_clean, date_col='WeekStartDate', value_col='WeeklyQuantity')
        logger.info("Modelo entrenado exitosamente con datos limpios")
        
        # Predecir próximas 12 semanas
        periods = 12
        forecast = predictor.get_forecast_future_only(periods=periods, freq='W-MON')
        
        logger.info(f"\nPredicción para las próximas {periods} semanas:")
        print("\n" + "="*80)
        print("FORECAST - VENTAS GLOBALES SEMANALES (Todos los artículos)")
        print("="*80)
        print(forecast.to_string(index=False))
        print("="*80)
        
        # Resumen de la predicción
        print(f"\nResumen de predicción:")
        print(f"  - Promedio semanal predicho: {forecast['yhat'].mean():.2f}")
        print(f"  - Mínimo esperado: {forecast['yhat_lower'].min():.2f}")
        print(f"  - Máximo esperado: {forecast['yhat_upper'].max():.2f}")
        print(f"  - Total predicho ({periods} semanas): {forecast['yhat'].sum():.2f}")
        
        # ========== VISUALIZACIÓN ==========
        logger.info("\nGenerando visualización...")
        plotter = TimeSeriesPlotter(figsize=(16, 7))
        
        # Renombrar columnas para el plotter (usar datos limpios)
        ventas_globales_plot = ventas_globales_clean.rename(columns={
            'WeekStartDate': 'ds',
            'WeeklyQuantity': 'y'
        })
        
        plotter.plot_forecast(
            historical_df=ventas_globales_plot,
            forecast_df=forecast,
            date_col='ds',
            value_col='y',
            title='Predicción de Ventas Globales Semanales - Próximas 12 Semanas (Sin Outliers)',
            ylabel='Cantidad Vendida',
            save_path='src/logs/forecast_ventas_semanales.png'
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
