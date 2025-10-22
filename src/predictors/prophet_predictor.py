"""
Predictor genérico usando Prophet para series temporales.
"""

import pandas as pd
from typing import Optional, Dict, Any
from prophet import Prophet


class ProphetPredictor:
    """
    Clase genérica para predicción de series temporales con Prophet.
    
    Uso simple:
        predictor = ProphetPredictor()
        predictor.fit(df, date_col='fecha', value_col='ventas')
        forecast = predictor.predict(periods=12)
    """
    
    def __init__(self, model_params: Optional[Dict[str, Any]] = None):
        """
        Inicializa el predictor.
        
        Args:
            model_params: Parámetros opcionales para Prophet 
                         (ej: {'yearly_seasonality': True, 'weekly_seasonality': False})
        """
        self.model_params = model_params or {}
        self.model: Optional[Prophet] = None
        self.date_col: Optional[str] = None
        self.value_col: Optional[str] = None
        
    def fit(self, df: pd.DataFrame, date_col: str, value_col: str) -> 'ProphetPredictor':
        """
        Entrena el modelo con los datos proporcionados.
        
        Args:
            df: DataFrame con los datos históricos
            date_col: Nombre de la columna de fechas
            value_col: Nombre de la columna con los valores a predecir
            
        Returns:
            self para encadenamiento de métodos
        """
        self.date_col = date_col
        self.value_col = value_col
        
        # Preparar datos para Prophet (necesita columnas 'ds' y 'y')
        prophet_df = df[[date_col, value_col]].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
        
        # Crear y entrenar modelo
        self.model = Prophet(**self.model_params)
        self.model.fit(prophet_df)
        
        return self
    
    def predict(self, periods: int, freq: str = 'MS') -> pd.DataFrame:
        """
        Genera predicciones para períodos futuros.
        
        Args:
            periods: Número de períodos a predecir
            freq: Frecuencia temporal ('D'=diario, 'MS'=mensual, 'Y'=anual, etc.)
            
        Returns:
            DataFrame con predicciones (columnas: ds, yhat, yhat_lower, yhat_upper)
        """
        if self.model is None:
            raise ValueError("El modelo no está entrenado. Llama a fit() primero.")
        
        # Crear dataframe futuro
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Predecir
        forecast = self.model.predict(future)
        
        # Retornar solo las columnas relevantes
        return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    
    def get_forecast_future_only(self, periods: int, freq: str = 'MS') -> pd.DataFrame:
        """
        Obtiene solo las predicciones futuras (sin datos históricos).
        
        Args:
            periods: Número de períodos a predecir
            freq: Frecuencia temporal
            
        Returns:
            DataFrame solo con predicciones futuras
        """
        forecast = self.predict(periods=periods, freq=freq)
        return forecast.tail(periods)
