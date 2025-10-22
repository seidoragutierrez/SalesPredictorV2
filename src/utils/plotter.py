"""
Clase genérica para visualización de datos y predicciones.
"""

import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any
from pathlib import Path


class TimeSeriesPlotter:
    """
    Clase genérica para visualizar series temporales y predicciones.
    
    Uso simple:
        plotter = TimeSeriesPlotter()
        plotter.plot_forecast(historical_df, forecast_df, 
                            date_col='fecha', value_col='ventas')
    """
    
    def __init__(self, figsize: tuple = (14, 6), style: str = 'seaborn-v0_8-darkgrid'):
        """
        Inicializa el plotter.
        
        Args:
            figsize: Tamaño de la figura (ancho, alto)
            style: Estilo de matplotlib
        """
        self.figsize = figsize
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
    
    def plot_forecast(
        self,
        historical_df: pd.DataFrame,
        forecast_df: pd.DataFrame,
        date_col: str = 'ds',
        value_col: str = 'y',
        forecast_col: str = 'yhat',
        lower_col: str = 'yhat_lower',
        upper_col: str = 'yhat_upper',
        title: str = 'Predicción de Series Temporales',
        ylabel: str = 'Valor',
        save_path: Optional[str] = None,
        show: bool = True
    ) -> plt.Figure:
        """
        Visualiza datos históricos con predicción y bandas de confianza.
        
        Args:
            historical_df: DataFrame con datos históricos
            forecast_df: DataFrame con predicciones (debe tener yhat, yhat_lower, yhat_upper)
            date_col: Nombre de la columna de fechas
            value_col: Nombre de la columna de valores históricos
            forecast_col: Nombre de la columna de predicción
            lower_col: Nombre de la columna de límite inferior
            upper_col: Nombre de la columna de límite superior
            title: Título del gráfico
            ylabel: Etiqueta del eje Y
            save_path: Ruta para guardar la imagen (opcional)
            show: Mostrar el gráfico
            
        Returns:
            Figure de matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Convertir fechas a datetime
        historical_df = historical_df.copy()
        forecast_df = forecast_df.copy()
        historical_df[date_col] = pd.to_datetime(historical_df[date_col])
        forecast_df[date_col] = pd.to_datetime(forecast_df[date_col])
        
        # Plotear datos históricos
        ax.plot(historical_df[date_col], historical_df[value_col], 
                'o-', label='Datos Históricos', color='#2E86AB', 
                linewidth=2, markersize=5, alpha=0.8)
        
        # Plotear predicción
        ax.plot(forecast_df[date_col], forecast_df[forecast_col], 
                's-', label='Predicción', color='#A23B72', 
                linewidth=2, markersize=6, alpha=0.9)
        
        # Banda de confianza
        ax.fill_between(forecast_df[date_col], 
                        forecast_df[lower_col], 
                        forecast_df[upper_col], 
                        alpha=0.2, color='#A23B72', 
                        label='Intervalo de Confianza (95%)')
        
        # Configuración
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Fecha', fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Rotar etiquetas del eje X
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Guardar si se especifica
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gráfico guardado en: {save_path}")
        
        # Mostrar
        if show:
            plt.show()
        
        return fig
    
    def plot_simple(
        self,
        df: pd.DataFrame,
        date_col: str,
        value_col: str,
        title: str = 'Serie Temporal',
        ylabel: str = 'Valor',
        color: str = '#2E86AB',
        save_path: Optional[str] = None,
        show: bool = True
    ) -> plt.Figure:
        """
        Visualiza una serie temporal simple.
        
        Args:
            df: DataFrame con datos
            date_col: Nombre de la columna de fechas
            value_col: Nombre de la columna de valores
            title: Título del gráfico
            ylabel: Etiqueta del eje Y
            color: Color de la línea
            save_path: Ruta para guardar la imagen (opcional)
            show: Mostrar el gráfico
            
        Returns:
            Figure de matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Convertir fechas
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        # Plotear
        ax.plot(df[date_col], df[value_col], 
                'o-', color=color, linewidth=2, 
                markersize=5, alpha=0.8)
        
        # Configuración
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Fecha', fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gráfico guardado en: {save_path}")
        
        if show:
            plt.show()
        
        return fig
