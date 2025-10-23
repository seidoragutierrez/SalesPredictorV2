"""
Utilidades para manejo de fechas y series temporales.

Este módulo provee funciones para normalizar series temporales,
rellenar períodos faltantes y preparar datos para modelos predictivos.
"""

import pandas as pd
from typing import List, Optional, Dict, Union
from src.core.log_manager import get_logger

logger = get_logger(__name__)


def fill_missing_periods(
    df: pd.DataFrame,
    date_col: str,
    period_days: int = 1,
    value_cols: Optional[List[str]] = None,
    group_cols: Optional[List[str]] = None,
    fill_value: float = 0,
    agg_func: str = 'sum'
) -> pd.DataFrame:
    """
    Rellena períodos faltantes en una serie temporal con un valor específico.
    
    Agrega datos según la periodicidad especificada (días) y rellena los períodos
    faltantes entre el mínimo y máximo de fechas con el valor indicado (por defecto 0).
    
    Args:
        df: DataFrame con datos de ventas o serie temporal
        date_col: Nombre de la columna de fecha
        period_days: Periodicidad en días:
            - 1 = diario
            - 7 = semanal
            - 30/31 = mensual aproximado (mejor usar freq='MS' para inicio de mes)
            - Cualquier número entero de días
        value_cols: Columnas numéricas a agregar/mantener. 
                   Si None, usa todas las columnas numéricas excepto date_col y group_cols
        group_cols: Columnas de agrupación (ej. ['ItemCode', 'CardCode']).
                   Rellena períodos para cada combinación de grupos.
                   Si None, trata toda la serie como un único grupo.
        fill_value: Valor con el que rellenar períodos faltantes (por defecto 0).
                   Use 0 si ausencia = "no hubo ventas"
                   Use None/NaN si ausencia = "dato no observado"
        agg_func: Función de agregación para consolidar múltiples registros en un período.
                 Opciones: 'sum', 'mean', 'max', 'min', 'first', 'last'
                 
    Returns:
        DataFrame con períodos completos (sin gaps) y fechas ordenadas.
        Columnas: [date_col] + group_cols + value_cols
        
    Examples:
        >>> # Rellenar días faltantes con ceros (serie diaria)
        >>> filled = fill_missing_periods(df, 'DocDate', period_days=1, 
        ...                               value_cols=['Quantity'], fill_value=0)
        
        >>> # Rellenar semanas faltantes por artículo
        >>> filled = fill_missing_periods(df, 'WeekStartDate', period_days=7,
        ...                               value_cols=['WeeklyQuantity'],
        ...                               group_cols=['ItemCode'], fill_value=0)
        
        >>> # Rellenar meses con NaN (para indicar dato faltante)
        >>> filled = fill_missing_periods(df, 'YearMonth', period_days=30,
        ...                               value_cols=['MonthlyQuantity'],
        ...                               fill_value=None)
    
    Notes:
        - Para semanas, mejor usar period_days=7 y asegurar que date_col contenga
          fechas de inicio de semana consistentes (ej. siempre lunes).
        - Para meses, considerar usar resample con freq='MS' (inicio de mes) o 'M' (fin).
        - La función suma registros duplicados dentro del mismo período antes de rellenar.
        - Rango de fechas: se usa min/max global. Si necesitas rango por grupo, 
          modifica la implementación.
    """
    if df.empty:
        logger.warning("DataFrame vacío recibido en fill_missing_periods")
        return df.copy()
    
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Determinar columnas de valores si no se especificaron
    if value_cols is None:
        exclude_cols = [date_col] + (group_cols or [])
        value_cols = [col for col in df.select_dtypes(include=['number']).columns 
                     if col not in exclude_cols]
        if not value_cols:
            logger.error(f"No se encontraron columnas numéricas para agregar")
            raise ValueError("No hay columnas numéricas disponibles")
        logger.info(f"Columnas de valores auto-detectadas: {value_cols}")
    
    # Validar que las columnas existen
    missing_cols = set(value_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Columnas no encontradas en DataFrame: {missing_cols}")
    
    if group_cols:
        missing_group_cols = set(group_cols) - set(df.columns)
        if missing_group_cols:
            raise ValueError(f"Columnas de grupo no encontradas: {missing_group_cols}")
    
    # Rango de fechas global
    min_date = df[date_col].min()
    max_date = df[date_col].max()
    
    logger.info(f"Rango de fechas: {min_date.date()} a {max_date.date()}")
    logger.info(f"Periodicidad: {period_days} día(s)")
    logger.info(f"Función de agregación: {agg_func}")
    
    # Crear rango completo de fechas según periodicidad
    full_date_range = pd.date_range(
        start=min_date,
        end=max_date,
        freq=f'{period_days}D'
    )
    
    total_periods = len(full_date_range)
    logger.info(f"Total de períodos esperados: {total_periods}")
    
    if group_cols:
        # Procesar por grupos
        frames = []
        grouped = df.groupby(group_cols)
        total_groups = len(grouped)
        
        logger.info(f"Procesando {total_groups} grupo(s)...")
        
        for idx, (group_name, group_df) in enumerate(grouped, 1):
            # Agregar por período
            group_df = group_df.set_index(date_col)
            aggregated = group_df[value_cols].resample(f'{period_days}D').agg(agg_func)
            
            # Rellenar períodos faltantes
            filled = aggregated.reindex(full_date_range, fill_value=fill_value)
            filled = filled.reset_index().rename(columns={'index': date_col})
            
            # Restaurar columnas de grupo
            if isinstance(group_name, tuple):
                for col, val in zip(group_cols, group_name):
                    filled[col] = val
            else:
                filled[group_cols[0]] = group_name
            
            frames.append(filled)
            
            if (idx % 100 == 0) or (idx == total_groups):
                logger.info(f"  Procesados {idx}/{total_groups} grupos")
        
        result = pd.concat(frames, ignore_index=True, sort=False)
        logger.info(f"Total de registros después de rellenar: {len(result)}")
        
    else:
        # Procesar serie única (sin grupos)
        df_indexed = df.set_index(date_col)
        aggregated = df_indexed[value_cols].resample(f'{period_days}D').agg(agg_func)
        
        # Rellenar períodos faltantes
        filled = aggregated.reindex(full_date_range, fill_value=fill_value)
        result = filled.reset_index().rename(columns={'index': date_col})
        
        original_periods = len(aggregated)
        added_periods = len(result) - original_periods
        logger.info(f"Períodos originales: {original_periods}")
        logger.info(f"Períodos añadidos: {added_periods}")
        logger.info(f"Total períodos: {len(result)}")
    
    # Ordenar columnas: date_col, group_cols, value_cols
    cols_order = [date_col] + (group_cols or []) + value_cols
    cols_order = [c for c in cols_order if c in result.columns]
    result = result[cols_order]
    
    # Ordenar por fecha (y grupos si existen)
    sort_cols = (group_cols or []) + [date_col]
    result = result.sort_values(sort_cols).reset_index(drop=True)
    
    return result


def prepare_for_prophet(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    fill_missing: bool = True,
    period_days: int = 1,
    group_col: Optional[str] = None
) -> Union[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Prepara un DataFrame para usar con Prophet (renombra a 'ds' y 'y').
    
    Args:
        df: DataFrame con datos temporales
        date_col: Columna de fecha
        value_col: Columna de valores a predecir
        fill_missing: Si True, rellena períodos faltantes con ceros
        period_days: Periodicidad en días (solo si fill_missing=True)
        group_col: Si se especifica, retorna un dict {grupo: df_preparado}
        
    Returns:
        DataFrame con columnas 'ds' (fecha) y 'y' (valor),
        o dict de DataFrames si group_col está especificado
        
    Example:
        >>> # Serie única
        >>> prophet_df = prepare_for_prophet(df, 'DocDate', 'Quantity')
        >>> 
        >>> # Por grupos
        >>> prophet_dfs = prepare_for_prophet(df, 'WeekStartDate', 'WeeklyQuantity', 
        ...                                    group_col='ItemCode')
        >>> for item, item_df in prophet_dfs.items():
        ...     predictor.fit(item_df)
    """
    df = df.copy()
    
    if fill_missing:
        logger.info(f"Rellenando períodos faltantes antes de preparar para Prophet...")
        df = fill_missing_periods(
            df,
            date_col=date_col,
            period_days=period_days,
            value_cols=[value_col],
            group_cols=[group_col] if group_col else None,
            fill_value=0
        )
    
    if group_col:
        # Retornar diccionario de DataFrames por grupo
        result = {}
        for group_name, group_df in df.groupby(group_col):
            prepared = group_df[[date_col, value_col]].rename(columns={
                date_col: 'ds',
                value_col: 'y'
            })
            result[group_name] = prepared
        logger.info(f"Preparados {len(result)} grupos para Prophet")
        return result
    else:
        # Retornar DataFrame único
        prepared = df[[date_col, value_col]].rename(columns={
            date_col: 'ds',
            value_col: 'y'
        })
        logger.info(f"DataFrame preparado para Prophet: {len(prepared)} registros")
        return prepared
