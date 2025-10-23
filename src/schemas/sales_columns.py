"""
Definición de nombres de columnas para datos de ventas de SAP.

Este módulo centraliza todos los nombres de columnas utilizados en las consultas
SQL a las tablas de ventas de SAP (OINV, INV1) para evitar hardcoding de strings
en el código y facilitar el mantenimiento.
"""

from enum import Enum


class SalesColumns(str, Enum):
    """Nombres de columnas para tablas de ventas SAP (OINV, INV1)."""
    
    # Campos de fecha
    DOC_DATE = 'DocDate'
    LAST_SALE = 'LastSale'
    
    # Campos de documento
    DOC_ENTRY = 'DocEntry'
    DOC_NUM = 'DocNum'
    CANCELED = 'CANCELED'
    
    # Campos de cliente
    CARD_CODE = 'CardCode'
    CARD_NAME = 'CardName'
    
    # Campos de artículo/línea
    ITEM_CODE = 'ItemCode'
    QUANTITY = 'Quantity'
    LINE_TOTAL = 'LineTotal'
    
    # Campos calculados/agregados
    YEAR = 'Year'
    MONTH = 'Month'
    YEAR_MONTH = 'YearMonth'
    MONTHLY_QUANTITY = 'MonthlyQuantity'
    
    # Campos para ventas semanales
    WEEK_START_DATE = 'WeekStartDate'
    YEAR_WEEK = 'YearWeek'
    WEEK_NUMBER = 'WeekNumber'
    WEEKLY_QUANTITY = 'WeeklyQuantity'
    
    # Nombres de tablas
    TABLE_OINV = 'OINV'
    TABLE_INV1 = 'INV1'
    
    def __str__(self) -> str:
        return self.value

    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)

class SalesQueryValues(str, Enum):
    """Valores constantes usados en queries de ventas."""
    
    NOT_CANCELED = 'N'
    CANCELED = 'Y'
    
    def __str__(self) -> str:
        return self.value

    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)