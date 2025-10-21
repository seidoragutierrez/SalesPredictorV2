"""
Definición de nombres de columnas para datos de productos de SAP.

Este módulo centraliza todos los nombres de columnas utilizados en las consultas
SQL a las tablas de productos de SAP (OITM) para evitar hardcoding de strings
en el código y facilitar el mantenimiento.
"""

from enum import Enum


class ProductColumns(str, Enum):
    """Nombres de columnas para tabla de productos SAP (OITM)."""
    
    # Campos de identificación
    ITEM_CODE = 'ItemCode'
    ITEM_NAME = 'ItemName'
    
    # Campos de clasificación
    ITMS_GRP_COD = 'ItmsGrpCod'
    ITEM_GROUP = 'ItemGroup'
    
    # Campos de estado
    VALID_FOR = 'validFor'
    
    # Nombres de tablas
    TABLE_OITM = 'OITM'
    
    def __str__(self) -> str:
        return self.value
    
    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)


class ProductQueryValues(str, Enum):
    """Valores constantes usados en queries de productos."""
    
    ACTIVE = 'Y'
    INACTIVE = 'N'

    def __str__(self) -> str:
        return self.value

    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)   
