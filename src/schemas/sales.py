"""Schemas relacionados con ventas.

Nota: Pandera se usa para validación opcional de DataFrames. Hacemos la
importación de Pandera opcional para evitar errores en entornos donde no
esté instalado (por ejemplo durante tests ligeros).
"""

try:
    from pandera.typing import Series  # type: ignore
    from pandera import Field, SchemaModel  # type: ignore[import]
except Exception:
    # Pandera no está disponible; definimos valores por defecto mínimos.
    Series = None  # type: ignore
    Field = lambda *a, **k: None  # type: ignore
    SchemaModel = object  # type: ignore

from pydantic import BaseModel
import pandas as pd
from datetime import datetime


def to_datetime(series: pd.Series) -> pd.Series:
    """Convierte una serie a datetime, sin lanzar en valores inválidos."""
    return pd.to_datetime(series, errors="coerce")


class SalesSchema(SchemaModel):  # type: ignore
    DocDate: Series[pd.Timestamp] = Field(coerce=True, transform=to_datetime, nullable=False)  # type: ignore
    LastSale: Series[pd.Timestamp] = Field(coerce=True, transform=to_datetime, nullable=True)  # type: ignore
    ItemCode: Series[str] = Field(nullable=False)  # type: ignore
    Quantity: Series[float] = Field(coerce=True, nullable=False)  # type: ignore
    LineTotal: Series[float] = Field(coerce=True, nullable=False)  # type: ignore


class MonthlySalesSchema(SchemaModel):  # type: ignore
    """Schema para validar ventas agrupadas por mes."""
    ItemCode: Series[str] = Field(nullable=False)  # type: ignore
    YearMonth: Series[str] = Field(nullable=False)  # type: ignore
    Year: Series[int] = Field(coerce=True, nullable=False)  # type: ignore
    Month: Series[int] = Field(coerce=True, nullable=False)  # type: ignore
    MonthlyQuantity: Series[float] = Field(coerce=True, nullable=False)  # type: ignore


class Sales(BaseModel):
    """Pydantic model para transportar una fila validada de `SalesSchema`."""
    DocDate: datetime
    LastSale: datetime
    ItemCode: str
    Quantity: float
    LineTotal: float


class MonthlySales(BaseModel):
    """Pydantic model para transportar una fila validada de `MonthlySalesSchema`."""
    ItemCode: str
    YearMonth: str
    Year: int
    Month: int
    MonthlyQuantity: float


