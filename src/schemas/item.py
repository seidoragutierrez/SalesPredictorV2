from pandera.typing import Series
from pandera import Field, SchemaModel  # type: ignore[import]
from pydantic import BaseModel
import pandas as pd

def y_n_to_bool(series: pd.Series) -> pd.Series:
    return series.map({"Y": True, "N": False}).astype(bool)

class ItemSchema(SchemaModel):  # type: ignore
    ItemCode: Series[str] = Field(nullable=False)
    ItemName: Series[str] = Field(nullable=False)
    ItemGroup: Series[int] = Field(coerce=True)
    IsActive: Series[bool] = Field(coerce=True, transform=y_n_to_bool)


class Item(BaseModel):
    ItemCode: str
    ItemName: str
    ItemGroup: int
    IsActive: bool

