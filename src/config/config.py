"""
Configuración simple de la aplicación.
Lee database_config.yaml y expone funciones para obtener parámetros.
"""
from pathlib import Path
from typing import Any, Optional

from .config_loader import ConfigLoader


# Ruta al directorio de configs (project_root/config/)
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
DB_CONFIG_FILE = CONFIG_DIR / "database_config.yaml"

# Cargador YAML
_loader = ConfigLoader(DB_CONFIG_FILE)


def get_config(key: str, subkey: Optional[str] = None, default: Any = None) -> Any:
    """
    Obtiene un parámetro del YAML de configuración.
    
    Args:
        key: Clave principal (ej: 'database')
        subkey: Subclave opcional (ej: 'server')
        default: Valor por defecto si no existe
        
    Returns:
        El valor o default si no existe
        
    Examples:
        >>> get_config('database', 'server')
        'GUTI'
        >>> get_config('database')
        {'server': 'GUTI', 'name': 'Amistad', ...}
    """
    if subkey:
        full_key = f"{key}.{subkey}"
    else:
        full_key = key
    return _loader.get(full_key, default)


def get_connection_string() -> str:
    """Construye el connection string para SQL Server."""
    driver = get_config('database', 'driver', 'ODBC Driver 17 for SQL Server')
    server = get_config('database', 'server', '')
    database = get_config('database', 'name', '')
    username = get_config('database', 'username')
    password = get_config('database', 'password')
    timeout = get_config('database', 'timeout', 30)
    
    if not username:
        # Autenticación Windows
        return f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};Trusted_Connection=yes;Connection Timeout={timeout};"
    else:
        # Autenticación SQL
        return f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};UID={username};PWD={password};Connection Timeout={timeout};"


def get_db_timeout() -> int:
    """Obtiene el timeout de BD en segundos."""
    return int(get_config('database', 'timeout', 30))
