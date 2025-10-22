"""
Módulo para cargar y gestionar configuraciones desde archivos YAML.
"""
import yaml
from pathlib import Path
from typing import Any, Dict, Optional, Union


class ConfigLoader:
    """Carga un YAML y permite acceso simple por clave (soporta 'a.b.c')."""

    def __init__(self, config_path: Union[str, Path]):
        """
        Inicializa el cargador de configuración.
        
        Args:
            config_path: Ruta al archivo YAML de configuración.
            
        Raises:
            FileNotFoundError: Si el archivo de configuración no existe.
        """
        self.path = Path(config_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {self.path}")
        self._data: Dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        """Recarga el YAML desde disco."""
        with self.path.open("r", encoding="utf-8") as f:
            self._data = yaml.safe_load(f) or {}

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        """
        Obtiene valor por clave con notación de puntos. Devuelve default si no existe.
        
        Args:
            key: Clave con notación de puntos (ej: 'database.server')
            default: Valor por defecto si no existe
            
        Returns:
            El valor o default
            
        Example:
            >>> config = ConfigLoader('config/database_config.yaml')
            >>> server = config.get('database.server')
            >>> port = config.get('database.port', 1433)
        """
        node: Any = self._data
        for part in key.split("."):
            if not isinstance(node, dict):
                return default
            node = node.get(part)
            if node is None:
                return default
        return node

    def get_all(self) -> Dict[str, Any]:
        """Devuelve copia de toda la configuración."""
        return dict(self._data)

    def __repr__(self) -> str:
        return f"ConfigLoader(path={self.path})"

