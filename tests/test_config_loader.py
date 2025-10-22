"""
Tests para la clase ConfigLoader.
"""
import pytest
from pathlib import Path
import tempfile
import yaml
from src.utils.config_loader import ConfigLoader


@pytest.fixture
def sample_config_file():
    """Crea un archivo de configuración temporal para las pruebas."""
    config_data = {
        'database': {
            'server': 'GUTI',
            'database': 'Amistad',
            'username': 'sa',
            'password': '1234',
            'driver': 'ODBC Driver 17 for SQL Server'
        },
        'logging': {
            'level': 'INFO',
            'format': '%(asctime)s - %(levelname)s - %(message)s'
        },
        'simple_value': 'test'
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
        yaml.dump(config_data, f)
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    Path(temp_path).unlink()


def test_load_config_success(sample_config_file):
    """Test que se carga correctamente un archivo de configuración."""
    config = ConfigLoader(sample_config_file)
    assert config._config is not None
    assert 'database' in config._config


def test_load_config_file_not_found():
    """Test que lanza excepción si el archivo no existe."""
    with pytest.raises(FileNotFoundError):
        ConfigLoader('non_existent_file.yaml')


def test_get_simple_value(sample_config_file):
    """Test para obtener un valor simple."""
    config = ConfigLoader(sample_config_file)
    assert config.get('simple_value') == 'test'


def test_get_nested_value(sample_config_file):
    """Test para obtener un valor anidado usando notación de puntos."""
    config = ConfigLoader(sample_config_file)
    assert config.get('database.server') == 'GUTI'
    assert config.get('database.database') == 'Amistad'
    assert config.get('database.username') == 'sa'


def test_get_with_default(sample_config_file):
    """Test para obtener un valor con valor por defecto."""
    config = ConfigLoader(sample_config_file)
    assert config.get('non_existent_key', 'default') == 'default'
    assert config.get('database.port', 1433) == 1433


def test_get_section(sample_config_file):
    """Test para obtener una sección completa."""
    config = ConfigLoader(sample_config_file)
    db_config = config.get_section('database')
    
    assert isinstance(db_config, dict)
    assert db_config['server'] == 'GUTI'
    assert db_config['database'] == 'Amistad'


def test_get_section_not_found(sample_config_file):
    """Test que lanza excepción si la sección no existe."""
    config = ConfigLoader(sample_config_file)
    with pytest.raises(KeyError):
        config.get_section('non_existent_section')


def test_get_all(sample_config_file):
    """Test para obtener toda la configuración."""
    config = ConfigLoader(sample_config_file)
    all_config = config.get_all()
    
    assert isinstance(all_config, dict)
    assert 'database' in all_config
    assert 'logging' in all_config
    assert 'simple_value' in all_config


def test_has_key(sample_config_file):
    """Test para verificar si una clave existe."""
    config = ConfigLoader(sample_config_file)
    
    assert config.has_key('database.server') is True
    assert config.has_key('database.non_existent') is False
    assert config.has_key('non_existent_section') is False


def test_reload(sample_config_file):
    """Test para recargar la configuración."""
    config = ConfigLoader(sample_config_file)
    
    # Modificar el archivo
    with open(sample_config_file, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    data['simple_value'] = 'modified'
    with open(sample_config_file, 'w', encoding='utf-8') as f:
        yaml.dump(data, f)
    
    # Recargar
    config.reload()
    assert config.get('simple_value') == 'modified'


def test_real_database_config():
    """Test con el archivo de configuración real del proyecto."""
    config_path = Path(__file__).parent.parent / 'config' / 'database_config.yaml'
    
    if config_path.exists():
        config = ConfigLoader(config_path)
        
        # Verificar que se pueden leer las propiedades
        assert config.has_key('database')
        server = config.get('database.server')
        database = config.get('database.database')
        
        assert server is not None
        assert database is not None
        
        # Verificar get_section
        db_config = config.get_section('database')
        assert 'server' in db_config
        assert 'database' in db_config
        assert 'username' in db_config
