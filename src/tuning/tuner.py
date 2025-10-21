"""
Orquestador de tuning de hiperparámetros para modelos Prophet.
Coordina estrategias de búsqueda y gestiona resultados.
"""

from typing import Dict, Any, List, Optional
import pandas as pd

try:
    from ..core.log_manager import get_logger
    from ..core.config import config, AutoTuningConfig
    from .strategies import (
        GridSearchStrategy, 
        RandomSearchStrategy, 
        BayesianSearchStrategy,
        OptunaSearchStrategy
    )
except ImportError:
    from src.core.log_manager import get_logger
    from src.core.config import config, AutoTuningConfig
    from src.tuning.strategies import (
        GridSearchStrategy, 
        RandomSearchStrategy, 
        BayesianSearchStrategy,
        OptunaSearchStrategy
    )

logger = get_logger(__name__)


class Tuner:
    """
    Orquestador de auto-tuning de modelos Prophet.
    Coordina estrategias de búsqueda y gestiona resultados.
    """
    
    def __init__(self, auto_tuning_config: Optional[AutoTuningConfig] = None, 
                 holidays_df: Optional[pd.DataFrame] = None,
                 consider_holidays: bool = True):
        """
        Inicializa el tuner.
        
        Args:
            auto_tuning_config: Configuración de auto-tuning (usa global si es None)
            holidays_df: DataFrame de holidays para Prophet (opcional)
        """
        self.config: AutoTuningConfig = auto_tuning_config or config.auto_tuning  # type: ignore
        
        if not self.config:
            raise ValueError("No hay configuración de auto-tuning disponible")

        # Si consider_holidays es False, ignoramos holidays_df incluso si se pasó
        self.consider_holidays = bool(consider_holidays)
        self.holidays_df = holidays_df if self.consider_holidays else None

        self.strategy = None
        self.best_params: Dict[str, Any] = {}
        self.best_score: float = float('inf')
        self.results: List[Dict[str, Any]] = []
    
    def tune(self, data: pd.DataFrame, product_code: str) -> Dict[str, Any]:
        """
        Ejecuta el proceso de auto-tuning para encontrar los mejores parámetros.
        
        Args:
            data: DataFrame con datos históricos (columnas: ds, y)
            product_code: Código del producto
            
        Returns:
            Diccionario con los mejores parámetros encontrados
        """
        logger.info(f"🔧 Iniciando auto-tuning para {product_code}")
        logger.info(f"📊 Método: {self.config.method}, Métrica: {self.config.metric}")
        
        # Validar datos mínimos
        if len(data) < 365:
            logger.warning("Datos insuficientes para auto-tuning confiable (< 1 año)")
        
        # Seleccionar e instanciar estrategia (pasar holidays_df)
        if self.config.method == "grid":
            self.strategy = GridSearchStrategy(self.config, holidays_df=self.holidays_df)
        elif self.config.method == "random":
            self.strategy = RandomSearchStrategy(self.config, holidays_df=self.holidays_df)
        elif self.config.method == "bayesian":
            self.strategy = BayesianSearchStrategy(self.config, holidays_df=self.holidays_df)
        elif self.config.method == "optuna":
            self.strategy = OptunaSearchStrategy(self.config, holidays_df=self.holidays_df)
        else:
            raise ValueError(f"Método no soportado: {self.config.method}")
        
        # Ejecutar búsqueda
        best_params = self.strategy.search(data)
        
        # Actualizar estado
        self.best_params = best_params
        self.best_score = self.strategy.best_score
        self.results = self.strategy.results
        
        # Guardar mejores parámetros si está configurado
        if self.config.save_best_params:
            self._save_best_params(best_params, product_code)
        
        logger.info(f"✅ Auto-tuning completado")
        logger.info(f"🎯 Mejor {self.config.metric.upper()}: {self.best_score:.4f}")
        logger.info(f"📋 Mejores parámetros: {best_params}")
        
        return best_params
    
    def _save_best_params(self, params: Dict[str, Any], product_code: str) -> None:
        """
        Guarda los mejores parámetros encontrados por auto-tuning.
        
        Args:
            params: Parámetros óptimos
            product_code: Código del producto
        """
        import yaml
        from pathlib import Path
        
        output_path = Path(self.config.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Cargar archivo existente o crear uno nuevo
        if output_path.exists():
            try:
                with open(output_path, 'r', encoding='utf-8') as f:
                    best_params = yaml.safe_load(f) or {}
            except (yaml.YAMLError, IOError) as e:
                logger.warning(f"Error leyendo archivo YAML existente {output_path}: {e}. Creando nuevo archivo.")
                best_params = {}
        else:
            best_params = {}
        
        # Actualizar con nuevos parámetros
        best_params[product_code] = params
        
        # Guardar
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(best_params, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"✅ Mejores parámetros guardados para {product_code}")
    
    def get_top_n_results(self, n: int = 5) -> List[Dict[str, Any]]:
        """
        Obtiene los n mejores resultados.
        
        Args:
            n: Número de resultados a retornar
            
        Returns:
            Lista de los n mejores resultados
        """
        sorted_results = sorted(self.results, key=lambda x: x['score'])
        return sorted_results[:n]
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Obtiene todos los resultados como DataFrame.
        
        Returns:
            DataFrame con todos los resultados
        """
        if not self.results:
            return pd.DataFrame()
        
        # Convertir a DataFrame
        rows = []
        for result in self.results:
            row = result['params'].copy()
            row['score'] = result['score']
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df = df.sort_values('score')
        
        return df
    
    def save_results(self, filepath: str) -> None:
        """
        Guarda los resultados del tuning a un archivo CSV.
        
        Args:
            filepath: Ruta del archivo
        """
        df = self.get_results_dataframe()
        df.to_csv(filepath, index=False)
        logger.info(f"💾 Resultados guardados en: {filepath}")
    
    def plot_tuning_results(self, save_path: Optional[str] = None) -> None:
        """
        Visualiza los resultados del tuning.
        Si se usó Optuna, genera visualizaciones específicas de Optuna.
        
        Args:
            save_path: Ruta donde guardar la imagen (opcional)
        """
        # Si usamos Optuna, usar sus visualizaciones especializadas
        if isinstance(self.strategy, OptunaSearchStrategy):
            logger.info("📊 Generando visualizaciones de Optuna")
            self.strategy.plot_optimization_history(save_path)
            return
        
        # Visualizaciones estándar para otros métodos
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            df = self.get_results_dataframe()
            
            if df.empty:
                logger.warning("No hay resultados para visualizar")
                return
            
            # Crear figura
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Resultados del Auto-Tuning', fontsize=16, fontweight='bold')
            
            # 1. Distribución de scores
            ax1 = axes[0, 0]
            sns.histplot(data=df, x='score', bins=30, kde=True, ax=ax1)
            ax1.axvline(self.best_score, color='r', linestyle='--', 
                       label=f'Mejor: {self.best_score:.4f}')
            ax1.set_title('Distribución de Scores')
            ax1.set_xlabel(f'{self.config.metric.upper()} Score')
            ax1.legend()
            
            # 2. Score vs changepoint_prior_scale
            if 'changepoint_prior_scale' in df.columns:
                ax2 = axes[0, 1]
                ax2.scatter(df['changepoint_prior_scale'], df['score'], alpha=0.6)
                ax2.set_title('Score vs Changepoint Prior Scale')
                ax2.set_xlabel('Changepoint Prior Scale')
                ax2.set_ylabel(f'{self.config.metric.upper()} Score')
                ax2.set_xscale('log')
            
            # 3. Score vs seasonality_prior_scale
            if 'seasonality_prior_scale' in df.columns:
                ax3 = axes[1, 0]
                ax3.scatter(df['seasonality_prior_scale'], df['score'], alpha=0.6)
                ax3.set_title('Score vs Seasonality Prior Scale')
                ax3.set_xlabel('Seasonality Prior Scale')
                ax3.set_ylabel(f'{self.config.metric.upper()} Score')
                ax3.set_xscale('log')
            
            # 4. Top 10 mejores combinaciones
            ax4 = axes[1, 1]
            top_10 = df.head(10)
            ax4.barh(range(len(top_10)), top_10['score'])
            ax4.set_title('Top 10 Mejores Scores')
            ax4.set_xlabel(f'{self.config.metric.upper()} Score')
            ax4.set_ylabel('Ranking')
            ax4.invert_yaxis()
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"📊 Gráfico guardado en: {save_path}")
            else:
                plt.show()
            
            plt.close()
            
        except ImportError:
            logger.warning("matplotlib/seaborn no disponibles para visualización")
        except Exception as e:
            logger.error(f"Error generando visualización: {e}")
