"""
Estrategias de búsqueda de hiperparámetros para modelos Prophet.
Implementa grid search, random search, bayesian search y optuna.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import itertools
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from tqdm import tqdm

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

try:
    from ..core.log_manager import get_logger
    from ..core.config import AutoTuningConfig
    from ..preprocessing.normalizers import create_normalizer, NormalizerType
except ImportError:
    from src.core.log_manager import get_logger
    from src.core.config import AutoTuningConfig
    from src.preprocessing.normalizers import create_normalizer, NormalizerType

logger = get_logger(__name__)


class SearchStrategy(ABC):
    """
    Clase base abstracta para estrategias de búsqueda de hiperparámetros.
    """
    
    def __init__(self, config: AutoTuningConfig, holidays_df: Optional[pd.DataFrame] = None):
        """
        Inicializa la estrategia.
        
        Args:
            config: Configuración de auto-tuning
            holidays_df: DataFrame de holidays para Prophet (opcional)
        """
        self.config = config
        self.holidays_df = holidays_df
        self.results: List[Dict[str, Any]] = []
        self.best_params: Dict[str, Any] = {}
        self.best_score: float = float('inf')
        
        if holidays_df is not None:
            logger.info(f"✅ Holidays habilitados para tuning: {len(holidays_df)} festivos cargados")
    
    @abstractmethod
    def search(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Ejecuta la búsqueda de parámetros.
        
        Args:
            data: DataFrame con datos históricos (columnas: ds, y)
            
        Returns:
            Mejores parámetros encontrados
        """
        pass

    def evaluate_params(self, data: pd.DataFrame, params: Dict[str, Any], normalizer_type: str = "none") -> float:
        """
        Evalúa un conjunto de parámetros usando validación cruzada.
        Si la validación cruzada falla (datos insuficientes), usa evaluación alternativa.
        
        Args:
            data: Datos históricos
            params: Parámetros del modelo (sin incluir normalizer_type)
            normalizer_type: Tipo de normalización a aplicar (default: "none" - sin normalización)
            
        Returns:
            Score (menor es mejor)
        """
        # Suprimir completamente stdout/stderr durante toda la evaluación
        from src.core.log_manager import suppress_stdout_stderr

        with suppress_stdout_stderr():
            try:
                # No modificar el dict original de params
                eval_params = params.copy()
                
                # Remover normalizer_type de eval_params si existe (no es parámetro de Prophet)
                eval_params.pop('normalizer_type', None)

                # Aplicar normalización solo si no es "none"
                normalizer = None
                if normalizer_type and normalizer_type.lower() != "none":
                    normalizer = create_normalizer(normalizer_type)
                    data_transformed = data.copy()
                    data_transformed['y'] = normalizer.fit_transform(np.array(data['y'].values))
                    training_data = data_transformed
                else:
                    training_data = data.copy()

                # Agregar holidays si están disponibles
                if self.holidays_df is not None:
                    eval_params['holidays'] = self.holidays_df

                # Crear y entrenar modelo
                model = Prophet(**eval_params)
                model.fit(training_data)

                # Intentar validación cruzada
                cv_config = self.config.cross_validation
                df_cv = cross_validation(
                    model,
                    horizon=cv_config.get('horizon', '30 days'),
                    period=cv_config.get('period', '90 days'),
                    initial=cv_config.get('initial', '365 days'),
                    parallel=None
                )

                # CORRECCIÓN CRÍTICA: Prophet's cross_validation devuelve TANTO 'y' COMO 'yhat' en escala transformada
                # porque extrae los valores 'y' del DataFrame de entrenamiento (que está transformado)
                # Por lo tanto, debemos invertir la normalización en AMBOS para calcular métricas en escala original
                if normalizer is not None:
                    # Invertir transformación en valores reales (y) Y en predicciones (yhat)
                    df_cv['y'] = normalizer.inverse_transform(np.array(df_cv['y'].values))
                    df_cv['yhat'] = normalizer.inverse_transform(np.array(df_cv['yhat'].values))
                    if 'yhat_lower' in df_cv.columns:
                        df_cv['yhat_lower'] = normalizer.inverse_transform(np.array(df_cv['yhat_lower'].values))
                    if 'yhat_upper' in df_cv.columns:
                        df_cv['yhat_upper'] = normalizer.inverse_transform(np.array(df_cv['yhat_upper'].values))

                # Calcular métricas proporcionadas por Prophet
                df_metrics = performance_metrics(df_cv)

                metric_name = self.config.metric.lower()

                # Métricas personalizadas: SMAPE y MASE
                if metric_name == 'smape':
                    if df_cv is None or 'y' not in df_cv.columns or 'yhat' not in df_cv.columns:
                        logger.error("No hay datos de cross-validation para calcular SMAPE")
                        return float('inf')
                    y = df_cv['y'].values.astype(float)
                    yhat = df_cv['yhat'].values.astype(float)
                    denom = (np.abs(y) + np.abs(yhat)) / 2.0
                    mask = denom != 0
                    if not np.any(mask):
                        return float('inf')
                    score = np.mean(np.abs(yhat[mask] - y[mask]) / denom[mask]) * 100.0
                    return float(score)

                if metric_name == 'mase':
                    if df_cv is None or 'y' not in df_cv.columns or 'yhat' not in df_cv.columns:
                        logger.error("No hay datos de cross-validation para calcular MASE")
                        return float('inf')
                    y = df_cv['y'].values.astype(float)
                    yhat = df_cv['yhat'].values.astype(float)
                    # Necesitamos el histórico ORIGINAL para calcular el denominador (naive lag-1)
                    try:
                        y_train_original = data['y'].values.astype(float)
                    except Exception:
                        logger.error("No hay histórico disponible para calcular MASE")
                        return float('inf')
                    m = 1
                    if y_train_original.size <= m:
                        return float('inf')
                    scale = np.mean(np.abs(y_train_original[m:] - y_train_original[:-m]))
                    if scale == 0:
                        return float('inf')
                    score = np.mean(np.abs(y - yhat)) / scale
                    return float(score)

                # Si la métrica está en df_metrics, usarla
                if df_metrics is not None and hasattr(df_metrics, 'columns') and metric_name in df_metrics.columns:
                    score = df_metrics[metric_name].mean()
                    return float(score)

                # Fallback a MAPE si no existe la métrica solicitada
                logger.warning(f"Métrica '{metric_name}' no encontrada en performance_metrics, usando 'mape' como fallback")
                if df_metrics is not None and 'mape' in df_metrics.columns:
                    return float(df_metrics['mape'].mean())
                logger.error("No se pudo calcular la métrica. Retornando score infinito.")
                return float('inf')
 
                
            except Exception as e:
                logger.warning(f"Validación cruzada falló ({e}), usando evaluación alternativa")
                
                # Fallback: evaluación simple con datos limitados
                try:
                    # Si tenemos al menos 14 días de datos, hacer evaluación simple
                    if len(data) < 14:
                        logger.error("Datos insuficientes incluso para evaluación alternativa")
                        return float('inf')
                    
                    # Dividir datos en train/test (80/20)
                    train_size = int(len(data) * 0.8)
                    train_data_original = data.iloc[:train_size]
                    test_data_original = data.iloc[train_size:]
                    
                    if len(train_data_original) < 7 or len(test_data_original) < 3:
                        logger.error("Datos insuficientes para train/test split")
                        return float('inf')
                    
                    # Aplicar normalización solo si no es "none"
                    fallback_normalizer = None
                    if normalizer_type and normalizer_type.lower() != "none":
                        fallback_normalizer = create_normalizer(normalizer_type)  # type: ignore
                        train_data = train_data_original.copy()
                        train_data['y'] = fallback_normalizer.fit_transform(np.array(train_data_original['y'].values))
                    else:
                        train_data = train_data_original.copy()
                    
                    # Agregar holidays si están disponibles (también en fallback)
                    eval_params_fallback = eval_params.copy()
                    if self.holidays_df is not None:
                        eval_params_fallback['holidays'] = self.holidays_df
                    
                    # Entrenar modelo con datos de entrenamiento
                    model = Prophet(**eval_params_fallback)
                    model.fit(train_data)
                    
                    # Hacer predicción para el período de test
                    future = model.make_future_dataframe(periods=len(test_data_original), freq='D')
                    forecast = model.predict(future)
                    
                    # Obtener predicciones para el período de test
                    forecast_test = forecast.iloc[-len(test_data_original):]
                    
                    # Revertir normalización en predicciones (solo si hay normalización)
                    y_true = test_data_original['y'].values
                    if fallback_normalizer is not None:
                        y_pred = fallback_normalizer.inverse_transform(np.array(forecast_test['yhat'].values))
                    else:
                        y_pred = forecast_test['yhat'].values
                    
                    # Evitar división por cero
                    mask = y_true != 0
                    if not np.any(mask):
                        return float('inf')
                    
                    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
                    
                    logger.debug(f"Evaluación alternativa - MAPE: {mape:.2f}%")
                    return float(mape)
                    
                except Exception as fallback_error:
                    logger.error(f"Evaluación alternativa también falló: {fallback_error}")
                    return float('inf')
    
    def update_best(self, params: Dict[str, Any], score: float) -> None:
        """
        Actualiza los mejores parámetros si el score es mejor.
        
        Args:
            params: Parámetros evaluados
            score: Score obtenido
        """
        self.results.append({
            'params': params.copy(),
            'score': score
        })
        
        if score < self.best_score:
            self.best_score = score
            self.best_params = params.copy()
            logger.debug(f"Nuevo mejor score: {score:.4f} con params: {params}")


class GridSearchStrategy(SearchStrategy):
    """
    Estrategia de búsqueda exhaustiva por grid.
    Evalúa todas las combinaciones posibles de parámetros.
    """
    
    def search(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Ejecuta búsqueda por grid.
        
        Args:
            data: Datos históricos
            
        Returns:
            Mejores parámetros
        """
        param_grid = self.config.param_grid
        
        # Generar todas las combinaciones
        keys = list(param_grid.keys())
        values = [param_grid[k] for k in keys]
        combinations = list(itertools.product(*values))
        
        total_combinations = len(combinations)
        logger.info(f"🔍 Evaluando {total_combinations} combinaciones de parámetros")
        
        # Evaluar cada combinación
        for combination in tqdm(combinations, desc="Grid Search"):
            params = dict(zip(keys, combination))
            # Extraer normalizer_type si está en los parámetros (default: "none")
            normalizer_type = params.get('normalizer_type', 'none')
            score = self.evaluate_params(data, params, normalizer_type=normalizer_type)
            self.update_best(params, score)
        
        return self.best_params


class RandomSearchStrategy(SearchStrategy):
    """
    Estrategia de búsqueda aleatoria de parámetros.
    Evalúa un número limitado de combinaciones aleatorias.
    """
    
    def search(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Ejecuta búsqueda aleatoria.
        
        Args:
            data: Datos históricos
            
        Returns:
            Mejores parámetros
        """
        param_grid = self.config.param_grid
        max_iterations = min(self.config.max_iterations, 100)
        
        logger.info(f"🎲 Evaluando {max_iterations} combinaciones aleatorias")
        
        for _ in tqdm(range(max_iterations), desc="Random Search"):
            # Seleccionar parámetros aleatorios
            params = {}
            for key, values in param_grid.items():
                params[key] = np.random.choice(values)
            
            # Extraer normalizer_type si está en los parámetros (default: "none")
            normalizer_type = params.get('normalizer_type', 'none')
            score = self.evaluate_params(data, params, normalizer_type=normalizer_type)
            self.update_best(params, score)
        
        return self.best_params


class BayesianSearchStrategy(SearchStrategy):
    """
    Estrategia de búsqueda bayesiana de parámetros.
    Por ahora usa implementación simplificada (fallback a random search).
    TODO: Implementar búsqueda bayesiana completa con scikit-optimize.
    """
    
    def search(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Ejecuta búsqueda bayesiana (implementación simplificada).
        
        Args:
            data: Datos históricos
            
        Returns:
            Mejores parámetros
        """
        logger.info("🧠 Búsqueda bayesiana (implementación simplificada)")
        logger.warning("Para búsqueda bayesiana completa, considere usar scikit-optimize")
        
        # Por ahora, usa búsqueda aleatoria
        random_strategy = RandomSearchStrategy(self.config)
        self.best_params = random_strategy.search(data)
        self.best_score = random_strategy.best_score
        self.results = random_strategy.results
        
        return self.best_params


class OptunaSearchStrategy(SearchStrategy):
    """
    Estrategia de búsqueda de hiperparámetros usando Optuna.
    Utiliza Tree-structured Parzen Estimator (TPE) y pruning automático
    para acelerar la búsqueda.
    """
    
    def __init__(self, config: AutoTuningConfig, holidays_df: Optional[pd.DataFrame] = None):
        """
        Inicializa la estrategia Optuna.
        
        Args:
            config: Configuración de auto-tuning
            holidays_df: DataFrame de holidays para Prophet (opcional)
            
        Raises:
            ImportError: Si Optuna no está instalado
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError(
                "Optuna no está instalado. Instálalo con: pip install optuna"
            )
        
        super().__init__(config, holidays_df=holidays_df)
        self.study: Optional["optuna.Study"] = None
        self.data: Optional[pd.DataFrame] = None
    
    def search(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Ejecuta búsqueda con Optuna usando TPE y pruning.
        
        Args:
            data: Datos históricos
            
        Returns:
            Mejores parámetros
        """
        logger.info("🚀 Iniciando búsqueda con Optuna (TPE + Pruning)")
        
        self.data = data
        
        # Configurar sampler (TPE) y pruner (MedianPruner)
        sampler = TPESampler(seed=42)
        pruner = MedianPruner(
            n_startup_trials=5,  # Esperar 5 trials antes de empezar a podar
            n_warmup_steps=3,    # Evaluar al menos 3 pasos antes de podar
        )
        
        # Crear estudio de Optuna
        # Minimizar la métrica (menor es mejor para MAPE, RMSE, MAE)
        self.study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            study_name=f"prophet_tuning_{self.config.metric}"
        )
        
        # Suprimir logs verbosos de Optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        # Ejecutar optimización
        max_iterations = min(self.config.max_iterations, 100)
        logger.info(f"🎯 Ejecutando {max_iterations} trials con Optuna")
        
        # Usar tqdm para mostrar progreso
        with tqdm(total=max_iterations, desc="Optuna Search") as pbar:
            def callback(study: "optuna.Study", trial: "optuna.Trial") -> None:
                pbar.update(1)
                # Actualizar descripción con mejor score actual
                pbar.set_postfix({"Best Score": f"{study.best_value:.4f}"})
            
            self.study.optimize(
                self._objective,
                n_trials=max_iterations,
                callbacks=[callback],
                show_progress_bar=False  # Usamos nuestra propia barra con tqdm
            )
        
        # Obtener mejores parámetros
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        # Convertir trials a formato de resultados
        for trial in self.study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                self.results.append({
                    'params': trial.params.copy(),
                    'score': trial.value
                })
        
        logger.info(f"✅ Optuna completado - {len(self.study.trials)} trials evaluados")
        logger.info(f"🎯 Mejor score: {self.best_score:.4f}")
        
        return self.best_params
    
    def _objective(self, trial: "optuna.Trial") -> float:
        """
        Función objetivo para Optuna.
        Define el espacio de búsqueda y evalúa parámetros.
        
        Args:
            trial: Trial de Optuna
            
        Returns:
            Score (menor es mejor)
        """
        param_grid = self.config.param_grid
        
        # Construir parámetros usando suggest_* de Optuna
        params = {}
        
        # normalizer_type (categórico)
        if 'normalizer_type' in param_grid:
            values = param_grid['normalizer_type']
            if isinstance(values, list) and len(values) > 1:
                params['normalizer_type'] = trial.suggest_categorical('normalizer_type', values)
            else:
                params['normalizer_type'] = values[0] if isinstance(values, list) else values
        else:
            # Default si no está especificado: sin normalización
            params['normalizer_type'] = 'none'
        
        # growth (categórico)
        if 'growth' in param_grid:
            values = param_grid['growth']
            if isinstance(values, list) and len(values) > 1:
                params['growth'] = trial.suggest_categorical('growth', values)
            else:
                params['growth'] = values[0] if isinstance(values, list) else values
        
        # changepoint_prior_scale (logarítmico)
        if 'changepoint_prior_scale' in param_grid:
            values = param_grid['changepoint_prior_scale']
            if len(values) > 1:
                params['changepoint_prior_scale'] = trial.suggest_float(
                    'changepoint_prior_scale',
                    min(values),
                    max(values),
                    log=True  # Búsqueda logarítmica para mejor exploración
                )
            else:
                params['changepoint_prior_scale'] = values[0]
        
        # seasonality_prior_scale (logarítmico)
        if 'seasonality_prior_scale' in param_grid:
            values = param_grid['seasonality_prior_scale']
            if len(values) > 1:
                params['seasonality_prior_scale'] = trial.suggest_float(
                    'seasonality_prior_scale',
                    min(values),
                    max(values),
                    log=True
                )
            else:
                params['seasonality_prior_scale'] = values[0]
        
        # seasonality_mode (categórico)
        if 'seasonality_mode' in param_grid:
            values = param_grid['seasonality_mode']
            if len(values) > 1:
                params['seasonality_mode'] = trial.suggest_categorical(
                    'seasonality_mode',
                    values
                )
            else:
                params['seasonality_mode'] = values[0]
        
        # yearly_seasonality (categórico/boolean)
        if 'yearly_seasonality' in param_grid:
            values = param_grid['yearly_seasonality']
            if isinstance(values, list) and len(values) > 1:
                params['yearly_seasonality'] = trial.suggest_categorical(
                    'yearly_seasonality',
                    values
                )
            else:
                params['yearly_seasonality'] = values[0] if isinstance(values, list) else values
        
        # weekly_seasonality (categórico/boolean)
        if 'weekly_seasonality' in param_grid:
            values = param_grid['weekly_seasonality']
            if isinstance(values, list) and len(values) > 1:
                params['weekly_seasonality'] = trial.suggest_categorical(
                    'weekly_seasonality',
                    values
                )
            else:
                params['weekly_seasonality'] = values[0] if isinstance(values, list) else values
        
        # daily_seasonality (categórico/boolean)
        if 'daily_seasonality' in param_grid:
            values = param_grid['daily_seasonality']
            if isinstance(values, list) and len(values) > 1:
                params['daily_seasonality'] = trial.suggest_categorical(
                    'daily_seasonality',
                    values
                )
            else:
                params['daily_seasonality'] = values[0] if isinstance(values, list) else values
        
        # interval_width (float 0-1)
        if 'interval_width' in param_grid:
            values = param_grid['interval_width']
            if isinstance(values, list) and len(values) > 1:
                params['interval_width'] = trial.suggest_float(
                    'interval_width',
                    min(values),
                    max(values)
                )
            else:
                params['interval_width'] = values[0] if isinstance(values, list) else values
        
        # changepoint_range (0-1, típicamente 0.8-0.95)
        if 'changepoint_range' in param_grid:
            values = param_grid['changepoint_range']
            if len(values) > 1:
                params['changepoint_range'] = trial.suggest_float(
                    'changepoint_range',
                    min(values),
                    max(values)
                )
            else:
                params['changepoint_range'] = values[0]
        
        # n_changepoints (entero)
        if 'n_changepoints' in param_grid:
            values = param_grid['n_changepoints']
            if len(values) > 1:
                params['n_changepoints'] = trial.suggest_int(
                    'n_changepoints',
                    int(min(values)),
                    int(max(values))
                )
            else:
                params['n_changepoints'] = int(values[0])
        
        # Otros parámetros del param_grid
        for key, values in param_grid.items():
            if key not in params and isinstance(values, list) and len(values) > 1:
                # Intentar inferir el tipo
                if all(isinstance(v, (int, float)) for v in values):
                    # Numérico - distinguir entre int y float
                    if all(isinstance(v, int) for v in values):
                        params[key] = trial.suggest_int(key, min(values), max(values))
                    else:
                        params[key] = trial.suggest_float(key, min(values), max(values))
                else:
                    # Categórico
                    params[key] = trial.suggest_categorical(key, values)
            elif key not in params:
                params[key] = values[0] if isinstance(values, list) else values
        
        # Evaluar parámetros
        normalizer_type = params.get('normalizer_type', 'none')
        score = self.evaluate_params(self.data, params, normalizer_type=normalizer_type)  # type: ignore
        
        # Optuna puede podar trials poco prometedores
        # El pruning se activa automáticamente si usamos report
        trial.report(score, step=0)
        
        # Si el trial fue podado, lanzar excepción
        if trial.should_prune():
            raise optuna.TrialPruned()
        
        return score
    
    def plot_optimization_history(self, save_path: Optional[str] = None) -> None:
        """
        Visualiza el historial de optimización de Optuna.
        Crea visualizaciones personalizadas con matplotlib.
        
        Args:
            save_path: Ruta donde guardar la imagen (opcional)
        """
        if self.study is None:
            logger.warning("No hay estudio de Optuna para visualizar")
            return
        
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Extraer datos de los trials
            trials_df = self.study.trials_dataframe()
            completed_trials = trials_df[trials_df['state'] == 'COMPLETE']
            
            if completed_trials.empty:
                logger.warning("No hay trials completados para visualizar")
                return
            
            # Crear figura con múltiples subplots
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Resultados de Optimización con Optuna', fontsize=16, fontweight='bold')
            
            # 1. Historial de optimización (Score vs Trial number)
            ax1 = axes[0, 0]
            ax1.plot(completed_trials['number'], completed_trials['value'], 'o-', alpha=0.6, label='Trial score')
            ax1.plot(completed_trials['number'], completed_trials['value'].cummin(), 'r--', linewidth=2, label='Best score')
            ax1.set_xlabel('Trial Number')
            ax1.set_ylabel(f'{self.config.metric.upper()} Score')
            ax1.set_title('Optimization History')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Distribución de scores
            ax2 = axes[0, 1]
            sns.histplot(data=completed_trials, x='value', bins=30, kde=True, ax=ax2, color='skyblue')
            ax2.axvline(self.study.best_value, color='r', linestyle='--', 
                       label=f'Best: {self.study.best_value:.4f}')
            ax2.set_xlabel(f'{self.config.metric.upper()} Score')
            ax2.set_title('Score Distribution')
            ax2.legend()
            
            # 3. Importancia de parámetros (usando análisis simple)
            ax3 = axes[1, 0]
            try:
                # Calcular correlación simple entre parámetros y score
                param_cols = [col for col in completed_trials.columns if col.startswith('params_')]
                if param_cols:
                    correlations = {}
                    for col in param_cols:
                        param_name = col.replace('params_', '')
                        # Manejo de valores categóricos y numéricos
                        if completed_trials[col].dtype == 'object':
                            # Para categóricos, comparar scores medios
                            means = completed_trials.groupby(col)['value'].mean()
                            correlations[param_name] = means.max() - means.min()
                        else:
                            # Para numéricos, usar correlación
                            corr = abs(completed_trials[col].corr(completed_trials['value']))
                            correlations[param_name] = corr if not np.isnan(corr) else 0
                    
                    # Ordenar y graficar
                    sorted_params = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
                    params_names = [p[0] for p in sorted_params]
                    params_values = [p[1] for p in sorted_params]
                    
                    ax3.barh(params_names, params_values, color='steelblue')
                    ax3.set_xlabel('Importance Score')
                    ax3.set_title('Parameter Importance')
                    ax3.grid(True, alpha=0.3, axis='x')
                else:
                    ax3.text(0.5, 0.5, 'No hay parámetros\npara analizar',
                            ha='center', va='center', transform=ax3.transAxes)
            except Exception as e:
                logger.debug(f"No se pudo calcular importancia de parámetros: {e}")
                ax3.text(0.5, 0.5, 'Importancia de parámetros\nno disponible',
                        ha='center', va='center', transform=ax3.transAxes)
            
            # 4. Top 10 mejores trials
            ax4 = axes[1, 1]
            top_10 = completed_trials.nsmallest(10, 'value')
            colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.7, len(top_10)))
            ax4.barh(range(len(top_10)), top_10['value'].values, color=colors)
            ax4.set_yticks(range(len(top_10)))
            ax4.set_yticklabels([f"Trial {n}" for n in top_10['number'].values])
            ax4.set_xlabel(f'{self.config.metric.upper()} Score')
            ax4.set_title('Top 10 Best Trials')
            ax4.invert_yaxis()
            ax4.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"📊 Visualización de Optuna guardada en: {save_path}")
            else:
                plt.show()
            
            plt.close()
            
            # Mostrar resumen en consola
            logger.info(f"\n{'='*60}")
            logger.info(f"📊 RESUMEN DE OPTIMIZACIÓN OPTUNA")
            logger.info(f"{'='*60}")
            logger.info(f"Total de trials: {len(self.study.trials)}")
            logger.info(f"Trials completados: {len(completed_trials)}")
            logger.info(f"Mejor trial: #{self.study.best_trial.number}")
            logger.info(f"Mejor score: {self.study.best_value:.4f}")
            logger.info(f"{'='*60}\n")
            
        except ImportError as e:
            logger.warning(f"matplotlib/seaborn no disponibles para visualización: {e}")
        except Exception as e:
            logger.error(f"Error generando visualizaciones: {e}", exc_info=True)
