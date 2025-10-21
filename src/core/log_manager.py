"""Central logging utility for the project.

Provides a LogManager to configure handlers (console + rotating file)
and a convenience function `get_logger(name)` to obtain configured loggers.
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Optional
import sys
from colorama import init as _colorama_init
import contextlib
import io


# Simple ANSI color map for console output (keeps file logs plain)
_LEVEL_TO_COLOR = {
    'DEBUG': '\u001b[35m',   # magenta
    'INFO': '',              # no color for info
    'WARNING': '\u001b[33m', # yellow
    'ERROR': '\u001b[31m',   # red
    'CRITICAL': '\u001b[41m' # red background
}
_RESET = '\u001b[0m'


class LogManager:
    """Configura logging para la aplicación.

    - Consola (StreamHandler)
    - RotatingFileHandler en `logs/app.log`

    El nivel por defecto puede ajustarse mediante la variable de entorno
    `SAP_PREDICTOR_LOG_LEVEL` (DEBUG/INFO/WARNING/ERROR).
    """

    DEFAULT_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'logs')
    DEFAULT_LOG_FILE = os.path.join(DEFAULT_LOG_DIR, 'app.log')

    def __init__(self, level: Optional[str] = None, log_file: Optional[str] = None) -> None:
        level = level or os.getenv('SAP_PREDICTOR_LOG_LEVEL', 'INFO')
        self.level = getattr(logging, level.upper(), logging.INFO)
        # Resolve paths
        self.log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'logs'))
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = log_file or os.path.join(self.log_dir, 'app.log')

        # Root configuration guard
        self._configured = False

    def configure_root(self) -> None:
        if self._configured:
            return

        # Configure root logger directly (avoid logging.basicConfig which may
        # add a StreamHandler with the default formatter and interfere with
        # our MessageOnlyColorFormatter).
        root = logging.getLogger()
        root.setLevel(self.level)

        # Remove any existing StreamHandler(s) so we can attach our colored
        # console handler with a MessageOnlyColorFormatter. Keep file handlers.
        for h in list(root.handlers):
            if isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler):
                root.removeHandler(h)

        # Console handler (stream) - show only message and color by level
        console_handler = logging.StreamHandler()
        console_handler.setLevel(self.level)

        class MessageOnlyColorFormatter(logging.Formatter):
            """Formatter that outputs only the message text.

            Warnings -> yellow, Errors -> red, Debug -> cyan (chosen).
            Info -> no color.
            """

            def format(self, record: logging.LogRecord) -> str:
                msg = record.getMessage()
                color = _LEVEL_TO_COLOR.get(record.levelname, '')
                # Only color when stdout/stderr is a TTY to avoid polluting
                # non-interactive captures (e.g. CI or pytest). This is a
                # conservative check but works for interactive runs.
                use_color = False
                try:
                    use_color = (hasattr(sys.stderr, 'isatty') and sys.stderr.isatty()) or (hasattr(sys.stdout, 'isatty') and sys.stdout.isatty())
                except Exception:
                    use_color = False

                if color and use_color:
                    return f"{color}{msg}{_RESET}"
                return msg

        # initialize colorama on Windows to ensure ANSI codes work
        try:
            _colorama_init()
        except Exception:
            pass

        console_handler.setFormatter(MessageOnlyColorFormatter())

        # Rotating file handler
        file_handler = RotatingFileHandler(self.log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8')
        file_handler.setLevel(self.level)
        file_fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s')
        file_handler.setFormatter(file_fmt)

        root = logging.getLogger()
        # Avoid duplicate handlers if configure_root called multiple times
        if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
            root.addHandler(console_handler)
        if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
            root.addHandler(file_handler)

        root.setLevel(self.level)

        # Silence noisy third-party loggers
        logging.getLogger('cmdstanpy').setLevel(logging.CRITICAL)  # Suppress ALL cmdstanpy logs
        logging.getLogger('prophet').setLevel(logging.WARNING)
        logging.getLogger('matplotlib').setLevel(logging.WARNING)
        logging.getLogger('urllib3').setLevel(logging.WARNING)
        
        # Additional silencing for cmdstanpy sub-loggers
        logging.getLogger('cmdstanpy.model').setLevel(logging.CRITICAL)
        logging.getLogger('cmdstanpy.stan').setLevel(logging.CRITICAL)
        
        # Replace cmdstanpy handlers with null handler to completely silence it
        cmdstanpy_logger = logging.getLogger('cmdstanpy')
        cmdstanpy_logger.handlers.clear()
        cmdstanpy_logger.addHandler(logging.NullHandler())
        cmdstanpy_logger.propagate = False

        self._configured = True

    def get_logger(self, name: str) -> logging.Logger:
        # Ensure root configured
        if not self._configured:
            self.configure_root()
        return logging.getLogger(name)


# Single shared manager instance
_manager: Optional[LogManager] = None


def get_logger(name: str) -> logging.Logger:
    global _manager
    if _manager is None:
        _manager = LogManager()
    return _manager.get_logger(name)


def set_logger_level(name: str, level: Optional[str] = None) -> None:
    """Set the level for a named logger using the LogManager singleton.

    level may be a string (e.g. 'ERROR') or an int (logging.ERROR).
    """
    global _manager
    if _manager is None:
        _manager = LogManager()
    lvl = None
    if level is None:
        lvl = _manager.level
    elif isinstance(level, int):
        lvl = level
    else:
        lvl = getattr(logging, str(level).upper(), _manager.level)

    logging.getLogger(name).setLevel(lvl)


def set_logger_propagate(name: str, propagate: bool) -> None:
    """Set the propagate flag for a named logger."""
    logging.getLogger(name).propagate = propagate


def silence_loggers(names: list[str], level: Optional[str] = 'ERROR', propagate: Optional[bool] = None) -> None:
    """Convenience to silence a list of loggers to a given level.

    If propagate is not None, also sets the propagate flag for each logger.
    """
    for n in names:
        set_logger_level(n, level)
        if propagate is not None:
            set_logger_propagate(n, propagate)


@contextlib.contextmanager
def suppress_stdout_stderr():
    """Context manager to suppress stdout and stderr temporarily.
    
    Useful for silencing libraries that don't respect logging configuration.
    """
    import warnings
    
    # Save the current stdout and stderr
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    
    # Save warnings settings
    old_showwarning = warnings.showwarning
    
    # Redirect to null
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    
    # Suppress warnings
    def null_warning(*args, **kwargs):
        pass
    warnings.showwarning = null_warning
    
    try:
        yield
    finally:
        # Restore stdout and stderr
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        # Restore warnings
        warnings.showwarning = old_showwarning


# Export common level constants for tests and callers
DEBUG = logging.DEBUG
INFO = logging.INFO
WARNING = logging.WARNING
ERROR = logging.ERROR
CRITICAL = logging.CRITICAL
