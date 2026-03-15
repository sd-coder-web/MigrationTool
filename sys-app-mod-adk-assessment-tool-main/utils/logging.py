import logging
import os
from datetime import datetime, timezone


def setup_logger() -> logging.Logger:
    logger = logging.getLogger('adk-assessment')
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        fmt = logging.Formatter('[%(asctime)s] %(levelname)s %(message)s')
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        
        # File handler with timestamp
        logs_dir = os.path.join(os.getcwd(), 'logs')
        os.makedirs(logs_dir, exist_ok=True)
        
        now = datetime.now(timezone.utc)
        log_filename = now.strftime('adk_assessment_%Y%m%d_%H%M%S.log')
        log_path = os.path.join(logs_dir, log_filename)
        
        fh = logging.FileHandler(log_path)
        fh.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', 
                                      datefmt='%Y-%m-%d %H:%M:%S')
        fh.setFormatter(file_fmt)
        logger.addHandler(fh)
        
        log_with_timestamp("INFO", f"Logging initialized. File logs: {log_path}")
    
    return logger


def log_with_timestamp(level: str, message: str) -> None:
    """Log a message with ISO 8601 timestamp to both console and file.
    
    Args:
        level: Log level as string ('INFO', 'ERROR', 'WARNING', 'DEBUG')
        message: Message to log
    """
    logger = logging.getLogger('adk-assessment')
    level_upper = level.upper()
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
    }
    log_level = level_map.get(level_upper, logging.INFO)
    
    # Use logger if it has handlers, otherwise print as fallback
    if logger.handlers:
        logger.log(log_level, message)
    else:
        now = datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
        print(f"[{now}] [{level}] {message}")


