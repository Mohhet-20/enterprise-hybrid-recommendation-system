import logging
import os

from src.config import ROOT_DIR

RESULTS_DIR = os.path.join(ROOT_DIR, "results")
LOG_PATH = os.path.join(RESULTS_DIR, "enterprise_recommendation.log")

os.makedirs(RESULTS_DIR, exist_ok=True)

logger = logging.getLogger("enterprise_hybrid")
logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
file_handler.setFormatter(formatter)

stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(stream_handler)
