import os
from typing import Any, Dict

import yaml

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_PATH = os.path.join(ROOT_DIR, "config.yaml")


def load_config() -> Dict[str, Any]:
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"Missing config file: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("Invalid configuration format.")
    return config


CONFIG = load_config()


def get_data_path(name: str) -> str:
    data_config = CONFIG.get("data", {})
    if name not in data_config:
        raise KeyError(f"Data path '{name}' is not defined in config.yaml")
    return os.path.abspath(os.path.join(ROOT_DIR, data_config[name]))


def get_weight(name: str) -> float:
    weight_config = CONFIG.get("weights", {})
    if name not in weight_config:
        raise KeyError(f"Weight '{name}' is not defined in config.yaml")
    return float(weight_config[name])
