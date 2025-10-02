import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", "./models"))
MODEL_NAME = os.getenv("MODEL_NAME", "baseline_wine_lr")


MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
