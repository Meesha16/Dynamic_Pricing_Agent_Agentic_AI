from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parents[2]

# Data
RAW_DATA = ROOT_DIR / "data" / "raw" / "retail_price.csv"
PROCESSED_DATA = ROOT_DIR / "data" / "processed" / "processed_retail.csv"
FEATURED_DATA = ROOT_DIR / "data" / "featured" / "featured_retail.csv"
MODEL_DATA = ROOT_DIR / "data" / "model_data" / "model_data_retail.csv"

# Outputs
EDA_OUTPUT = ROOT_DIR / "outputs" / "eda"
MODEL_OUTPUT = ROOT_DIR / "outputs" / "models"
RANDOM_FOREST_MODEL = MODEL_OUTPUT / "random_forest.pkl"
XGBOOST_MODEL = MODEL_OUTPUT / "xgboost.pkl"

# Logs
LOG_DIR = ROOT_DIR / "logs"

#models
MODEL_DIR = ROOT_DIR / "models"
BEST_MODEL = MODEL_DIR / "best_model.pkl"