AGE_ORDER = ["20-25", "25-30", "30-35", "35-40", "55-60", "60-65", "65-70", "70-75", "75-80"]
DATA_DIR = "src/data"
ORIGINAL_CSV_PATH = f"{DATA_DIR}/participants.csv"
CLEAN_CSV_PATH = f"{DATA_DIR}/clean_data.csv"
FINAL_CSV_PATH = f"{DATA_DIR}/final_data.csv"
CAPPED_CSV_PATH = f"{DATA_DIR}/capped_data.csv"

AGE_CAP_MAP = {"35-40": "30-35", "55-60": "60-65", "75-80": "70-75"}
YOUNG_AGE_BINS = AGE_ORDER[:3] 
ELDERLY_AGE_BINS = AGE_ORDER[4:8]