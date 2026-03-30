import os
import random
import pandas as pd
from src.visuals.constants import DATA_PATH, DATA_DIR, YOUNG_MAX_AGE, ELDERLY_MIN_AGE

def _age_lower(age_range: str) -> int:
    return int(age_range.split("-")[0])

def get_all_ids_by_group() -> tuple[list[str], list[str]]:
    df = pd.read_csv(DATA_PATH)
    df["age_lower"] = df["Age"].apply(_age_lower)
    young_ids = df[df["age_lower"] <= YOUNG_MAX_AGE]["Participant_ID"].tolist()
    elderly_ids = df[df["age_lower"] >= ELDERLY_MIN_AGE]["Participant_ID"].tolist()
    young_ids = [pid for pid in young_ids if os.path.exists(os.path.join(DATA_DIR, pid))]
    elderly_ids = [pid for pid in elderly_ids if os.path.exists(os.path.join(DATA_DIR, pid))]
    return young_ids, elderly_ids

def eeg_paths(participant_id: str) -> tuple[str, str]:
    base = os.path.join(DATA_DIR, participant_id, participant_id)
    return f"{base}_EC.set", f"{base}_EO.set"