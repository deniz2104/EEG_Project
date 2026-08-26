import pandas as pd
import os

from src.demographics.constants import FINAL_CSV_PATH, CLEAN_CSV_PATH, AGE_CAP_MAP, CAPPED_CSV_PATH, YOUNG_AGE_BINS

def list_all_eeg_participants(eeg_data_path="src/data") -> set[str]:
    return {f.path.split("/")[-1] for f in os.scandir(eeg_data_path) if f.is_dir()}

def associate_participants_with_eeg_data(participants_path=CLEAN_CSV_PATH, final_file_path=FINAL_CSV_PATH):
    participants_df = pd.read_csv(participants_path)
    participants: set[str] = set(participants_df["Participant_ID"])

    all_eeg_participants = list_all_eeg_participants()
    available_participants = participants.intersection(all_eeg_participants)
    final_df = participants_df[participants_df["Participant_ID"].isin(available_participants)]
    final_df.to_csv(final_file_path, index=False)

def cap_age_bins(final_file_path=FINAL_CSV_PATH, capped_file_path=CAPPED_CSV_PATH):
    df = pd.read_csv(final_file_path)
    df["Age"] = df["Age"].replace(AGE_CAP_MAP)
    df["Label"] = df["Age"].apply(lambda x: 0 if x in YOUNG_AGE_BINS else 1)
    df.to_csv(capped_file_path, index=False)

def run():
    associate_participants_with_eeg_data()
    cap_age_bins()