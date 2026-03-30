import pandas as pd
import os

def list_all_eeg_folders(eeg_data_path="src/data"):
    return [f.path.split("/")[-1] for f in os.scandir(eeg_data_path) if f.is_dir()]

def associate_participants_with_eeg_data(participants_path="src/data/clean_data.csv", final_file_path="src/data/final_data.csv"):
    participants_df = pd.read_csv(participants_path)
    participants = participants_df["Participant_ID"].tolist()
    eeg_folders = list_all_eeg_folders()
    available_participants = set(participants).intersection(set(eeg_folders))
    final_df = participants_df[participants_df["Participant_ID"].isin(available_participants)]
    final_df.to_csv(final_file_path, index=False)

def run():
    associate_participants_with_eeg_data()