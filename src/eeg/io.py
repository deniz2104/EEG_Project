import mne
import os
from src.demographics.constants import DATA_DIR

def eeg_paths(participant_id: str) -> tuple[str, str]:
    base = os.path.join(DATA_DIR, participant_id, participant_id)
    return f"{base}_EC.set", f"{base}_EO.set"

def load_raw(participant_id: str) -> tuple[mne.io.Raw, mne.io.Raw]:
    ec_path, eo_path = eeg_paths(participant_id)
    return (
        mne.io.read_raw_eeglab(ec_path, preload=False, verbose="ERROR"),
        mne.io.read_raw_eeglab(eo_path, preload=False, verbose="ERROR"),
    )