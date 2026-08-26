import mne
from src.eeg.constants import MONTAGE

def set_montage(raw_ec: mne.io.Raw, raw_eo: mne.io.Raw) -> None:
    montage = mne.channels.make_standard_montage(MONTAGE)
    raw_ec.set_montage(montage,match_case = False, on_missing='ignore',verbose = False)
    raw_eo.set_montage(montage,match_case = False, on_missing='ignore',verbose = False)

def set_reference(raw_ec: mne.io.Raw, raw_eo: mne.io.Raw) -> None:
    raw_ec.set_eeg_reference('average', projection=False, verbose=False)
    raw_eo.set_eeg_reference('average', projection=False, verbose=False)