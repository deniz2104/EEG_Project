import mne
import numpy as np

from collections import defaultdict
from src.eeg.io import load_raw
from src.eeg.participants import get_participants
from src.eeg.montage import set_montage, set_reference
from src.eeg.constants import MONTAGE


def get_max_channel_count() -> tuple[int, str]:
    channels: dict[int, set[str]] = defaultdict(set)
    for participant_id in get_participants():
        raw_ec, raw_eo = load_raw(participant_id)
        maximum_number_of_channels = max(raw_ec.info['nchan'], raw_eo.info['nchan'])
        channels[maximum_number_of_channels].add(participant_id)

    max_count = max(channels.keys())
    return max_count, next(iter(channels[max_count]))


def get_full_channel_names() -> set[str]:
    maximum, participant_id = get_max_channel_count()
    raw_ec, raw_eo = load_raw(participant_id)
    return set(raw_ec.info['ch_names']) if raw_ec.info['nchan'] == maximum else set(raw_eo.info['ch_names'])


def _fix_channels(raw: mne.io.Raw, all_channels: set[str]) -> None:
    missing_channels = all_channels - set(raw.info['ch_names'])
    if not missing_channels:
        return
    
    zero_data = np.zeros((len(missing_channels), raw.n_times))
    missing_raw = mne.io.RawArray(
        zero_data,
        mne.create_info(
            ch_names=list(missing_channels),
            sfreq=raw.info['sfreq'],
            ch_types='eeg'
        )
    )
    raw.add_channels([missing_raw], force_update_info=True)
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE), on_missing='ignore')
    raw.info['bads'] += list(missing_channels)
    raw.interpolate_bads(reset_bads=True)


def iter_processed_raws():
    all_channels = get_full_channel_names()
    for participant_id in get_participants():
        raw_ec, raw_eo = load_raw(participant_id)
        raw_ec.load_data()
        raw_eo.load_data()
        set_montage(raw_ec, raw_eo)
        set_reference(raw_ec, raw_eo)

        _fix_channels(raw_ec, all_channels)
        _fix_channels(raw_eo, all_channels)
        yield participant_id, raw_ec, raw_eo


def run():
    return iter_processed_raws()
