import mne
import numpy as np
from src.eeg.constants import EC_EVENT_IDS, EO_EVENT_IDS, EPOCH_DURATION, MIN_INTER_STIMULUS, MIN_VALID_MARKERS

def _drop_double_triggers(events: np.ndarray, sfreq: float) -> np.ndarray:
    if len(events) == 0:
        return events
    min_gap_samples = int(MIN_INTER_STIMULUS * sfreq)
    keep = [0]
    for i in range(1, len(events)):
        if events[i, 0] - events[keep[-1], 0] >= min_gap_samples:
            keep.append(i)
    return events[keep]

def _resolve_event_id(raw: mne.io.Raw, candidates: list[str]) -> str | None:
    descriptions = set(raw.annotations.description)
    for candidate in candidates:
        count = sum(1 for a in raw.annotations if a['description'] == candidate)
        if candidate in descriptions and count >= MIN_VALID_MARKERS:
            return candidate
    return None

def _epoch_single(raw: mne.io.Raw, event_description: str) -> mne.Epochs | None:
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    if event_description not in event_id:
        return None
    target_id = event_id[event_description]
    mask = events[:, 2] == target_id
    cleaned = _drop_double_triggers(events[mask], raw.info['sfreq'])
    events = np.concatenate([events[~mask], cleaned])
    events = events[events[:, 0].argsort()]
    epochs = mne.Epochs(
        raw, events,
        event_id={event_description: target_id},
        tmin=0.0, tmax=EPOCH_DURATION,
        baseline=None, preload=True, verbose=False
    )
    if len(epochs) < MIN_VALID_MARKERS:
        return None
    return epochs


def epoch_all_subjects(eeg_iter) -> dict[str, tuple[mne.Epochs, mne.Epochs]]:
    raw_epochs: dict[str, tuple[mne.Epochs, mne.Epochs]] = {}
    min_ec = float('inf')
    min_eo = float('inf')

    for participant_id, raw_ec, raw_eo in eeg_iter:
        ec_id = _resolve_event_id(raw_ec, EC_EVENT_IDS)
        eo_id = _resolve_event_id(raw_eo, EO_EVENT_IDS)
        if ec_id is None or eo_id is None:
            print(f"Skipping {participant_id}: no valid markers found")
            continue
        epochs_ec = _epoch_single(raw_ec, ec_id)
        epochs_eo = _epoch_single(raw_eo, eo_id)
        del raw_ec, raw_eo
        if epochs_ec is None or epochs_eo is None:
            print(f"Skipping {participant_id}: insufficient epochs")
            continue
        raw_epochs[participant_id] = (epochs_ec, epochs_eo)
        if len(epochs_ec) < min_ec:
            min_ec = len(epochs_ec)
        if len(epochs_eo) < min_eo:
            min_eo = len(epochs_eo)

    return {
        participant_id: (ep_ec[:min_ec], ep_eo[:min_eo])
        for participant_id, (ep_ec, ep_eo) in raw_epochs.items()
    }

def run(
    eeg_iter,
) -> dict[str, tuple[mne.Epochs, mne.Epochs]]:
    return epoch_all_subjects(eeg_iter)
