from src.demographics.participants import list_all_eeg_participants

_participants = None

def get_participants() -> set[str]:
    global _participants
    if _participants is None:
        _participants = list_all_eeg_participants()
    return _participants