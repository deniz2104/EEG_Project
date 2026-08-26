import pandas as pd
import mne
import numpy as np

from src.demographics.constants import CAPPED_CSV_PATH
from src.features.psd import build_feature_matrix

def subject_average(feature_matrix: np.ndarray) -> np.ndarray:
    return feature_matrix.mean(axis=0)

def build_dataset(
    epochs_dict: dict[str, tuple[mne.Epochs, mne.Epochs]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    csv = pd.read_csv(CAPPED_CSV_PATH)

    X_EC_list: list[np.ndarray] = []
    X_EO_list: list[np.ndarray] = []
    y_list:    list[int]        = []

    for participant_id, (epochs_ec, epochs_eo) in epochs_dict.items():
        features_ec = build_feature_matrix(epochs_ec)
        features_eo = build_feature_matrix(epochs_eo)

        X_EC_list.append(subject_average(features_ec))
        X_EO_list.append(subject_average(features_eo))
        y_list.append(csv[csv['Participant_ID'] == participant_id]['Label'].iloc[0])

    X_EC = np.stack(X_EC_list, axis=0)               
    X_EO = np.stack(X_EO_list, axis=0)              
    y    = np.array(y_list, dtype=np.float32)        

    return X_EC, X_EO, y


def normalize(
    X_train: np.ndarray,
    *arrays: np.ndarray,
) -> tuple[np.ndarray, ...]:
    mean = X_train.mean(axis=0, keepdims=True)   
    std  = X_train.std(axis=0, keepdims=True)    

    def _apply(x: np.ndarray) -> np.ndarray:
        return (x - mean) / (std + 1e-8)

    return (_apply(X_train),) + tuple(_apply(a) for a in arrays)
