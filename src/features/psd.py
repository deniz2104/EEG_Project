import mne
import numpy as np

from src.features.constants import (
    FMIN, FMAX, N_FFT, N_OVERLAP,
    BANDS, ALPHA_FMIN, ALPHA_FMAX,
)

def compute_psd(epochs: mne.Epochs) -> tuple[np.ndarray, np.ndarray]:
    n_times  = epochs.get_data().shape[-1]
    n_fft    = min(N_FFT, n_times)
    n_overlap = min(N_OVERLAP, n_fft // 2)

    spectrum = epochs.compute_psd(
        method='welch',
        fmin=FMIN,
        fmax=FMAX,
        n_fft=n_fft,
        n_overlap=n_overlap,
        verbose=False,
    )
    return spectrum.get_data(), spectrum.freqs

def extract_band_powers(psd_data: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    band_powers = []
    for fmin_b, fmax_b in BANDS.values():
        mask = (freqs >= fmin_b) & (freqs <= fmax_b)
        power = psd_data[:, :, mask].mean(axis=-1)   
        band_powers.append(power)
    return np.stack(band_powers, axis=-1)             

def compute_relative_powers(absolute: np.ndarray) -> np.ndarray:
    total = absolute.sum(axis=-1, keepdims=True)      
    return absolute / (total + 1e-8)

def compute_paf(psd_data: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    alpha_mask = (freqs >= ALPHA_FMIN) & (freqs <= ALPHA_FMAX)
    alpha_psd  = psd_data[:, :, alpha_mask]
    alpha_freqs = freqs[alpha_mask]
    return alpha_freqs[alpha_psd.argmax(axis=-1)]     

def compute_theta_alpha_ratio(absolute: np.ndarray) -> np.ndarray:
    band_names = list(BANDS.keys())
    theta_idx  = band_names.index('theta')
    alpha_idx  = band_names.index('alpha')
    theta = absolute[:, :, theta_idx]
    alpha = absolute[:, :, alpha_idx]
    return theta / (alpha + 1e-8)                    

def build_feature_matrix(epochs: mne.Epochs) -> np.ndarray:
    psd_data, freqs = compute_psd(epochs)

    absolute = extract_band_powers(psd_data, freqs)            
    relative = compute_relative_powers(absolute)               
    paf      = compute_paf(psd_data, freqs)[..., np.newaxis]   
    ta_ratio = compute_theta_alpha_ratio(absolute)[..., np.newaxis]  

    return np.concatenate([relative, paf, ta_ratio], axis=-1)  
