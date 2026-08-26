import numpy as np

from src.features.dataset import build_dataset
from src.eeg import main as eeg_main 

def run() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    epochs_dict = eeg_main.run()
    return build_dataset(epochs_dict)

if __name__ == "__main__": run()