from src.eeg import channels, epochs

def run():
    eeg_data = channels.run()
    return epochs.run(eeg_data)

if __name__ == "__main__": run()