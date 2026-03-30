import os
import matplotlib.pyplot as plt
import mne
import numpy as np
from src.visuals.select_subjects import get_all_ids_by_group, eeg_paths
from src.visuals.eda import save

def plot_sensor_locations(raw: mne.io.Raw, group_label: str = ""):
    fig = raw.plot_sensors(show_names=True, show=False)
    title = f'EEG Sensor Locations ({raw.info["nchan"]} channels)'
    if group_label:
        title = f'[{group_label}] {title}'
    fig.suptitle(title, fontsize=13)
    label = f"_{group_label}" if group_label else ""
    save(fig, f"05_sensor_locations{label}.png")


def plot_time_series_eeg_data_for_a_channel(raw: mne.io.Raw, channel_index: int, group_label: str = ""):
    data, times = raw[channel_index, :]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(times, data[0] * 1e6)
    title = f'Time Series for Channel {raw.ch_names[channel_index]}'
    if group_label:
        title = f'[{group_label}] {title}'
    ax.set_title(title)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude (µV)')
    label = f"_{group_label}" if group_label else ""
    ch_name = raw.ch_names[channel_index]
    save(fig, f"06_time_series_{ch_name}{label}.png")


def get_band_power(raw: mne.io.Raw, fmin: float, fmax: float) -> np.ndarray:
    psd = raw.compute_psd(method="welch", fmin=1, fmax=40)
    power, _ = psd.get_data(fmin=fmin, fmax=fmax, return_freqs=True)
    return 10 * np.log10(power.mean(axis=1))


def plot_topomap_single_subject(raw_ec: mne.io.Raw, raw_eo: mne.io.Raw, pid: str):
    alpha_ec = get_band_power(raw_ec, fmin=8, fmax=12)
    alpha_eo = get_band_power(raw_eo, fmin=8, fmax=12)
    theta_ec = get_band_power(raw_ec, fmin=4, fmax=8)
    theta_eo = get_band_power(raw_eo, fmin=4, fmax=8)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    vmin_alpha = min(alpha_ec.min(), alpha_eo.min())
    vmax_alpha = max(alpha_ec.max(), alpha_eo.max())
    vmin_theta = min(theta_ec.min(), theta_eo.min())
    vmax_theta = max(theta_ec.max(), theta_eo.max())

    mne.viz.plot_topomap(theta_ec, raw_ec.info, axes=axes[0, 0], show=False, vlim=(vmin_theta, vmax_theta), cmap="Reds_r")
    axes[0, 0].set_title("Theta (4-8 Hz)\nEyes Closed")
    mne.viz.plot_topomap(theta_eo, raw_eo.info, axes=axes[0, 1], show=False, vlim=(vmin_theta, vmax_theta), cmap="Reds_r")
    axes[0, 1].set_title("Theta (4-8 Hz)\nEyes Open")
    mne.viz.plot_topomap(alpha_ec, raw_ec.info, axes=axes[1, 0], show=False, vlim=(vmin_alpha, vmax_alpha), cmap="Reds_r")
    axes[1, 0].set_title("Alpha (8-12 Hz)\nEyes Closed")
    mne.viz.plot_topomap(alpha_eo, raw_eo.info, axes=axes[1, 1], show=False, vlim=(vmin_alpha, vmax_alpha), cmap="Reds_r")
    axes[1, 1].set_title("Alpha (8-12 Hz)\nEyes Open")

    fig.suptitle(f"Theta & Alpha Band Power: EC vs EO — {pid}", fontsize=13)
    fig.tight_layout()
    save(fig, f"07_topomap_single_{pid}.png")

def compute_group_average_band_power(ids: list[str], fmin: float, fmax: float, condition: str, n_channels: int) -> tuple[np.ndarray, int]:
    powers = []
    annotation_count = 0
    for pid in ids:
        ec_path, eo_path = eeg_paths(pid)
        path = ec_path if condition == "EC" else eo_path
        if not os.path.exists(path):
            continue
        try:
            raw = mne.io.read_raw_eeglab(path, preload=True, verbose=False)
            if raw.info['nchan'] != n_channels:
                continue
            annotation_count += len(raw.annotations)
            powers.append(get_band_power(raw, fmin, fmax))
        except Exception:
            continue
    return np.mean(powers, axis=0), annotation_count


def plot_topomap_group_average(young_ids: list[str], elderly_ids: list[str], reference_raw: mne.io.Raw):
    bands = {"Theta": (4, 8), "Alpha": (8, 12)}
    conditions = ["EC", "EO"]
    group_labels = ["Young", "Elderly"]
    group_ids = [young_ids, elderly_ids]

    n_rows = len(bands)
    n_cols = len(conditions) * len(group_labels)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 10))

    for row, (band_name, (fmin, fmax)) in enumerate(bands.items()):
        all_powers = []
        powers_grid = {}
        for _, (glabel, gids) in enumerate(zip(group_labels, group_ids)):
            for _, cond in enumerate(conditions):
                power, n_annotations = compute_group_average_band_power(gids, fmin, fmax, cond, n_channels=reference_raw.info['nchan'])
                print(f"[{band_name}] {glabel} {cond}: {n_annotations} annotation(s)")
                powers_grid[(glabel, cond)] = power
                all_powers.append(power)

        vmin = min(p.min() for p in all_powers)
        vmax = max(p.max() for p in all_powers)

        col = 0
        for glabel in group_labels:
            for cond in conditions:
                mne.viz.plot_topomap(
                    powers_grid[(glabel, cond)],
                    reference_raw.info,
                    axes=axes[row, col],
                    show=False,
                    vlim=(vmin, vmax),
                    cmap="Reds_r"
                )
                axes[row, col].set_title(f"{glabel} — Eyes {'Closed' if cond == 'EC' else 'Open'}")
                col += 1

        axes[row, 0].set_ylabel(f"{band_name} ({fmin}-{fmax} Hz)", fontsize=11)

    fig.suptitle("Group Average Band Power: Young vs Elderly", fontsize=13)
    fig.tight_layout()
    save(fig, "08_topomap_group_average.png")

def get_eeg_data_info(raw: mne.io.Raw):
    print(raw.info)
    print(raw.times[[0, -1]])
    print(raw.info['sfreq'] * raw.times[-1])
    print(raw.annotations)


def run():
    fixed_pid = "sub-032301"
    ec_path, eo_path = eeg_paths(fixed_pid)
    raw_ec = mne.io.read_raw_eeglab(ec_path, preload=True)
    raw_eo = mne.io.read_raw_eeglab(eo_path, preload=True)
    print(f"\n=== Single subject ({fixed_pid}) ===")
    get_eeg_data_info(raw_ec)
    plot_sensor_locations(raw_ec)
    plot_time_series_eeg_data_for_a_channel(raw_ec, channel_index=0)
    plot_topomap_single_subject(raw_ec, raw_eo, pid=fixed_pid)

    young_ids, elderly_ids = get_all_ids_by_group()
    print(f"\nYoung subjects: {len(young_ids)}, Elderly subjects: {len(elderly_ids)}")
    plot_topomap_group_average(young_ids, elderly_ids, reference_raw=raw_ec)

if __name__ == "__main__": run()