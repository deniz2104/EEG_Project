import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mne
import numpy as np

from src.eda.constants import (
    PALETTE, SNS_STYLE, BANDS,
    INITIAL_OUT_DIR, GENERAL_OUT_DIR, FINAL_OUT_DIR,
    EXAMPLE_ELDERLY_PID, EXAMPLE_YOUNG_PID
)
from src.eeg.constants import CONDITIONS
from src.demographics.constants import AGE_ORDER, FINAL_CSV_PATH, CAPPED_CSV_PATH, YOUNG_AGE_BINS
from src.eeg.io import load_raw

class EDAOrchestrator:
    def __init__(self):
        self.df = pd.read_csv(FINAL_CSV_PATH)
        self.capped_df = pd.read_csv(CAPPED_CSV_PATH)
        self.elderly_participant_id = EXAMPLE_ELDERLY_PID
        self.young_participant_id = EXAMPLE_YOUNG_PID
        self.condition_labels = {"EC": "Eyes Closed", "EO": "Eyes Open"}
        self._directory_setup({INITIAL_OUT_DIR, GENERAL_OUT_DIR, FINAL_OUT_DIR})
        sns.set_style(SNS_STYLE)

    def _directory_setup(self, directories: set[str]) -> None:
        for d in directories:
            os.makedirs(d, exist_ok=True)

    def _save(self, fig, name: str, out_dir: str) -> None:
        fig.savefig(os.path.join(out_dir, name), dpi=150, bbox_inches="tight")
        plt.close(fig)
    
    def _plot_prerequisites(self, ax, title: str = None, xlabel: str = None, ylabel: str = None, legend: str = None) -> None:
        ax.set_title(title) if title else None
        ax.set_xlabel(xlabel) if xlabel else None
        ax.set_ylabel(ylabel) if ylabel else None
        ax.legend(title=legend) if legend else None

    @staticmethod
    def _age_order_for_plots(df: pd.DataFrame) -> list[str]:
        return [a for a in AGE_ORDER if a in df["Age"].values]

    def plot_gender_distribution(self, df: pd.DataFrame, out_dir: str) -> None:
        counts = df["Gender"].value_counts().reindex(["Female", "Male"])

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.bar(counts.index, counts.values, color=[PALETTE[g] for g in counts.index], label=counts.index)
        self._plot_prerequisites(ax, title="Gender Distribution", ylabel="Count")
        ax.legend()
        fig.tight_layout()
        self._save(fig, "01_gender_distribution.png", out_dir)

    def plot_age_distribution(self, df: pd.DataFrame, out_dir: str, age_order: list[str]) -> None:
        counts = df["Age"].value_counts().reindex(age_order).fillna(0).astype(int)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(counts.index, counts.values, color="#6BAED6")
        self._plot_prerequisites(ax, title="Age Distribution", xlabel="Age Bin", ylabel="Count")
        fig.tight_layout()
        self._save(fig, "02_age_distribution.png", out_dir)

    def plot_age_by_gender_grouped(self, df: pd.DataFrame, out_dir: str, age_order: list[str]) -> None:
        cross = pd.crosstab(df["Age"], df["Gender"]).reindex(age_order).fillna(0).astype(int)

        x = list(range(len(age_order)))
        width = 0.38

        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar([i - width / 2 for i in x], cross["Female"], width, label="Female", color=PALETTE["Female"])
        ax.bar([i + width / 2 for i in x], cross["Male"], width, label="Male", color=PALETTE["Male"])
        ax.set_xticks(x)
        ax.set_xticklabels(age_order)
        self._plot_prerequisites(ax, title="Age Distribution by Gender", xlabel="Age Bin", ylabel="Count")
        ax.legend()
        fig.tight_layout()
        self._save(fig, "03_age_by_gender_grouped.png", out_dir)

    def plot_age_group_summary(self, df: pd.DataFrame, out_dir: str, age_order: list[str]) -> None:
        df2 = df.copy()
        df2["Age Group"] = df2["Age"].apply(
            lambda a: "Young adults" if str(a) in YOUNG_AGE_BINS else "Older adults"
        )
        group_gender = df2.groupby(["Age Group", "Gender"]).size().reset_index(name="Count")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=group_gender, x="Age Group", y="Count", hue="Gender", palette=PALETTE, ax=ax)
        self._plot_prerequisites(ax, title="Young vs Older Adults by Gender", ylabel="Count", legend="Gender")
        fig.tight_layout()
        self._save(fig, "04_age_group_by_gender.png", out_dir)

    def plot_sensor_locations(self, raw: mne.io.Raw) -> None:
        fig = raw.plot_sensors(show_names=True, show=False)
        fig.suptitle("EEG Sensor Locations")
        self._save(fig, "05_sensor_locations.png", GENERAL_OUT_DIR)

    def plot_time_series(self, raw: mne.io.Raw, condition: str, channel_index: int = 0) -> None:
        data, times = raw[channel_index, :]
        ch_name = raw.ch_names[channel_index]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(times, data[0] * 1e6)
        self._plot_prerequisites(ax, title=f"Time Series — {ch_name}", xlabel="Time (s)", ylabel="Amplitude (µV)")
        fig.tight_layout()
        self._save(fig, f"06_time_series_{condition}_{ch_name}.png", GENERAL_OUT_DIR)

    @staticmethod
    def _get_band_power(raw: mne.io.Raw, fmin: float, fmax: float) -> np.ndarray:
        psd = raw.compute_psd(method="welch", fmin=1, fmax=40)
        power, _ = psd.get_data(fmin=fmin, fmax=fmax, return_freqs=True)
        return 10 * np.log10(power.mean(axis=1))

    def plot_topomap_single_subject(self, participant_id, raw_ec: mne.io.Raw, raw_eo: mne.io.Raw) -> None:
        raws = {"EC": raw_ec, "EO": raw_eo}
        powers = {
            band: {cond: self._get_band_power(raws[cond], *freq_range) for cond in CONDITIONS}
            for band, freq_range in BANDS.items()
        }

        fig, axes = plt.subplots(len(BANDS), len(CONDITIONS), figsize=(12, 10))
        for row, (band, _) in enumerate(BANDS.items()):
            band_powers = list(powers[band].values())
            vmin = min(p.min() for p in band_powers)
            vmax = max(p.max() for p in band_powers)
            for col, cond in enumerate(CONDITIONS):
                mne.viz.plot_topomap(powers[band][cond], raw_ec.info,
                                     axes=axes[row, col], show=False, vlim=(vmin, vmax), cmap="Reds")
                self._plot_prerequisites(axes[row, col], title=f"{band} — {self.condition_labels[cond]}")

        fig.suptitle(f"Band Power: EC vs EO — {participant_id}")
        fig.tight_layout()
        self._save(fig, f"07_topomap_single_{participant_id}.png", GENERAL_OUT_DIR)

    def _run_demographic_plots(self, df: pd.DataFrame, out_dir: str) -> None:
        age_order = self._age_order_for_plots(df)
        self.plot_gender_distribution(df, out_dir)
        self.plot_age_distribution(df, out_dir, age_order)
        self.plot_age_by_gender_grouped(df, out_dir, age_order)
        self.plot_age_group_summary(df, out_dir, age_order)

    def run_initial_visuals(self) -> None:
        self._run_demographic_plots(self.df, INITIAL_OUT_DIR)

    def run_final_visuals(self) -> None:
        self._run_demographic_plots(self.capped_df, FINAL_OUT_DIR)

    def run_general_visuals(self) -> None:
        raw_ec_elderly, raw_eo_elderly = load_raw(self.elderly_participant_id)
        raw_ec_young, raw_eo_young = load_raw(self.young_participant_id)
        self.plot_sensor_locations(raw_ec_elderly)
        for cond, raw in zip(CONDITIONS, [raw_ec_elderly, raw_eo_elderly]):
            self.plot_time_series(raw, cond)
        self.plot_topomap_single_subject(self.elderly_participant_id, raw_ec_elderly, raw_eo_elderly)
        self.plot_topomap_single_subject(self.young_participant_id, raw_ec_young, raw_eo_young)