import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

from src.visuals.constants import PALETTE, SNS_STYLE, DATA_PATH, OUT_DIR
from src.preprocessing.constants import AGE_ORDER

def save(fig: plt.Figure, name: str, path: str = OUT_DIR) -> None:
    full_path = os.path.join(path, name)
    fig.savefig(full_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_gender_distribution(df: pd.DataFrame) -> None:
    counts = df["Gender"].value_counts().reindex(["Female", "Male"])
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.suptitle("Gender Distribution  (N = 198)", fontsize=14, fontweight="bold", y=1.01)

    bars = ax.bar(counts.index, counts.values, color=[PALETTE[g] for g in counts.index],
                  edgecolor="white", linewidth=1.2, width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val}\n({val/total:.1%})", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Counts", fontsize=12)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    sns.despine(ax=ax)

    fig.tight_layout()
    save(fig, "01_gender_distribution.png")


def plot_age_distribution(df: pd.DataFrame) -> None:
    counts = df["Age"].value_counts().reindex(AGE_ORDER).fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(counts.index, counts.values, color="#6BAED6", edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, counts.values):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                    str(val), ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("Age Bin", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Age Distribution (all participants, N = 198)", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    ax.axvspan(-0.5, 3.5, alpha=0.06, color="steelblue", label="Young adults (20–40)")
    ax.axvspan(4.5, 8.5, alpha=0.06, color="darkorange", label="Older adults (55–80)")
    ax.axvline(x=3.75, color="grey", linestyle="--", linewidth=0.8)
    ax.legend(fontsize=9)

    sns.despine(ax=ax)
    fig.tight_layout()
    save(fig, "02_age_distribution.png")


def plot_age_by_gender_grouped(df: pd.DataFrame) -> None:
    cross = pd.crosstab(df["Age"], df["Gender"]).reindex(AGE_ORDER).fillna(0).astype(int)
    for g in ["Female", "Male"]:
        if g not in cross.columns:
            cross[g] = 0

    x = range(len(AGE_ORDER))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars_f = ax.bar([i - width / 2 for i in x], cross["Female"], width,
                    label="Female", color=PALETTE["Female"], edgecolor="white", linewidth=1.1)
    bars_m = ax.bar([i + width / 2 for i in x], cross["Male"], width,
                    label="Male", color=PALETTE["Male"], edgecolor="white", linewidth=1.1)

    for bar in list(bars_f) + list(bars_m):
        h = int(bar.get_height())
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                    str(h), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(AGE_ORDER)
    ax.set_xlabel("Age Bin", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Age Distribution by Gender (grouped)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    sns.despine(ax=ax)
    fig.tight_layout()
    save(fig, "03_age_by_gender_grouped.png")

def plot_age_group_summary(df: pd.DataFrame) -> None:
    young = ["20-25", "25-30", "30-35", "35-40"]

    df2 = df.copy()
    df2["Age Group"] = df2["Age"].apply(
        lambda a: "Young adults\n(20–40)" if str(a) in young else "Older adults\n(55–80)"
    )

    group_gender = (
        df2.groupby(["Age Group", "Gender"]).size().reset_index(name="Count")
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=group_gender, x="Age Group", y="Count", hue="Gender",
                palette=PALETTE, edgecolor="white", linewidth=1.2, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fontsize=11, padding=3)
    ax.set_title("Young vs Older Adults by Gender", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(title="Gender", fontsize=10, title_fontsize=10)
    sns.despine(ax=ax)
    fig.tight_layout()
    save(fig, "04_age_group_by_gender.png")

def run():
    sns.set_style(SNS_STYLE)
    df = pd.read_csv(DATA_PATH)

    plot_gender_distribution(df)
    plot_age_distribution(df)
    plot_age_by_gender_grouped(df)
    plot_age_group_summary(df)

if __name__ == "__main__":
    run()
