import pandas as pd
from src.demographics.constants import AGE_ORDER, ORIGINAL_CSV_PATH, CLEAN_CSV_PATH

def modify_structure_of_csv(path=ORIGINAL_CSV_PATH):
    df = pd.read_csv(path, skiprows=1, header = None)
    df.columns = ["Participant_ID", "Gender", "Age"]
    df["Gender"] = df["Gender"].map({1: "Female", 2: "Male"})
    df["Age"] = pd.Categorical(df["Age"], categories=AGE_ORDER, ordered=True)
    return df

def export_csv():
    df = modify_structure_of_csv()
    df.to_csv(CLEAN_CSV_PATH, index=False)

def run(): export_csv()