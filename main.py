import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import os

# column names assigned to each feature in the dataset
FEATURE_COLS = [
    "feature_1", "feature_2", "feature_3",
    "feature_4", "feature_5", "feature_6", "feature_7"
]

# maps each csv filename to its scenario
FILES = {
    "v1_RMALOS.csv":  "RMA_LOS",
    "v1_RMANLOS.csv": "RMA_NLOS",
    "v1_UMALOS.csv":  "UMA_LOS",
    "v1_UMANLOS.csv": "UMA_NLOS",
}

DATA_DIR = "AI-Driven Wireless Network Anomaly Detection Dataset"


# loads all csv files
def load_raw() -> pd.DataFrame:

    dfs = []  # stores individual dataframes
    for file, scenario in FILES.items():
        path = os.path.join(DATA_DIR, file)
        df = pd.read_csv(path, header=None)  # doesn't treat the 1st row as column names
        df.columns = FEATURE_COLS  # assigns feature column names
        df["scenario"] = scenario  # adds a scenario label
        dfs.append(df)

    # combines all and returns the combined dataframe
    combined = pd.concat(dfs, ignore_index=True)
    return combined


# full preprocessing pipeline
def get_data(test_size: float = 0.2, random_state: int = 42):

    df = load_raw()  # gets the combined dataframe

    # standardises all feature columns to 0 mean and unit variance
    scaler = StandardScaler()  # creates a standardscaler object
    df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])
    # fits scaler on data, transforms sll feature columns

    # splits dataset 80/20 training/validation
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["scenario"]  # all scenarios appear in both sets
    )

    # converts training feature values to a float tensor
    X_train = torch.tensor(
        train_df[FEATURE_COLS].values, dtype=torch.float32
    )

    # converts validation feature values to a float tensor
    X_val = torch.tensor(
        val_df[FEATURE_COLS].values, dtype=torch.float32
    )

    # array of scenario strings for training samples
    train_labels = train_df["scenario"].values
    # same but for validation
    val_labels = val_df["scenario"].values

    # returns training validation tensor, fitted scaler and both label arrays
    return X_train, X_val, scaler, train_labels, val_labels


def get_scenario_tensors():

    df = load_raw()

    scaler = StandardScaler()
    df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])

    scenario_tensors = {}  # empty dictionary to store tensors
    for scenario in df["scenario"].unique():
        subset = df[df["scenario"] == scenario][FEATURE_COLS].values  # extracts features
        scenario_tensors[scenario] = torch.tensor(subset, dtype=torch.float32)  # stores

    # returns the dictionary and the fitted scaler
    return scenario_tensors, scaler


# quick sanity check
if __name__ == "__main__":

    # calls the full preprocessing pipeline
    X_train, X_val, scaler, train_labels, val_labels = get_data()

    print(" -- Dataset summary : ")
    print(f"  Training samples   : {X_train.shape[0]}")
    print(f"  Validation samples : {X_val.shape[0]}")
    print(f"  Features           : {X_train.shape[1]}")
    print(f"  Training mean      : {X_train.mean():.4f}")
    print(f"  Training std       : {X_train.std():.4f}")
    print()
    print(" -- Scenario distribution (train) : ")
    # counts samples per scenario in training set
    unique, counts = np.unique(train_labels, return_counts=True)
    for s, c in zip(unique, counts):
        print(f"  {s}: {c} samples")
