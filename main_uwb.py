import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import os

# column names
FEATURE_COLS = [
    "RANGE",       # measured range / time of flight between uwb nodes
    "FP_AMP1",     # first path amplitude part 1 - strength of the detected first signal path
    "FP_AMP2",     # first path amplitude part 2
    "FP_AMP3",     # first path amplitude part 3
    "STDEV_NOISE",  # standard deviation of background noise in the channel
    "CIR_PWR",     # total channel impulse response power
    "MAX_NOISE",   # maximum noise value observed in the channel
    "RXPACC",      # number of received preamble symbols, relates to signal quality
    "FRAME_LEN",   # length of the uwb frame in bytes
    "PREAM_LEN",   # preamble length used in the transmission
    # CH, BITRATE, PRFR excluded: near-zero reconstruction error across all samples
]

# 1 = nlos (anomalous), 0 = los (normal)
LABEL_COL = "NLOS"

# the 7 indoor location names used as scenario labels
# these replace the rma_los/rma_nlos/uma_los/uma_nlos structure of the original dataset
LOCATIONS = [
    "office1",
    "office2",
    "apartment",
    "workshop",
    "kitchen",
    "bedroom",
    "boiler_room",
]

DATA_DIR = "UWB-LOS-NLOS-dataset"

FILES = [
    "uwb_dataset_part1.csv",
    "uwb_dataset_part2.csv",
    "uwb_dataset_part3.csv",
    "uwb_dataset_part4.csv",
    "uwb_dataset_part5.csv",
    "uwb_dataset_part6.csv",
    "uwb_dataset_part7.csv",
]


def load_raw() -> pd.DataFrame:
    # loads all 7 csv files and combines them into a single dataframe
    # assigns a location label to each file based on its order

    dfs = []  # empty list to store individual dataframes before combining

    for i, file in enumerate(FILES):  # loops through each filename and its index
        path = os.path.join(DATA_DIR, file)  # constructs the full file path
        df = pd.read_csv(path)  # loads csv

        cols_to_keep = [LABEL_COL] + FEATURE_COLS  # list of columns
        df = df[cols_to_keep]  # drops all other columns including the 1016 cir samples

        df["location"] = LOCATIONS[i]  # assigns a location label to every row in this file
        dfs.append(df)  # adds the processed dataframe to the list

    combined = pd.concat(dfs, ignore_index=True)  # combines all 7 dataframes row-wise and resets the index
    return combined  # returns the full 42000 row combined dataframe


def get_data(test_size: float = 0.2, random_state: int = 42):
    # full preprocessing pipeline for the uwb dataset

    df = load_raw()  # calls load_raw to get the combined 42000 row dataframe

    # standardises all 14 feature columns to zero mean and unit variance
    scaler = StandardScaler()  # creates a standardscaler object
    df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])  # fits and transforms all feature columns

    # splits dataset into 80% training and 20% validation
    # stratify on the nlos label to ensure equal proportion of los and nlos in both splits
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[LABEL_COL]     # ensures equal los/nlos ratio in both sets
    )

    # converts training feature values to a pytorch float tensor
    X_train = torch.tensor(
        train_df[FEATURE_COLS].values,
        dtype=torch.float32
    )

    # converts validation feature values to a pytorch float tensor
    X_val = torch.tensor(
        val_df[FEATURE_COLS].values,
        dtype=torch.float32
    )

    # extracts ground truth labels as numpy arrays
    train_labels = train_df[LABEL_COL].values   # binary labels for training samples
    val_labels = val_df[LABEL_COL].values     # binary labels for validation samples

    # also extract location labels for per-location analysis
    train_locations = train_df["location"].values  # location strings for training samples
    val_locations = val_df["location"].values    # location strings for validation samples

    return X_train, X_val, scaler, train_labels, val_labels, train_locations, val_locations
    # returns training tensor, validation tensor, fitted scaler, binary labels, and location labels


def get_location_tensors():
    # returns a dictionary mapping each location name to its feature tensor

    df = load_raw()  # loads the raw combined dataframe

    scaler = StandardScaler()  # creates a new standardscaler object
    df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])  # standardises features

    location_tensors = {}  # empty dictionary to store each location's tensor
    location_labels = {}  # empty dictionary to store each location's binary nlos labels

    for location in LOCATIONS:  # loops through each location name
        subset = df[df["location"] == location]  # filters rows belonging to this location
        location_tensors[location] = torch.tensor(
            subset[FEATURE_COLS].values, dtype=torch.float32
        )  # converts feature values to float tensor and stores in dictionary
        location_labels[location] = subset[LABEL_COL].values
        # stores the binary nlos labels for this location for evaluation

    return location_tensors, location_labels, scaler
    # returns tensor dictionary, label dictionary, and the fitted scaler


if __name__ == "__main__":
    # verifies shapes, scaling, label distribution, and location breakdown

    X_train, X_val, scaler, train_labels, val_labels, train_locs, val_locs = get_data()

    print("=== UWB Dataset Summary ===")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Training mean: {X_train.mean():.4f}  (should be ≈ 0)")
    print(f"  Training std: {X_train.std():.4f}   (should be ≈ 1)")
    print()

    # shows the proportion of los vs nlos samples
    print("=== Label Distribution (train) ===")
    unique, counts = np.unique(train_labels, return_counts=True)  # counts los and nlos samples
    for label, count in zip(unique, counts):  # loops through each label value
        name = "NLOS (anomalous)" if label == 1 else "LOS (normal)"  # maps 0/1 to readable name
        print(f"  {name}: {count} samples ({count/len(train_labels)*100:.1f}%)")

    print()
    print("=== Location Distribution (train) ===")
    unique_locs, loc_counts = np.unique(train_locs, return_counts=True)
    for loc, count in zip(unique_locs, loc_counts):  # loops through each location
        print(f"  {loc}: {count} samples")

    print()
    print("=== Feature Names ===")
    for i, name in enumerate(FEATURE_COLS):  # loops through feature column names
        print(f"  feature_{i+1:02d} = {name}")  # prints the index and real feature name
