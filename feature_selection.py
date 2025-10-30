if True:
    from reset_random import reset_random

    reset_random()
import os

import numpy as np
import pandas as pd

from BHOA import BinaryHiking

CLASS = "class"


def save_data(df, cols, save_dir):
    columns = list(df.columns)
    selected_cols = []
    for col in cols:
        selected_cols.append(columns[col])
    print("[INFO] Total Features :: {0}".format(len(columns)))
    print("[INFO] Selected Features :: {0}".format(len(selected_cols)))
    print("[INFO] Saving Data With Selected Features")
    with open(os.path.join(save_dir, "selected_features.txt"), "w") as f:
        f.write("\n".join(selected_cols))
        print()
    selected_cols.extend([CLASS])
    df[selected_cols].to_csv(
        os.path.join(save_dir, "features_selected.csv"), index=False
    )
    return df[selected_cols]


def save_sample(fes):
    df = pd.read_csv(fes)
    selected_cols = list(df.columns)[:-1]
    print("[INFO] Selected Features :: {0}".format(selected_cols))
    return df


def select_features(df):
    reset_random()
    sd = "Data/features"
    df_ = df.copy(deep=True)
    print("[INFO] Features Shape :: {0}".format(df.values[:, :-1].shape))
    x_, y_ = df.values[:, :-1], df.values[:, -1]
    print("[INFO] Feature Selection Using Binary Hiking Optimization Algorithm")
    os.makedirs(sd, exist_ok=True)
    solution = BinaryHiking(
        num_agents=10,
        max_iter=30,
        train_data=x_,
        train_label=y_,
        save_conv_graph=True,
        save_dir=sd,
    )
    selected_feats = np.flatnonzero(solution.best_agent)
    return save_data(df_, selected_feats, sd)


if __name__ == "__main__":
    select_features(pd.read_csv("Data/preprocessed.csv"))
