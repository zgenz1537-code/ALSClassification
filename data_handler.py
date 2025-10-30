import warnings
import numpy as np

import pandas as pd
from sklearn.preprocessing import StandardScaler
from utils import print_df_to_table, CLASSES
from imblearn.over_sampling import SMOTE

pd.set_option("use_inf_as_na", True)
warnings.filterwarnings("ignore", category=Warning)


def show_count(df, class_col):
    print("[INFO] Class Distribution")
    cvc = df[class_col].value_counts(sort=False)
    sdf = cvc.to_frame()
    sdf.insert(0, "Class", cvc.index)
    sdf.columns = ["Class", "Count"]
    print_df_to_table(sdf)
    return df


def load_data():
    print("[INFO] Loading Dataset")
    df = pd.read_csv("Data\Minsk2020_ALS_dataset.csv")
    df.columns = df.columns.tolist()[:-1] + ["class"]
    return df


def preprocess_data(df):
    df.dropna(inplace=True)
    df.drop(["ID"], axis=1, inplace=True)
    df["Sex"].replace({"M": 0, "F": 1}, inplace=True)
    x = df.values[:, :-1]
    y = df.values[:, -1].reshape(-1, 1)
    smote = SMOTE()
    x, y = smote.fit_resample(x, y)
    mm = StandardScaler()
    x = mm.fit_transform(x, y)
    df = pd.DataFrame(np.concatenate([x, y.reshape(-1, 1)], axis=1), columns=df.columns)
    show_count(df, "class")
    print("[INFO] Data Shape After Preprocessed :: {0}".format(df.shape))
    print("[INFO] Saving Preprocessed Data To :: Data/preprocessed.csv")
    df.to_csv("Data/preprocessed.csv", index=False)
    return df


if __name__ == "__main__":
    preprocess_data(load_data())
