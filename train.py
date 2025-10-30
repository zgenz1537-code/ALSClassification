if True:
    from reset_random import reset_random

    reset_random()
import os
import shutil

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint
from data_handler import CLASSES
from keras.utils import to_categorical
from model import buildModel
from utils import TrainingCallback, plot

matplotlib.use("Qt5Agg")
plt.rcParams["font.family"] = "Space Mono"

ACC_PLOT = plt.figure(num=2)
LOSS_PLOT = plt.figure(num=3)
RESULTS_PLOT = {
    "Train": {
        "CONF_MAT": plt.figure(num=4, figsize=(6, 6)),
        "PR_CURVE": plt.figure(num=5),
        "ROC_CURVE": plt.figure(num=6),
    },
    "Test": {
        "CONF_MAT": plt.figure(num=7, figsize=(6, 6)),
        "PR_CURVE": plt.figure(num=8),
        "ROC_CURVE": plt.figure(num=9),
    },
}


def get_data():
    dp = "Data/features/features_selected.csv"
    print("[INFO] Loading Data :: {0}".format(dp))
    df = pd.read_csv(dp)
    x_, y_ = df.values[:, :-1], df.values[:, -1]
    return x_, y_


def train():
    reset_random()

    x, y = get_data()
    x = np.expand_dims(x, axis=1)

    print("[INFO] Splitting Data Into Training|Testing => 70|30")
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.3, shuffle=True, random_state=1
    )
    y_cat = to_categorical(y, len(CLASSES))
    train_y_cat = to_categorical(train_y, len(CLASSES))
    test_y_cat = to_categorical(test_y, len(CLASSES))
    print("[INFO] X Shape :: {0}".format(x.shape))
    print("[INFO] Train X Shape :: {0}".format(train_x.shape))
    print("[INFO] Test X Shape :: {0}".format(test_x.shape))

    model_dir = "models"
    if os.path.isdir(model_dir):
        shutil.rmtree(model_dir)
    os.makedirs(model_dir, exist_ok=True)

    acc_loss_csv_path = os.path.join(model_dir, "acc_loss.csv")
    model_path = os.path.join(model_dir, "model.h5")

    training_cb = TrainingCallback(acc_loss_csv_path, ACC_PLOT, LOSS_PLOT)
    checkpoint = ModelCheckpoint(
        model_path,
        save_best_only=True,
        save_weights_only=True,
        monitor="val_accuracy",
        mode="max",
        verbose=False,
    )

    model = buildModel(x.shape[1:], len(CLASSES))

    initial_epoch = 0
    if os.path.isfile(model_path) and os.path.isfile(acc_loss_csv_path):
        print("[INFO] Loading Pre-Trained Model :: {0}".format(model_path))
        model.load_weights(model_path)
        initial_epoch = len(pd.read_csv(acc_loss_csv_path))

    print("[INFO] Fitting Data")
    model.fit(
        x,
        y_cat,
        validation_data=(x, y_cat),
        epochs=25,
        batch_size=16,
        verbose=0,
        initial_epoch=initial_epoch,
        callbacks=[training_cb, checkpoint],
    )

    model.load_weights(model_path)

    train_prob = model.predict(train_x, verbose=False)
    train_pred = np.argmax(train_prob, axis=1)
    plot(
        train_y.astype(int),
        train_pred,
        train_prob,
        RESULTS_PLOT,
        "results/Train",
    )

    test_prob = model.predict(test_x, verbose=False)
    test_pred = np.argmax(test_prob, axis=1)
    plot(
        test_y.astype(int),
        test_pred,
        test_prob,
        RESULTS_PLOT,
        "results/Test",
    )


if __name__ == "__main__":
    train()
