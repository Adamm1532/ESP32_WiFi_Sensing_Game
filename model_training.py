from hampel import hampel
import numpy as np
from scipy.signal import savgol_filter
import pandas as pd
import os
import matplotlib.pyplot as plt
import re
from math import sqrt, atan2
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, Dropout, Attention
from tensorflow.keras.losses import SparseCategoricalCrossentropy
import seaborn as sns
import joblib
import csv
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import time


def train():
    # Specify the path to your main folder
    main_folder_path = ('CSI_Data/')

    activity_dataframes = []
    label_list = []

    data_cleaning_start = time.time()

    for file_name in os.listdir(main_folder_path):
        if file_name.endswith('.csv'):
            print(file_name)
            file_path = os.path.join(main_folder_path, file_name)
            label_list.append(file_name.replace('.csv', ''))
            df = pd.read_csv(file_path, on_bad_lines='skip')
            activity_dataframes.append(df)

    print(len(activity_dataframes))
    for dataframe in activity_dataframes:
        print(dataframe.shape)

    min_length = min(len(df) for df in activity_dataframes)
    print(f"\nShortest DataFrame length: {min_length}")

    trimmed_dataframes = [df.iloc[:min_length].copy() for df in activity_dataframes]

    print("\nAFTER TRIMMING:")
    for df in trimmed_dataframes:
        print(df.shape)

    amp_dataframes = []
    above_100_count = 0
    above_500_count = 0

    for df in trimmed_dataframes:
        data = []

        for _, row in df.iterrows():
            imaginary = []
            real = []
            amplitudes = []

            if isinstance(row['CSI_DATA'], str):
                try:
                    csi_string = re.findall(r"\[(.*)\]", row['CSI_DATA'])[0]

                    csi_raw = []
                    for x in csi_string.split(" "):
                        try:
                            csi_raw.append(int(x))
                        except ValueError:
                            csi_raw.append(0)

                    for i in range(len(csi_raw)):
                        if i % 2 == 0:
                            imaginary.append(csi_raw[i])
                        else:
                            real.append(csi_raw[i])

                    for i in range(int(len(csi_raw) / 2)):
                        amp = sqrt(imaginary[i] ** 2 + real[i] ** 2)
                        if amp < 40.0:
                            amplitudes.append(amp)
                        else:
                            if amp != 105.60303025955268:
                                print("WARNING! TOO HIGH AMPLITUDE")
                                print(amp)
                                if amp > 500:
                                    above_500_count += 1
                                if amp > 100:
                                    above_100_count += 1

                            amplitudes.append(35.0)

                    if not any(np.isnan(amplitudes)):
                        data.append(amplitudes)
                    else:
                        print("Skipping row with NaN amplitude.")
                except (IndexError, ValueError) as e:
                    print(f"Skipping malformed row: {e}")
                    continue
            else:
                print(f"Skipping row due to invalid CSI_DATA type: {row['CSI_DATA']}")
                continue

        clean_data = [row for row in data if len(row) == 64 and not any(np.isnan(row))]
        temp_df = pd.DataFrame(clean_data)
        amp_dataframes.append(temp_df)

    print(label_list)
    print(amp_dataframes)
    print(above_100_count)
    print(above_500_count)

    plt.figure(figsize=(8, 6))
    plt.plot(amp_dataframes[1][50],color='g')
    plt.xlabel('Index')
    plt.ylabel('Amplitude')
    plt.title('Raw CSI Amplitude Data')
    # plt.savefig("Raw_CSI_Amplitude.pdf")
    plt.show()


    denoised_dataframes = []
    for amplitude in amp_dataframes:
        filtered_data = pd.DataFrame()
        for col in amplitude.columns:
          col_series = amplitude[col]
          # Hampel filter
          hampel_filtered = hampel(col_series, window_size=11)
          # Savitzky-Golay filter
          sg_filtered = savgol_filter(hampel_filtered.filtered_data, window_length=11, polyorder=3)
          filtered_data[col] = sg_filtered
        denoised_dataframes.append(filtered_data)

    for i, df in enumerate(denoised_dataframes):
        print(f"[Filter Check] File {i}: shape = {df.shape}, NaNs = {df.isna().sum().sum()}, Any NaN rows: {df.isna().any(axis=1).sum()}")

    plt.figure(figsize=(8, 6))
    plt.plot(denoised_dataframes[1][50],color='g')
    plt.xlabel('Index')
    plt.ylabel('Amplitude')
    plt.title('Denoise CSI Amplitude Data')
    # plt.savefig("Denoised_CSI_Amplitude.pdf")
    plt.show()

    columns_to_drop = [0,1,2,3,4,5,32,59,60,61,62,63]
    for df in denoised_dataframes:
        df.drop(df.columns[columns_to_drop], axis=1,inplace=True)

    print(f"\nDATA CLEANING TIME: {time.time() - data_cleaning_start}")

    loops = 8
    rows_per_loop = 800
    window = 50
    holdout_loops = 2

    segment_dataframes = []
    labels = []
    groups = []
    for i, df in enumerate(denoised_dataframes):
        assert len(df) >= loops * rows_per_loop, f"{label_list[i]} has only {len(df)} rows"
        for loop in range(loops):
            loop_df = df.iloc[loop * rows_per_loop:(loop + 1) * rows_per_loop]
            for start in range(0, rows_per_loop, window):
                segment_dataframes.append(loop_df.iloc[start:start + window])
                labels.append(label_list[i])
                groups.append(loop)

    print(len(segment_dataframes))
    print(len(labels))

    def visualize_pose_comparison(segment_dataframes, labels, num_samples=3):
        poses = ['crouching', 'ski_jump', 'standing', 'x_pose']
        letters = 'abcdefghijkl'

        samples = {
            p: [seg.values.T for seg, lab in zip(segment_dataframes, labels) if lab == p][:num_samples]
            for p in poses
        }

        vmin = min(s.min() for v in samples.values() for s in v)
        vmax = max(s.max() for v in samples.values() for s in v)

        fig, axes = plt.subplots(len(poses), num_samples,
                                 figsize=(6 * num_samples, 4.2 * len(poses)),
                                 constrained_layout=True)

        for r, pose in enumerate(poses):
            for c, data in enumerate(samples[pose]):
                ax = axes[r][c]
                hm = sns.heatmap(data, cmap='viridis', ax=ax, vmin=vmin, vmax=vmax,
                                 cbar=False, xticklabels=10, yticklabels=10,
                                 rasterized=True)
                ax.invert_yaxis()
                ax.set_title(f"({letters[r * num_samples + c]}) {pose.replace('_', ' ').capitalize()}, sample {c + 1}",
                             fontsize=16, fontweight='bold')
                ax.tick_params(axis='both', labelsize=13)
                plt.setp(ax.get_xticklabels(), rotation=0)
                plt.setp(ax.get_yticklabels(), rotation=0)
                if r == len(poses) - 1:
                    ax.set_xlabel("Packet Index", fontsize=20)
                if c == 0:
                    ax.set_ylabel("Subcarrier Index", fontsize=20)

        cbar = fig.colorbar(hm.collections[0], ax=axes, shrink=0.6, pad=0.02)
        cbar.set_label("Amplitude", fontsize=15)
        cbar.ax.tick_params(labelsize=13)

        plt.savefig("3_amplitudes_4_poses_new.pdf", dpi=600, bbox_inches='tight')
        plt.savefig("3_amplitudes_4_poses_new.png", dpi=600, bbox_inches='tight')
        plt.show()

    visualize_pose_comparison(segment_dataframes, labels, num_samples=3)

    labels = np.array(labels)
    groups = np.array(groups)

    test_mask = groups >= loops - holdout_loops

    X_train = [s for s, m in zip(segment_dataframes, test_mask) if not m]
    X_test = [s for s, m in zip(segment_dataframes, test_mask) if m]
    y_train = labels[~test_mask]
    y_test = labels[test_mask]
    print(len(X_train), len(X_test))

    X_train = np.array(X_train)
    X_train = X_train.astype('float32')
    X_train /= 255
    X_test = np.array(X_test)
    X_test = X_test.astype('float32')
    X_test /= 255

    label_encoder = LabelEncoder()
    label_encoder.fit(y_train)
    y_train_encoded = label_encoder.transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    print(np.isnan(X_train).sum(), np.isinf(X_train).sum())
    print(np.unique(y_train_encoded))
    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]
    print(X_train.shape)

    F_train = X_train[..., 0].reshape(len(X_train), -1)
    F_test = X_test[..., 0].reshape(len(X_test), -1)

    seed = 42
    classical_models = {
        "svm": Pipeline([("sc", StandardScaler()),
                         ("clf", SVC(kernel="rbf", C=100, gamma="scale",
                                     random_state=seed))]),
        "mlp": Pipeline([("sc", StandardScaler()),
                         ("clf", MLPClassifier(hidden_layer_sizes=(128, 64),
                                               alpha=1e-4, max_iter=1000,
                                               random_state=seed))]),
    }

    model_training_time = time.time()

    val_results = {}
    for name, clf in classical_models.items():
        simple_model_training_time = time.time()
        clf.fit(F_train, y_train_encoded)
        pred = clf.predict(F_test)
        val_acc = accuracy_score(y_test_encoded, pred)
        val_results[name] = val_acc
        print(f"\n{name.upper()} validation accuracy: {val_acc:.3f}")
        print(classification_report(y_test_encoded, pred,
                                    target_names=label_encoder.classes_,
                                    zero_division=0))
        joblib.dump(clf, f"{name}.joblib")
        print(f"\nMODEL {name} TRAINING TIME: {time.time() - simple_model_training_time}")

    joblib.dump(label_encoder, "label_encoder.joblib")

    # Define the CNN model
    model = keras.Sequential([
        keras.layers.Input(shape=(50, 52, 1)),
        keras.layers.Conv2D(32, 7, activation='relu'),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(96, 5, activation='relu'),
        keras.layers.MaxPooling2D(2),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(4, activation='softmax')

    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()

    cnn_training_time = time.time()
    history = model.fit(
        X_train, y_train_encoded,
        epochs=30,
        batch_size=8,
        validation_data=(X_test, y_test_encoded)
    )
    print(f"\nCNN TRAINING TIME: {time.time() - cnn_training_time}")
    print(f"\nTOTAL TRAINING TIME: {time.time() - model_training_time}")

    model.save('engine.keras')

    val_results["cnn"] = history.history["val_accuracy"][-1]

    log_path = "validation_accuracy.csv"
    write_header = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "svm", "mlp", "cnn"])
        writer.writerow([f"{val_results['svm']:.4f}",
                         f"{val_results['mlp']:.4f}",
                         f"{val_results['cnn']:.4f}"])

if __name__ == "__main__":
    train()