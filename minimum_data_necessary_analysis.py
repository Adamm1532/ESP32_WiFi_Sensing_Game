from hampel import hampel
import numpy as np
from scipy.signal import savgol_filter
import pandas as pd
import os
import matplotlib.pyplot as plt
import re
from math import sqrt
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import json


def load_and_filter(main_folder_path='Calibration_dataset/User1_noChange/CSI_Data1'):
    activity_dataframes = []
    label_list = []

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

    columns_to_drop = [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63]
    for df in denoised_dataframes:
        df.drop(df.columns[columns_to_drop], axis=1, inplace=True)

    return denoised_dataframes, label_list


def make_segments(denoised_dataframes, label_list, loops, rows_per_loop, window):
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

    X = np.array(segment_dataframes)
    X = X.astype('float32')
    X /= 255
    X = X[..., np.newaxis]

    return X, np.array(labels), np.array(groups)


def load_real_data(label_encoder, path='Live_prediction_dataset/User1_noChange/Data/pose_predictions_1.csv'):
    df = pd.read_csv(path)
    X = np.array([json.loads(m) for m in df['Input_matrix']], dtype='float32')
    X = X.reshape(-1, 50, 52, 1)
    if X.max() > 1.5:
        X /= 255

    label_fix = {'ski_pose': 'ski_jump'}
    labels = [l if l in label_encoder.classes_ else label_fix[l] for l in df['Ground_truth']]
    y = label_encoder.transform(labels)

    print(X.shape, np.unique(y, return_counts=True))
    return X, y


def split_data(X, labels, groups, label_encoder, train_loops, loops, holdout_loops):
    test_mask = groups >= loops - holdout_loops
    train_mask = groups < train_loops

    X_train, X_test = X[train_mask], X[test_mask]
    y_train = label_encoder.transform(labels[train_mask])
    y_test = label_encoder.transform(labels[test_mask])
    print(len(X_train), len(X_test))

    return X_train, X_test, y_train, y_test

def train(X_train, y_train, tests):
    accuracies = {t: {} for t in tests}

    F_train = X_train[..., 0].reshape(len(X_train), -1)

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

    for name, clf in classical_models.items():
        clf.fit(F_train, y_train)
        for t, (X_t, y_t) in tests.items():
            F_t = X_t[..., 0].reshape(len(X_t), -1)
            acc = accuracy_score(y_t, clf.predict(F_t))
            accuracies[t][name] = acc
            print(f"{name.upper()} {t} accuracy: {acc:.3f}")

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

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

    model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=8,
        verbose=0
    )

    for t, (X_t, y_t) in tests.items():
        loss, acc = model.evaluate(X_t, y_t, verbose=0)
        accuracies[t]["cnn"] = acc
        print(f"CNN {t} accuracy: {acc:.3f} (loss {loss:.3f})")

    return accuracies


def save_results(test_name, title, sizes, results, folder='minimum_data_needed'):
    os.makedirs(folder, exist_ok=True)

    # txt with training samples and accuracy of each model
    with open(os.path.join(folder, f"{test_name}_accuracy.txt"), "w") as f:
        f.write("training_samples\t" + "\t".join(n.upper() for n in results) + "\n")
        for i, size in enumerate(sizes):
            f.write(f"{size}\t" + "\t".join(f"{accs[i]:.4f}" for accs in results.values()) + "\n")

    plt.figure(figsize=(8, 6))
    for name, accs in results.items():
        plt.plot(sizes, accs, marker='o', label=name.upper())
    plt.xlabel('Training samples')
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(folder, f"{test_name}_accuracy.pdf"))
    plt.show()


def main():
    loops = 14
    rows_per_loop = 800
    window = 50
    holdout_loops = 4

    denoised_dataframes, label_list = load_and_filter()
    X, labels, groups = make_segments(denoised_dataframes, label_list,
                                      loops, rows_per_loop, window)

    label_encoder = LabelEncoder()
    label_encoder.fit(labels)

    X_real, y_real = load_real_data(label_encoder)

    sizes = []
    results = {t: {"svm": [], "mlp": [], "cnn": []} for t in ("holdout", "real")}

    # start with all available training loops, remove one each iteration
    for train_loops in range(loops - holdout_loops, 0, -1):
        print(f"\n===== {train_loops} training loops =====")
        X_train, X_test, y_train, y_test = split_data(X, labels, groups, label_encoder,
                                                      train_loops, loops, holdout_loops)
        tests = {"holdout": (X_test, y_test), "real": (X_real, y_real)}
        accuracies = train(X_train, y_train, tests)

        sizes.append(len(X_train))
        for t in tests:
            for name, acc in accuracies[t].items():
                results[t][name].append(acc)

    print("\nTraining samples:", sizes)
    for t in results:
        print(f"\n{t} accuracy")
        for name, accs in results[t].items():
            print(name.upper(), [round(a, 3) for a in accs])

    save_results("holdout", "Accuracy on held-out loops vs training data", sizes, results["holdout"])
    save_results("real", "Accuracy on real data vs training data", sizes, results["real"])


if __name__ == "__main__":
    main()