import math
import numpy as np
import pandas as pd
import pycuda.driver as cuda
import tensorrt as trt
from collections import deque, Counter
from shared_state import shared_pose, stop_event
import time
from CSI_collection import SerialReader, read_serial_to_csv
import csv
import json
import joblib

POSE_MAP = {
    2: "standing",
    0: "crouching",
    1: "ski_pose",
    3: "x_pose"
}

def load_engine(engine_file_path):
    with open(engine_file_path, 'rb') as f, trt.Runtime(trt.Logger(trt.Logger.INFO)) as runtime:
        engine_data = f.read()
        engine = runtime.deserialize_cuda_engine(engine_data)
    return engine


def allocate_buffers(engine):
    binding_name_input = engine.get_tensor_name(0)
    binding_name_output = engine.get_tensor_name(1)

    h_input = cuda.pagelocked_empty(trt.volume(engine.get_tensor_shape(binding_name_input)), dtype=np.float32)
    h_output = cuda.pagelocked_empty(trt.volume(engine.get_tensor_shape(binding_name_output)), dtype=np.float32)

    d_input = cuda.mem_alloc(h_input.nbytes)
    d_output = cuda.mem_alloc(h_output.nbytes)

    return h_input, d_input, h_output, d_output

def inference(engine, h_input, d_input, h_output, d_output, input_data):
    inference_start = time.perf_counter()
    stream = cuda.Stream()
    input_data = np.array(input_data)
    input_data /= 255
    np.random.seed(123)
    # input_data = np.random.rand(*h_input.shape).astype(np.float32)
    np.copyto(h_input, input_data.ravel())
    binding_name_input = engine.get_tensor_name(0)

    cuda.memcpy_htod_async(d_input, h_input, stream)

    context = engine.create_execution_context()
    context.set_input_shape(binding_name_input, input_data.shape)  # If dynamic shapes
    context.set_tensor_address(binding_name_input, int(d_input))
    binding_name_output = engine.get_tensor_name(1)
    context.set_tensor_address(binding_name_output, int(d_output))
    context.execute_async_v3(stream.handle)

    cuda.memcpy_dtoh_async(h_output, d_output, stream)
    cuda.memcpy_dtoh_async(h_output, d_output, stream)
    stream.synchronize()
    inference_time = time.perf_counter() - inference_start
    print(F"INPUT PREPARATION, CUDA TRANSFERS, TENSORRT EXECUTION AND SYNCHRONIZATION: {inference_time * 1000:.3f} ms")

    return h_output

def process(res):
    amplitude_start = time.perf_counter()
    # Parser
    all_data = res.split(',')
    csi_data = all_data[25].split(" ")
    csi_data[0] = csi_data[0].replace("[", "")
    csi_data[-1] = csi_data[-1].replace("]", "")

    csi_data.pop()
    csi_data = [int(c) for c in csi_data if c]
    imaginary = []
    real = []
    for i, val in enumerate(csi_data):
        if i % 2 == 0:
            imaginary.append(val)
        else:
            real.append(val)

    csi_size = len(csi_data)
    amplitudes = []
    if len(imaginary) > 0 and len(real) > 0:
        for j in range(int(csi_size / 2)):
            amplitude_calc = math.sqrt(imaginary[j] ** 2 + real[j] ** 2)
            amplitudes.append(amplitude_calc)
    df = pd.DataFrame(amplitudes)
    # print("Dataframe: " + df)
    amplitude_time = time.perf_counter() - amplitude_start
    print(F"PARSING AND AMPLITUDE CALCULATION TIME: {amplitude_time * 1000:.3f} ms")
    return df


def predict(df, engine, h_input, d_input, h_output, d_output, prediction_buffer):
    window_start = time.perf_counter()

    columns_to_drop = [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63]  # note for later, in training changed to also delete 0, 1
    df.drop(df.columns[columns_to_drop], axis=1, inplace=True)
    # df = df.transpose().values.reshape((200, 55, 1))
    # print("Dataframe shape: " + df.shape)
    input_for_inference = df.values.astype(np.float32).reshape(1, 50, 52, 1)

    window_construction_time = time.perf_counter() - window_start
    print(f"TIME TO CONSTRUCT WINDOW: {window_construction_time * 1000:.3f} ms")

    output_result = inference(engine, h_input, d_input, h_output, d_output, input_for_inference)

    predicted_class = int(np.argmax(output_result))

    majority_vote_start = time.perf_counter()

    prediction_buffer.append(predicted_class)
    print(prediction_buffer)

    most_common = Counter(prediction_buffer).most_common(1)[0][0]

    majority_voting_time = time.perf_counter() - majority_vote_start
    print(f"TIME FOR ONE MAJORITY VOTE: {majority_voting_time * 1000:.3f} ms")

    game_state_start = time.perf_counter()

    pose = POSE_MAP.get(most_common, "unknown")
    shared_pose.set_pose(pose)

    game_state_update_time = time.perf_counter() - game_state_start
    print(f"TIME FOR GAME STATE UPDATE: {game_state_update_time * 1000:.3f} ms")

    print("Raw prediction:", predicted_class, " | Smoothed:", most_common)
    if most_common == 0:
        print(r""" ####### 
#     # 
#     # 
#     # 
####### """)
    elif most_common == 1:
        print(r"""    #    
    #    
    #    
    #    
    #    """)
    elif most_common == 2:
        print(r""" ####### 
      # 
####### 
#       
####### """)
    else:
        print(r"""####### 
      # 
####### 
      # 
####### """)


def main(ser):
    cuda.init()
    device = cuda.Device(0)
    context = device.make_context()
    try:
        count = 0
        dfs = []
        prediction_buffer = deque(maxlen=5)

        engine_file_path = 'poses.engine'

        trt_logger = trt.Logger(trt.Logger.INFO)
        trt.init_libnvinfer_plugins(trt_logger, '')
        engine = load_engine(engine_file_path)
        h_input, d_input, h_output, d_output = allocate_buffers(engine)
        print(h_input.shape)
        try:
            start = time.time()
            while not stop_event.is_set():
                try:
                    data = ser.readline().decode("utf-8").strip()
                    if "CSI_DATA" in data:
                        if count == 0:
                            window_start_time = time.perf_counter()
                        df = process(data)
                        df_transposed = df.transpose()
                        # print(df_transposed.shape)
                        if df_transposed.shape[1] == 64:
                            # Append the DataFrame to the list
                            dfs.append(df_transposed)
                            count += 1
                        if (count == 50):
                            window_acquisition_time = time.perf_counter() - window_start_time
                            print(f"TIME TO COLLECT WINDOW OF 50 SAMPLES: {window_acquisition_time * 1000:.3f} ms")
                            # print("Chunk", len(perm_amp))
                            result_df = pd.concat(dfs, axis=0)
                            # result_df = result_df.reset_index(drop=True)
                            print(result_df.shape)
                            dfs = []
                            count = 0
                            predict(result_df, engine, h_input, d_input, h_output, d_output, prediction_buffer)
                            end = time.time()
                            # print(end - start)

                except Exception as e:
                    print("Error:", {e})
                    pass

        except KeyboardInterrupt:
            print("Exiting gracefully.")
        finally:
            ser.close()
    finally:
        context.pop()


def build_matrix(lines):
    rows = [process(",".join(l)).values.ravel() for l in lines]
    df = pd.DataFrame(rows)
    df = df.drop(df.columns[[0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63]], axis=1)
    return df.values.astype(np.float32).reshape(50, 52)


def classify_all(matrix, models, engine, h_input, d_input, h_output, d_output):
    scaled = matrix / 255
    flat = scaled.reshape(1, -1)
    results = {}
    for name in ("svm", "mlp"):
        start = time.perf_counter()
        pred = int(models[name].predict(flat)[0])
        results[name] = (pred, time.perf_counter() - start)

    start = time.perf_counter()
    out = inference(engine, h_input, d_input, h_output, d_output,
                    matrix.reshape(1, 50, 52, 1))  # unscaled, inference() divides by 255
    results["cnn"] = (int(np.argmax(out)), time.perf_counter() - start)
    return scaled, results


def collect_poses_and_predictions(ser, progress_queue):
    loops = 8
    poses = list(POSE_MAP.values())


    cuda.init()
    cuda_ctx = cuda.Device(0).make_context()
    reader = None
    f = None
    try:
        trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.INFO), '')
        engine = load_engine('poses.engine')
        models = {n: joblib.load(f"{n}.joblib") for n in ("svm", "mlp")}
        h_input, d_input, h_output, d_output = allocate_buffers(engine)

        reader = SerialReader(ser)
        f = open("pose_predictions.csv", mode="w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(["Input_matrix", "Ground_truth", "CNN_prediction", "CNN_time", "SVM_prediction",
                         "SVM_time", "MLP_prediction", "MLP_time"])

        print("Get ready to stand on the correct spot!")
        time.sleep(5)

        for loop in range(loops):
            for i, pose in enumerate(poses):
                progress_queue.put([pose, str(loop + 1)])
                for j in range(8):
                    while True:
                        lines = read_serial_to_csv(reader, 50, 1.2)
                        if lines is None:
                            for u in range(15, 0, -1):
                                print(f"INCORRECT DATA, DO POSE {pose} AGAIN in {u} SECONDS")
                                time.sleep(1)
                            print("Do the same pose now!")
                            continue

                        matrix = build_matrix(lines)
                        scaled, r = classify_all(matrix, models, engine, h_input, d_input, h_output, d_output)
                        print(f"Saving {pose}, {r['cnn'][0]}, {r['svm'][0]}, {r['mlp'][0]}")
                        writer.writerow([json.dumps(scaled.tolist()), pose,
                                         r["cnn"][0], f"{r['cnn'][1]:.4f}",
                                         r["svm"][0], f"{r['svm'][1]:.4f}",
                                         r["mlp"][0], f"{r['mlp'][1]:.4f}"])
                        f.flush()
                        print(f"Window {j + 1} done. CNN {r['cnn'][0]}, SVM {r['svm'][0]}, MLP {r['mlp'][0]}")
                        break

                if not (loop + 1 == loops and pose == "x_pose"):
                    next_pose = poses[(i + 1) % len(poses)]
                    progress_queue.put([pose, next_pose, str(loop + 1)])
                    time.sleep(5)
    finally:
        if f:
            f.close()
        if reader:
            reader.stop()
        ser.reset_input_buffer()
        cuda_ctx.pop()
        progress_queue.put(["quit"])

# if __name__ == "__main__":
#     main()