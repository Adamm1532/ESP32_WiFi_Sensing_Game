import csv
import time
from CSI_collection import SerialReader, read_serial_to_csv

POSES = ["standing", "crouching", "ski_jump", "x_pose"]
LOOPS = 8
REST = 5

def collect_data(ser, progress_queue):
    reader = SerialReader(ser)

    writers = {}
    files = {}
    for pose in POSES:
        f = open(f"CSI_Data/{pose}.csv", mode="w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(["type","role","mac","rssi","rate","sig_mode","mcs","bandwidth","smoothing","not_sounding",
                         "aggregation","stbc","fec_coding","sgi","noise_floor","ampdu_cnt","channel","secondary_channel",
                         "local_timestamp","ant","sig_len","rx_state","real_time_set","real_timestamp","len","CSI_DATA"])
        files[pose] = f
        writers[pose] = writer

    print("Get ready to stand on the correct spot!")
    time.sleep(5)
    try:
        for loop in range (LOOPS):
            for i, pose in enumerate(POSES):
                progress_queue.put([pose, str(loop+1)])
                while True:
                    lines = read_serial_to_csv(reader, 800, 10)
                    if lines is None:
                        u = 15
                        while u:
                            print(f"INCORRECT DATA, DO POSE {pose} AGAIN in {u} SECONDS")
                            time.sleep(1)
                            u = u - 1
                        print("Do the same pose now!")
                    else:
                        for line in lines:
                            writers[pose].writerow([field.strip() for field in line])
                        break
                if not (loop+1 == LOOPS and pose == "x_pose"):
                    if i < len(POSES) - 1:
                        next_pose = POSES[i+1]
                    else:
                        next_pose = POSES[0]
                    progress_queue.put([pose, next_pose, str(loop+1)])
                    # print(f"Rest for {REST} seconds and get ready for pose {next_pose}\n")
                    time.sleep(REST)

    finally:
        for f in files.values():
            f.close()

    reader.stop()
    ser.reset_input_buffer()

    progress_queue.put(["quit"])