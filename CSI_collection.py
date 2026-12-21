import time
import threading
from queue import Queue, Empty

class SerialReader:
    def __init__(self, ser):
        self.ser = ser
        self.queue = Queue()
        self.collecting = threading.Event()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.collecting.clear()
        self.thread.join(timeout=2)

    def _run(self):
        buf = b""
        while self.running:
            try:
                buf += self.ser.read(max(1, self.ser.in_waiting))
            except Exception as e:
                print("Serial error:", e)
                time.sleep(0.1)
                continue
            parts = buf.split(b"\n")
            buf = parts.pop()  # keep the incomplete last line
            if self.collecting.is_set():
                for raw in parts:
                    self.queue.put(raw)

    def clear(self):
        try:
            while True:
                self.queue.get_nowait()
        except Empty:
            pass

    def start_collecting(self):
        self.collecting.clear()
        self.clear()
        self.collecting.set()

    def stop_collecting(self):
        self.collecting.clear()

    def first_line(self, timeout=2):
        self.start_collecting()
        try:
            text = self.queue.get(timeout=timeout).decode("utf-8", errors="ignore")
        except Empty:
            text = ""
        self.stop_collecting()
        return text

def read_serial_to_csv(reader, nr_of_rows, max_duration_seconds):
    print_line = True
    count = 0
    rejected = 0
    line_buffer = []
    reader.start_collecting()
    start_time = time.time()
    while count < nr_of_rows and (time.time() - start_time) < max_duration_seconds:
        try:
            raw = reader.queue.get(timeout=0.5)
        except Empty:
            continue
        line = raw.decode('utf-8', errors='ignore').strip()
        if not line:
            continue
        if print_line:
            print(line)
            print_line = False
        if line.count('[') == 1 and line.count(']') == 1:
            line2 = line.split(',')
            if len(line2) > 2:
                CSI_data = line2[-1].replace('[', '').replace(']', '').split(' ')
                if (line2[0] == "CSI_DATA" and line2[1] == "AP" and line2[2] == "00:00:00:00:00:00"
                        and len(line2) == 26 and len(CSI_data) == 129):
                    line_buffer.append(line2)
                    count += 1
                    continue
        rejected += 1
    reader.stop_collecting()
    print(count, "good,", rejected, "rejected,", round(time.time() - start_time, 2), "s")
    if count < nr_of_rows:
        return None
    return line_buffer