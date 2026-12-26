"""Sample the single benchmark GPU independently of the training stream."""

import threading
import time

import pynvml


class Monitor:
    def __enter__(self):
        pynvml.nvmlInit()
        self.device = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.is_set():
            utilization = pynvml.nvmlDeviceGetUtilizationRates(self.device)
            self.samples.append((time.perf_counter(), utilization.gpu))
            self.stop.wait(0.5)

    def mean(self, start, end):
        samples = [v for t, v in self.samples if start <= t < end]
        return sum(samples) / len(samples) if samples else None

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        pynvml.nvmlShutdown()
