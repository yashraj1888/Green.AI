"""Live tracking of a real training run.

    with CarbonTracker("resnet-run-1", model_type="CNN", region="India") as t:
        train()
    print(t.result)
"""
import threading
import time

import psutil

from . import energy, hardware, storage


class CarbonTracker:
    def __init__(self, name, model_type="Other", region="India", dataset_size=0,
                 parameters_m=0.0, epochs=0, batch_size=0, precision="fp32",
                 accuracy=None, pue=1.0, interval=2.0, db_path=None, save=True):
        self.meta = dict(name=name, model_type=model_type, region=region,
                         dataset_size=dataset_size, parameters_m=parameters_m,
                         epochs=epochs, batch_size=batch_size, precision=precision,
                         accuracy=accuracy, pue=pue)
        if region not in energy.GRID_INTENSITY:
            raise ValueError(f"Unknown region {region!r}. Choose from {list(energy.GRID_INTENSITY)}")
        self.interval, self.db_path, self.save = interval, db_path, save
        self.result = None

    def __enter__(self):
        self.hw = hardware.detect()
        self._stop = threading.Event()
        self._kwh = {"cpu": 0.0, "gpu": 0.0, "ram": 0.0}
        self._util = {"cpu": 0.0, "gpu": 0.0}   # time-weighted sums
        self._gpu_measured = False
        psutil.cpu_percent(None)                # prime the counter
        self._start = self._last = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def _sample(self):
        now = time.monotonic()
        dt, self._last = now - self._last, now
        cpu_u = psutil.cpu_percent(None) / 100          # whole machine, not just this process
        cpu_w = energy.chip_power(self.hw["cpu_tdp_w"], cpu_u)
        gpu_w, gpu_u = 0.0, []
        for row in hardware.nvidia_query("utilization.gpu,power.draw"):
            try:
                gpu_u.append(float(row[0]) / 100)
                gpu_w += float(row[1])                  # real sensor reading
                self._gpu_measured = True
            except (ValueError, IndexError):            # laptop GPUs may report N/A
                gpu_w += energy.chip_power(self.hw["gpu_tdp_w"], gpu_u[-1] if gpu_u else 0.5)
        ram_w = psutil.virtual_memory().used / 1024**3 * energy.RAM_W_PER_GB
        for key, watts in (("cpu", cpu_w), ("gpu", gpu_w), ("ram", ram_w)):
            self._kwh[key] += watts * dt / 3_600_000
        self._util["cpu"] += cpu_u * dt
        self._util["gpu"] += (sum(gpu_u) / len(gpu_u) if gpu_u else 0) * dt

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join()
        self._sample()                                  # cover the final partial interval
        seconds = max(self._last - self._start, 1e-9)
        base = sum(self._kwh.values())
        total = base * self.meta["pue"]
        intensity = energy.GRID_INTENSITY[self.meta["region"]]
        self.result = {
            **self.meta,
            "hours": seconds / 3600,
            "cpu_name": self.hw["cpu_name"], "cpu_tdp_w": self.hw["cpu_tdp_w"],
            "gpu_name": self.hw["gpu_name"], "gpu_count": self.hw["gpu_count"],
            "gpu_tdp_w": self.hw["gpu_tdp_w"], "ram_gb": self.hw["ram_gb"],
            "cpu_util": self._util["cpu"] / seconds, "gpu_util": self._util["gpu"] / seconds,
            "cpu_kwh": self._kwh["cpu"], "gpu_kwh": self._kwh["gpu"], "ram_kwh": self._kwh["ram"],
            "energy_kwh": total, "intensity": intensity,
            "co2_kg": energy.co2_kg(total, intensity),
            "source": "tracked (GPU sensor)" if self._gpu_measured else "tracked (estimated power)",
        }
        if exc_type:
            self.result["name"] += " (failed)"          # failed runs still used electricity
        if self.save:
            storage.add_run(self.result, self.db_path)
        return False
