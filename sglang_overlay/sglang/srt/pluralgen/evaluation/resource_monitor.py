from __future__ import annotations

import os
import threading
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class PeakMemorySample:
    baseline_bytes: int
    peak_bytes: int
    samples: int
    poll_interval_ms: float

    @property
    def delta_bytes(self) -> int:
        return max(0, self.peak_bytes - self.baseline_bytes)


class PeakMemoryMonitor:
    """Poll a process memory query without hiding sampling failures."""

    def __init__(self, query_bytes: Callable[[], int], poll_interval_ms: float = 2.0):
        if poll_interval_ms <= 0:
            raise ValueError("poll_interval_ms must be positive")
        self._query_bytes = query_bytes
        self._poll_interval_s = poll_interval_ms / 1000.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline = 0
        self._peak = 0
        self._samples = 0
        self._error: Exception | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("peak memory monitor is already running")
        self._sample()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> PeakMemorySample:
        if self._thread is None:
            raise RuntimeError("peak memory monitor was not started")
        self._stop.set()
        self._thread.join()
        if self._error is None:
            self._sample()
        else:
            raise RuntimeError("peak memory polling failed") from self._error
        return PeakMemorySample(
            baseline_bytes=self._baseline,
            peak_bytes=self._peak,
            samples=self._samples,
            poll_interval_ms=self._poll_interval_s * 1000.0,
        )

    def _poll(self) -> None:
        while not self._stop.wait(self._poll_interval_s):
            try:
                self._sample()
            except Exception as error:  # noqa: BLE001 - propagate on the caller thread
                self._error = error
                self._stop.set()

    def _sample(self) -> None:
        value = int(self._query_bytes())
        if value < 0:
            raise ValueError("memory query returned a negative value")
        if self._samples == 0:
            self._baseline = value
        self._peak = max(self._peak, value)
        self._samples += 1


class NvmlProcessMemoryQuery:
    def __init__(self, visible_device: str, pid: int | None = None):
        import pynvml

        self._pynvml = pynvml
        self._pid = os.getpid() if pid is None else pid
        pynvml.nvmlInit()
        if visible_device.isdecimal():
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(int(visible_device))
        elif visible_device.startswith("GPU-"):
            self._handle = pynvml.nvmlDeviceGetHandleByUUID(visible_device)
        else:
            pynvml.nvmlShutdown()
            raise ValueError(
                "NVML measurement requires CUDA_VISIBLE_DEVICES to contain one "
                "physical index or GPU UUID"
            )
        self._closed = False

    def __call__(self) -> int:
        processes = self._pynvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
        for process in processes:
            if int(process.pid) == self._pid:
                return int(process.usedGpuMemory)
        raise RuntimeError(f"PID {self._pid} is not present in NVML compute processes")

    def close(self) -> None:
        if not self._closed:
            self._pynvml.nvmlShutdown()
            self._closed = True
