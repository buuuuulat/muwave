"""Reset the flashed board, save its UART output, and summarize a completed run."""

import argparse
import statistics
import time
from collections import defaultdict
from pathlib import Path


def capture(port, log, timeout):
    import serial  # noqa: PLC0415 -- only UART capture needs the optional board environment.

    timings = defaultdict(dict)
    model_count = trials = repeats = 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", buffering=1) as out, serial.Serial(port, 115200, timeout=1) as uart:
        uart.dtr = False
        uart.rts = True
        time.sleep(0.1)
        uart.reset_input_buffer()
        uart.rts = False
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = uart.readline().decode("utf-8", errors="replace").strip()
            if not line:
                continue
            print(line, file=out)
            if line.startswith("protocol,"):
                model_count, trials, repeats = map(int, line.split(",")[1:])
            elif line.startswith("timing,"):
                _, name, trial, repeat, micros, _ = line.split(",")
                timings[name][trial, int(repeat)] = int(micros) / 1000
            elif line.startswith("window,"):
                _, name, trial, repeat, micros, *_ = line.split(",")
                if int(repeat) >= 0:
                    timings[name][trial, int(repeat)] = int(micros) / 1000
                if len(timings[name]) % 25 == 0:
                    print(line, flush=True)
            else:
                print(line, flush=True)
            if line == "benchmark,FAIL":
                raise RuntimeError(f"Firmware verification failed. See {log}")
            if line == "benchmark,PASS":
                break
        else:
            raise TimeoutError(f"No completion marker. See {log}")
    if not model_count or len(timings) != model_count:
        raise ValueError(f"Missing protocol or model records. See {log}")
    for name, records in timings.items():
        values = records.values()
        if len(values) != trials * repeats:
            raise ValueError(f"Incomplete timings for {name}. See {log}")
        print(f"{name}: n={len(values)}, median={statistics.median(values):.3f} ms, "
              f"range={min(values):.3f}–{max(values):.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("log", type=Path)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    capture(args.port, args.log, args.timeout)
