"""Run two independent RGB trainers and forward their output to Jupyter."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import torch

from . import data
from .train import config, normalization, setup, train

METHODS = ("fcn", "unet")


def worker(name, root, run, mode):
    smoke = mode == "smoke"
    if not torch.cuda.is_available() and not smoke:
        raise RuntimeError(f"{name} cannot access its assigned GPU")
    cfg = dict(config(smoke), rgb=True)
    stats = json.loads((Path(run) / mode / "rgb_stats.json").read_text())
    train(name, data.manifest(root), cfg, run, stats)


def stream(process, name, path):
    with path.open("a", encoding="utf-8") as log:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(f"[{name}] {line}", end="", flush=True)


def parallel(root, run, smoke=False):
    mode = "smoke" if smoke else "full"
    gpu = torch.cuda.device_count() >= 2
    if not gpu and not smoke:
        raise RuntimeError("Select GPU T4 x2 in Kaggle and restart the session.")
    devices = (
        os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",") if gpu else ["", ""]
    )
    cfg = dict(config(smoke), rgb=True)
    sets = data.usable(data.manifest(root))
    # Initialize the shared manifest before either worker can read it.
    out = setup("fcn", sets, cfg, run)[0].parent
    stats_file = out / "rgb_stats.json"
    if not stats_file.exists():
        pairs = sets["train"][:2] if smoke else sets["train"]
        stats = normalization("rgb", pairs, cfg, out)
        temp = stats_file.with_suffix(".tmp")
        temp.write_text(json.dumps(stats))
        temp.replace(stats_file)
    print("RGB mean and std", stats_file.read_text(), flush=True)
    processes, readers = {}, []
    try:
        for name, device in zip(METHODS, devices[:2], strict=True):
            print(name, "GPU " + device if gpu else "CPU smoke", flush=True)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=device,
                OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
            )
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "vessels.rgb",
                name,
                str(root),
                str(run),
                mode,
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            processes[name] = proc
            reader = Thread(target=stream, args=(proc, name, out / f"{name}.log"))
            reader.start()
            readers.append(reader)
        while True:
            states = {name: p.poll() for name, p in processes.items()}
            for name, code in states.items():
                if code:
                    raise RuntimeError(
                        f"{name} exited with code {code}. See {out / (name + '.log')}"
                    )
            if None not in states.values():
                return cfg
            time.sleep(1)
    finally:
        for p in processes.values():
            if p.poll() is None:
                p.terminate()
            p.wait()
        for reader in readers:
            reader.join()
        for p in processes.values():
            p.stdout.close()


if __name__ == "__main__":
    worker(*sys.argv[1:])
