"""Launch from the project root. Only the explicit --full command schedules the matrix."""

import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import modal

app = modal.App("retinal-skip-study")
volume = modal.Volume.from_name("retinal-skip-study-v1", create_if_missing=True)
ROOT = Path("/study")
MOUNTS = {str(ROOT): volume}
DATA = ROOT / "datasets"
MAX_CONTAINERS = int(os.environ.get("RETINAL_MAX_CONTAINERS", "8"))
if MAX_CONTAINERS < 1:
    raise ValueError("RETINAL_MAX_CONTAINERS must be positive")
BASE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libarchive-tools", "libglib2.0-0")
    .pip_install(
        "numpy==1.26.4",
        "opencv-python-headless==4.9.0.80",
        "scipy==1.15.3",
        "scikit-image==0.25.2",
        "pillow==11.3.0",
        "requests==2.32.5",
        "pyyaml==6.0.3",
        "matplotlib==3.8.4",
    )
)


def sources(base):
    return (
        base.add_local_python_source("vessels")
        .add_local_file("configs/fives.yaml", "/root/configs/fives.yaml")
        .add_local_file("splits/fives.csv", "/root/splits/fives.csv")
    )


cpu = sources(BASE)
torch_base = BASE.pip_install("torch==2.8.0")
gpu_image = sources(torch_base)


def configure_gpu():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU")
    gpu = torch.cuda.get_device_name(0)
    print("Assigned GPU:", gpu, flush=True)
    tf32 = torch.cuda.get_device_capability(0)[0] >= 8
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cudnn.benchmark = True
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    torch.set_autocast_dtype("cuda", dtype)
    torch.set_num_threads(2)
    print("TF32:", tf32, "AMP:", dtype, flush=True)
    return gpu


@app.function(image=cpu, volumes=MOUNTS, cpu=4, memory=8192, timeout=7200, retries=1)
def prepare_inputs():
    from vessels.study_data import prepare

    ready = DATA / "reference.json"
    if ready.exists():
        return json.loads(ready.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        ref = prepare(folder, DATA / "drive.zip", DATA / "hrf.zip")
        shutil.copyfile(folder / "fives.zip", DATA / "fives.zip")
        shutil.copyfile(folder / "reference.json", ready)
        volume.commit()
        return ref


def upload_inputs(drive_dir):
    import hashlib

    import requests

    from vessels.study_data import pack_drive

    cache = Path("data/external")
    cache.mkdir(parents=True, exist_ok=True)
    drive, hrf = cache / "drive.zip", cache / "hrf.zip"
    existing = {p.path.lstrip("/") for p in volume.listdir("/", recursive=True)}
    if "datasets/reference.json" in existing:
        return
    if "datasets/drive.zip" not in existing and not drive.exists():
        if not drive_dir:
            raise ValueError(
                "Supply --drive-dir pointing to the DRIVE directory containing training/"
            )
        pack_drive(Path(drive_dir), drive)
    if "datasets/hrf.zip" not in existing:
        if not hrf.exists():
            url = "https://www5.cs.fau.de/fileadmin/research/datasets/fundus-images/all.zip"
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            hrf.write_bytes(response.content)
        if (
            hashlib.sha256(hrf.read_bytes()).hexdigest()
            != "a914d02cda161b7f33f25d0397c276d50e9a6cbc705e9b364a54f0adafed57e4"
        ):
            raise ValueError("Unexpected HRF archive")
    with volume.batch_upload() as batch:
        for path in (drive, hrf):
            if f"datasets/{path.name}" not in existing:
                batch.put_file(path, f"/datasets/{path.name}")


def run_root(smoke):
    return ROOT / "experiments" / ("smoke" if smoke else "full")


def extract_once(dataset):
    work = Path("/tmp/retinal")
    dest = work / dataset
    if not dest.exists():
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            with ZipFile(DATA / f"{dataset}.zip") as archive:
                archive.extractall(tmp)
            Path(tmp).rename(dest)
    return work


@app.function(
    image=gpu_image,
    volumes=MOUNTS,
    gpu=["L4", "A10"],
    cpu=4.0,
    memory=16384,
    max_containers=MAX_CONTAINERS,
    scaledown_window=2,
    timeout=86400,
    retries=1,
)
def worker(job, smoke, match, first_seed_only=False):
    import time

    import torch

    gpu = configure_gpu()

    from vessels.study import execute, job_id

    volume.reload()
    start = time.monotonic()
    stage = "training" if match is None else "evaluation"
    checkpoint_root = run_root(smoke) / job_id(job)
    output = checkpoint_root
    if first_seed_only and match is not None:
        output = checkpoint_root / "seed42-evaluation"
        output.mkdir(exist_ok=True)
    marker = output / f"{stage}.json"
    print(stage, job_id(job), flush=True)
    if marker.exists():
        print("Already completed", flush=True)
        return json.loads(marker.read_text())
    ref = json.loads((DATA / "reference.json").read_text())
    work = extract_once("fives")
    if match is not None:
        for ds in ("hrf", "drive"):
            extract_once(ds)
    result = execute(
        job, smoke, work, output, ref, match, checkpoint_root=checkpoint_root
    )
    result.update(
        seconds=time.monotonic() - start,
        gpu=gpu,
        dtype=str(torch.get_autocast_dtype("cuda")),
        job=job_id(job),
    )
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(marker)
    volume.commit()
    print(
        "Completed",
        stage,
        result["job"],
        result["gpu"],
        result["dtype"],
        result["seconds"],
        flush=True,
    )
    return result


@app.function(image=gpu_image, volumes=MOUNTS, timeout=86400, retries=1)
def coordinate(smoke, first_seed_only=False):
    from vessels.study import job_id, jobs, match_precision

    volume.reload()
    if not (DATA / "reference.json").exists():
        raise RuntimeError("Run --prepare-data first")
    tasks = jobs(smoke, first_seed_only)
    print("Selected runs:", [job_id(t) for t in tasks], flush=True)

    def stage(name, matches):
        volume.reload()
        todo = []
        completed = {}
        for job, match in zip(tasks, matches, strict=True):
            directory = run_root(smoke) / job_id(job)
            if first_seed_only and match is not None:
                directory /= "seed42-evaluation"
            path = directory / f"{name}.json"
            if path.exists():
                completed[job_id(job)] = json.loads(path.read_text())
            else:
                todo.append((job, smoke, match, first_seed_only))
        print(name, len(todo), "pending,", len(completed), "skipped", flush=True)
        if todo:
            for row in worker.starmap(todo, order_outputs=False):
                completed[row["job"]] = row
        return [completed[job_id(t)] for t in tasks]

    trained = stage("training", [None] * len(tasks))
    stage("evaluation", match_precision(trained))


def collect(smoke, first_seed_only=False):
    from vessels.analysis import summarize
    from vessels.study import job_id, jobs

    dest = Path("outputs") / (
        "seed42" if first_seed_only else "smoke" if smoke else "full"
    )
    dest.mkdir(parents=True, exist_ok=True)
    root = PurePosixPath(run_root(smoke).relative_to(ROOT).as_posix())
    paths = {p.path.lstrip("/") for p in volume.listdir(str(root), recursive=True)}

    def fetch(remote, target):
        with target.open("wb") as stream:
            volume.read_file_into_fileobj(str(remote), stream)

    fetch("datasets/reference.json", dest / "reference.json")
    for job in jobs(smoke, first_seed_only):
        key = job_id(job)
        evaluation = root / key
        if first_seed_only:
            evaluation /= "seed42-evaluation"
        if str(evaluation / "evaluation.json") not in paths:
            raise RuntimeError(f"Incomplete evaluation: {key}")
        out = dest / key
        out.mkdir(parents=True, exist_ok=True)
        fetch(root / key / "training.json", out / "training.json")
        for file in ("scores.csv", "examples.zip", "evaluation.json"):
            fetch(evaluation / file, out / file)
    summarize(dest, smoke, first_seed_only)


@app.function(
    image=sources(torch_base.pip_install("nvidia-ml-py")),
    volumes=MOUNTS,
    gpu="A10",
    cpu=4.0,
    memory=16384,
    max_containers=1,
    scaledown_window=2,
    timeout=3600,
    retries=1,
)
def benchmark_run(run_id, batch_size):
    import time

    import torch

    from vessels import data, train
    from vessels.profiling import Monitor

    volume.reload()
    folder = ROOT / "benchmarks" / run_id
    marker = folder / "metrics.json"
    if marker.exists():
        return json.loads(marker.read_text())
    start = time.perf_counter()
    gpu = configure_gpu()
    work = extract_once("fives")
    sets = data.manifest(work / "fives")
    cfg = dict(train.config(), rgb=True, epochs=2)
    if batch_size is not None:
        cfg["batch"] = batch_size
    print("Benchmark batch", cfg["batch"], "LR", cfg["lr"], flush=True)
    report = {
        "gpu": gpu,
        "config": cfg,
        "model": "unet",
        "run_id": run_id,
        "setup_seconds": time.perf_counter() - start,
        "epochs": [],
        "capacity_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
    }
    # A retry starts the timed pair afresh so both epochs use a single container.
    with tempfile.TemporaryDirectory() as tmp, Monitor() as monitor:
        report["monitor"] = monitor
        train.train("unet", sets, cfg, tmp, accelerated=True, profile=report)
        del report["monitor"]
        folder.mkdir(exist_ok=True, parents=True)
        shutil.copytree(Path(tmp) / "full", folder / "full", dirs_exist_ok=True)
    report["total_seconds"] = time.perf_counter() - start
    tmp_file = marker.with_suffix(".tmp")
    tmp_file.write_text(json.dumps(report, allow_nan=False))
    tmp_file.replace(marker)
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    prepare_data: bool = False,
    drive_dir: str = "",
    smoke_test: bool = False,
    full: bool = False,
    summary_only: bool = False,
    benchmark: bool = False,
    benchmark_batch: int | None = None,
    first_seed_only: bool = False,
):
    if first_seed_only and not (full or summary_only):
        raise ValueError("--first-seed-only requires --full or --summary-only")
    if benchmark_batch is not None and (not benchmark or benchmark_batch < 1):
        raise ValueError(
            "--benchmark-batch requires --benchmark and a positive integer"
        )
    if sum((prepare_data, smoke_test, full, summary_only, benchmark)) != 1:
        raise ValueError(
            "Choose exactly one: --prepare-data, --smoke-test, --full, --summary-only, --benchmark"
        )
    if benchmark:
        from uuid import uuid4

        report = benchmark_run.remote(uuid4().hex, benchmark_batch)
        dest = Path("outputs/benchmarks") / report["run_id"]
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "metrics.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    if prepare_data:
        upload_inputs(drive_dir)
        print(prepare_inputs.remote())
        return
    if not summary_only:
        coordinate.remote(smoke_test, first_seed_only)
    collect(smoke_test, first_seed_only)
