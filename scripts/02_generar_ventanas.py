"""Segment each acquisition into 32 non-overlapping windows."""



import os
import json
import time
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np

try:
    import psutil
except ImportError:
    psutil = None






ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "01_dataset_npz"
    / "01_dataset_original_65_experimentos.npz"
)

OUT_DIR = ROOT / "02_ventanas"
LOG_DIR = ROOT / "09_logs"

OUTPUT = OUT_DIR / "02_dataset_ventanas_2080.npz"
REPORT = OUT_DIR / "02_reporte_ventaneo.json"

WINDOW = 3200
HOP = 3200

N_EXPERIMENTS = 65
N_SAMPLES = 102400
N_CHANNELS = 24

N_WINDOWS_PER_EXPERIMENT = N_SAMPLES // WINDOW
EXPECTED_TOTAL = N_EXPERIMENTS * N_WINDOWS_PER_EXPERIMENT

EXPECTED_COUNTS = {
    0: 45,
    1: 5,
    2: 5,
    3: 5,
    4: 5
}






def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def resource_snapshot():
    if psutil is None:
        return None

    process = psutil.Process(os.getpid())

    return {
        "process_rss_mib": round(
            process.memory_info().rss / 1024**2, 2
        ),
        "system_ram_percent": psutil.virtual_memory().percent,
        "cpu_logical_count": psutil.cpu_count(logical=True)
    }


def assert_true(condition, message):
    if not condition:
        raise RuntimeError(message)






def main():

    start = time.perf_counter()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SCRIPT 02 - WINDOW SEGMENTATION")
    print("=" * 65)

    assert_true(
        SOURCE.is_file(),
        f"Input NPZ does not exist: {SOURCE}"
    )

    assert_true(
        HOP == WINDOW,
        "This script requires non-overlapping windows."
    )

    assert_true(
        N_SAMPLES % WINDOW == 0,
        "The length is not divisible by WINDOW."
    )

    if OUTPUT.exists():
        raise FileExistsError(
            f"The file already exists:\n{OUTPUT}\n"
            "Existing output will not be overwritten automatically."
        )

    print("Loading original dataset...")

    with np.load(SOURCE, allow_pickle=False) as data:

        required = {
            "X_original",
            "labels_multiclass",
            "experiment_id",
            "file_names",
            "fs_hz"
        }

        assert_true(
            required.issubset(set(data.files)),
            f"Missing variables: {required - set(data.files)}"
        )

        X = data["X_original"]
        y = data["labels_multiclass"]
        ids = data["experiment_id"]
        file_names = data["file_names"]
        fs = float(data["fs_hz"])

    
    
    

    assert_true(
        X.shape == (
            N_EXPERIMENTS,
            N_SAMPLES,
            N_CHANNELS
        ),
        f"Dimensiones inesperadas: {X.shape}"
    )

    assert_true(
        X.dtype == np.float32,
        f"Tipo inesperado: {X.dtype}"
    )

    assert_true(
        y.shape == (N_EXPERIMENTS,),
        "Incorrect label dimensions."
    )

    assert_true(
        ids.shape == (N_EXPERIMENTS,),
        "Incorrect ID dimensions."
    )

    assert_true(
        len(np.unique(ids)) == N_EXPERIMENTS,
        "Acquisition IDs are not unique."
    )

    assert_true(
        len(file_names) == N_EXPERIMENTS,
        "Cantidad incorrecta de nombres."
    )

    assert_true(
        np.isfinite(X).all(),
        "The dataset contains NaN or Inf."
    )

    counts = {
        int(k): int(v)
        for k, v in Counter(y.tolist()).items()
    }

    assert_true(
        counts == EXPECTED_COUNTS,
        f"Incorrect class distribution: {counts}"
    )

    assert_true(
        np.isfinite(fs) and fs > 0,
        "Frecuencia de muestreo invalida."
    )

    print("[OK] Dataset original validado")
    print("Dimensiones:", X.shape)
    print("Classes:", counts)

    
    
    

    
    

    X_windows = X.reshape(
        N_EXPERIMENTS,
        N_WINDOWS_PER_EXPERIMENT,
        WINDOW,
        N_CHANNELS
    ).reshape(
        EXPECTED_TOTAL,
        WINDOW,
        N_CHANNELS
    )

    
    y_windows = np.repeat(
        y,
        N_WINDOWS_PER_EXPERIMENT
    ).astype(np.int8)

    
    group_ids = np.repeat(
        ids,
        N_WINDOWS_PER_EXPERIMENT
    ).astype(np.int32)

    
    window_index = np.tile(
        np.arange(
            N_WINDOWS_PER_EXPERIMENT,
            dtype=np.int16
        ),
        N_EXPERIMENTS
    )

    
    start_sample = window_index.astype(np.int32) * HOP
    end_sample = start_sample + WINDOW

    
    window_id = np.arange(
        EXPECTED_TOTAL,
        dtype=np.int32
    )

    
    
    

    assert_true(
        X_windows.shape == (
            EXPECTED_TOTAL,
            WINDOW,
            N_CHANNELS
        ),
        "Incorrect window dimensions."
    )

    assert_true(
        len(y_windows) == EXPECTED_TOTAL,
        "Incorrect number of labels."
    )

    assert_true(
        len(np.unique(group_ids)) == N_EXPERIMENTS,
        "Acquisition identifiers were lost."
    )

    assert_true(
        len(np.unique(window_id)) == EXPECTED_TOTAL,
        "Duplicate window IDs detected."
    )

    assert_true(
        np.array_equal(
            X_windows.reshape(X.shape),
            X
        ),
        "Segmentation changed the original samples."
    )

    assert_true(
        np.array_equal(
            y_windows.reshape(
                N_EXPERIMENTS,
                N_WINDOWS_PER_EXPERIMENT
            )[:, 0],
            y
        ),
        "Labels do not match the acquisitions."
    )

    assert_true(
        np.all(
            end_sample.reshape(
                N_EXPERIMENTS,
                N_WINDOWS_PER_EXPERIMENT
            )[:, -1] == N_SAMPLES
        ),
        "Not all original samples are covered."
    )

    window_counts = {
        int(k): int(v)
        for k, v in Counter(y_windows.tolist()).items()
    }

    expected_window_counts = {
        k: v * N_WINDOWS_PER_EXPERIMENT
        for k, v in EXPECTED_COUNTS.items()
    }

    assert_true(
        window_counts == expected_window_counts,
        "Incorrect window distribution."
    )

    print("[OK] Window integrity verified")
    print("Total windows:", EXPECTED_TOTAL)
    print("Distribucion:", window_counts)

    
    
    

    temp = OUT_DIR / "02_dataset_ventanas_2080.tmp"

    try:
        with open(temp, "wb") as f:
            np.savez(
                f,
                X_windows=X_windows,
                y_windows=y_windows,
                group_ids=group_ids,
                window_id=window_id,
                window_index=window_index,
                start_sample=start_sample,
                end_sample=end_sample,
                experiment_id=ids,
                file_names=file_names,
                fs_hz=np.float64(fs),
                window_length=np.int32(WINDOW),
                hop_length=np.int32(HOP),
                class_names=np.asarray([
                    "Healthy",
                    "Fault1",
                    "Fault2",
                    "Fault3",
                    "Fault4"
                ])
            )

        
        with np.load(temp, allow_pickle=False) as check:

            assert_true(
                check["X_windows"].shape == (
                    EXPECTED_TOTAL,
                    WINDOW,
                    N_CHANNELS
                ),
                "Saved NPZ has incorrect dimensions."
            )

            assert_true(
                np.array_equal(
                    check["group_ids"], group_ids
                ),
                "IDs do not match after saving."
            )

            assert_true(
                np.array_equal(
                    check["y_windows"], y_windows
                ),
                "Labels do not match after saving."
            )

            
            assert_true(
                np.array_equal(
                    check["X_windows"], X_windows
                ),
                "Signals changed during saving."
            )

        os.replace(temp, OUTPUT)

    finally:
        if temp.exists():
            temp.unlink()

    
    
    

    duration = time.perf_counter() - start

    report = {
        "project": "IEEE Access - Semisupervised Rotor Imbalance",
        "script": "02_generar_ventanas.py",
        "input_path": str(SOURCE),
        "input_sha256": sha256_file(SOURCE),
        "output_path": str(OUTPUT),
        "output_sha256": sha256_file(OUTPUT),
        "input_shape": list(X.shape),
        "output_shape": list(X_windows.shape),
        "dtype": str(X_windows.dtype),
        "sampling_frequency_hz_approx": fs,
        "window_length_samples": WINDOW,
        "hop_length_samples": HOP,
        "overlap_samples": WINDOW - HOP,
        "windows_per_experiment": N_WINDOWS_PER_EXPERIMENT,
        "total_windows": EXPECTED_TOTAL,
        "class_distribution": window_counts,
        "unique_experiments": int(
            len(np.unique(group_ids))
        ),
        "normalization_applied": False,
        "filtering_applied": False,
        "dataset_split_applied": False,
        "signal_integrity_verified": True,
        "duration_seconds": round(duration, 3),
        "output_size_mib": round(
            OUTPUT.stat().st_size / 1024**2, 2
        ),
        "resource_snapshot": resource_snapshot()
    }

    for destination in [
        REPORT,
        LOG_DIR / "02_ventaneo.json"
    ]:
        with open(
            destination,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                report,
                f,
                indent=2,
                ensure_ascii=False
            )

    print("\n" + "=" * 65)
    print("VENTANEO COMPLETADO")
    print("=" * 65)
    print("Dataset:", X_windows.shape)
    print("Classes:", window_counts)
    print("Experimentos:", len(np.unique(group_ids)))
    print("Duracion por ventana (s):", round(WINDOW / fs, 4))
    print("Tamano NPZ (MiB):", report["output_size_mib"])
    print("Tiempo (s):", report["duration_seconds"])
    print("File:", OUTPUT)
    print("=" * 65)


if __name__ == "__main__":
    main()
