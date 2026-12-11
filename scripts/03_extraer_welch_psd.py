"""Extract Welch spectral features from vibration windows."""



import os
import json
import time
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.signal import welch

try:
    import psutil
except ImportError:
    psutil = None






ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "02_ventanas"
    / "02_dataset_ventanas_2080.npz"
)

OUT_DIR = ROOT / "03_representaciones" / "01_welch_psd"
LOG_DIR = ROOT / "09_logs"

OUTPUT = OUT_DIR / "03_welch_psd_2080.npz"
REPORT = OUT_DIR / "03_reporte_welch.json"

NPERSEG = 512
NOVERLAP = 256
NFFT = 512
EPSILON = 1e-12

BATCH_SIZE = 32

EXPECTED_WINDOWS = 2080
EXPECTED_SAMPLES = 3200
EXPECTED_CHANNELS = 24

N_FREQ = NFFT // 2 + 1
N_FEATURES = N_FREQ * EXPECTED_CHANNELS

EXPECTED_CLASS_COUNTS = {
    0: 1440,
    1: 160,
    2: 160,
    3: 160,
    4: 160,
}






def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def memory_mib():
    if psutil is None:
        return None

    return round(
        psutil.Process(os.getpid()).memory_info().rss
        / 1024**2,
        2
    )






def main():

    start = time.perf_counter()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SCRIPT 03 - EXTRACCION WELCH PSD")
    print("=" * 65)

    require(
        SOURCE.is_file(),
        f"Window dataset does not exist: {SOURCE}"
    )

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output file already exists:\n{OUTPUT}\n"
            "Existing results will not be overwritten."
        )

    require(NPERSEG <= EXPECTED_SAMPLES, "NPERSEG invalido")
    require(0 <= NOVERLAP < NPERSEG, "NOVERLAP invalido")
    require(NFFT >= NPERSEG, "NFFT invalido")

    
    
    

    print("Loading windows...")

    with np.load(SOURCE, allow_pickle=False) as data:

        required = {
            "X_windows",
            "y_windows",
            "group_ids",
            "window_id",
            "window_index",
            "start_sample",
            "end_sample",
            "experiment_id",
            "file_names",
            "fs_hz",
        }

        require(
            required.issubset(set(data.files)),
            f"Variables faltantes: {required - set(data.files)}"
        )

        X = data["X_windows"]
        y = data["y_windows"]
        groups = data["group_ids"]
        window_ids = data["window_id"]
        window_indices = data["window_index"]
        start_samples = data["start_sample"]
        end_samples = data["end_sample"]
        experiment_ids = data["experiment_id"]
        file_names = data["file_names"]
        fs = float(data["fs_hz"])

    require(
        X.shape == (
            EXPECTED_WINDOWS,
            EXPECTED_SAMPLES,
            EXPECTED_CHANNELS,
        ),
        f"Dimensiones invalidas: {X.shape}"
    )

    require(
        X.dtype == np.float32,
        f"Unexpected data type: {X.dtype}"
    )

    require(
        np.isfinite(X).all(),
        "Signals contain NaN or Inf."
    )

    require(
        np.isfinite(fs) and fs > 0,
        "Frecuencia de muestreo invalida."
    )

    require(
        all(
            len(array) == EXPECTED_WINDOWS
            for array in [
                y, groups, window_ids, window_indices,
                start_samples, end_samples,
            ]
        ),
        "Inconsistent window metadata."
    )

    require(
        len(np.unique(groups)) == 65,
        "Se esperaban 65 experimentos."
    )

    require(
        len(np.unique(window_ids)) == EXPECTED_WINDOWS,
        "Window identifiers are not unique."
    )

    require(
        np.array_equal(
            np.sort(np.unique(experiment_ids)),
            np.sort(np.unique(groups))
        ),
        "Original identifiers do not match."
    )

    require(
        len(file_names) == 65,
        "Se esperaban 65 nombres de experimentos."
    )

    counts = {
        int(k): int(v)
        for k, v in Counter(y.tolist()).items()
    }

    require(
        counts == EXPECTED_CLASS_COUNTS,
        f"Unexpected class distribution: {counts}"
    )

    print("[OK] Dataset verificado:", X.shape)
    print("[OK] Classes:", counts)
    print("[OK] Frecuencia de muestreo:", fs, "Hz")

    
    
    

    features = np.empty(
        (EXPECTED_WINDOWS, N_FEATURES),
        dtype=np.float32
    )

    frequencies = None
    max_rss_mib = memory_mib()

    print("\nExtrayendo PSD por lotes...")

    extraction_start = time.perf_counter()

    for i in range(0, EXPECTED_WINDOWS, BATCH_SIZE):

        end = min(i + BATCH_SIZE, EXPECTED_WINDOWS)
        batch = X[i:end]

        
        
        freq, psd = welch(
            batch,
            fs=fs,
            window="hann",
            nperseg=NPERSEG,
            noverlap=NOVERLAP,
            nfft=NFFT,
            detrend="constant",
            return_onesided=True,
            scaling="density",
            average="mean",
            axis=1,
        )

        
        require(
            psd.shape == (
                end - i,
                N_FREQ,
                EXPECTED_CHANNELS,
            ),
            f"Forma PSD inesperada: {psd.shape}"
        )

        require(
            np.isfinite(psd).all(),
            f"Valores PSD no finitos en lote {i}:{end}"
        )

        require(
            np.all(psd >= 0),
            f"PSD negativa en lote {i}:{end}"
        )

        if frequencies is None:
            frequencies = freq.copy()
        else:
            require(
                np.array_equal(frequencies, freq),
                "Frequency scale changed between batches."
            )

        
        log_psd = np.log10(
            psd.astype(np.float64) + EPSILON
        )

        require(
            np.isfinite(log_psd).all(),
            f"Log-PSD invalida en lote {i}:{end}"
        )

        
        
        features[i:end] = log_psd.reshape(
            end - i,
            N_FEATURES
        ).astype(np.float32)

        current_rss = memory_mib()

        if current_rss is not None:
            if max_rss_mib is None:
                max_rss_mib = current_rss
            else:
                max_rss_mib = max(max_rss_mib, current_rss)

        if end % 320 == 0 or end == EXPECTED_WINDOWS:
            print(
                f"Procesadas: {end}/{EXPECTED_WINDOWS}",
                flush=True
            )

    extraction_seconds = time.perf_counter() - extraction_start

    
    
    

    require(
        features.shape == (
            EXPECTED_WINDOWS,
            N_FEATURES
        ),
        "Incorrect final matrix dimensions."
    )

    require(
        np.isfinite(features).all(),
        "NaN or Inf detected in features."
    )

    require(
        frequencies.shape == (N_FREQ,),
        "Incorrect frequency vector."
    )

    require(
        np.all(np.diff(frequencies) > 0),
        "Frequencies are not strictly increasing."
    )

    require(
        np.isclose(frequencies[0], 0.0),
        "The first frequency is not zero."
    )

    require(
        np.isclose(frequencies[-1], fs / 2),
        "The last frequency does not correspond to Nyquist."
    )

    print("\n[OK] Extraccion validada")
    print("Caracteristicas:", features.shape)
    print("Frecuencias por canal:", N_FREQ)
    print("Caracteristicas por ventana:", N_FEATURES)

    
    
    

    temp = OUT_DIR / "03_welch_psd_2080.tmp"

    try:
        with open(temp, "wb") as f:
            np.savez(
                f,
                X_welch=features,
                frequencies_hz=frequencies,
                y_windows=y,
                group_ids=groups,
                window_id=window_ids,
                window_index=window_indices,
                start_sample=start_samples,
                end_sample=end_samples,
                experiment_id=experiment_ids,
                file_names=file_names,
                fs_hz=np.float64(fs),
                nperseg=np.int32(NPERSEG),
                noverlap=np.int32(NOVERLAP),
                nfft=np.int32(NFFT),
                epsilon=np.float64(EPSILON),
                feature_order=np.asarray(
                    "frequency_major_channel_minor"
                ),
                representation=np.asarray(
                    "log10_welch_psd_density"
                ),
            )

        with np.load(temp, allow_pickle=False) as check:

            require(
                check["X_welch"].shape == (
                    EXPECTED_WINDOWS,
                    N_FEATURES
                ),
                "Dimensiones incorrectas tras guardar."
            )

            require(
                np.array_equal(
                    check["X_welch"],
                    features
                ),
                "Features changed during saving."
            )

            require(
                np.array_equal(
                    check["y_windows"],
                    y
                ),
                "Labels changed during saving."
            )

            require(
                np.array_equal(
                    check["group_ids"],
                    groups
                ),
                "Groups changed during saving."
            )

        os.replace(temp, OUTPUT)

    finally:
        if temp.exists():
            temp.unlink()

    
    
    

    total_seconds = time.perf_counter() - start

    report = {
        "project": "IEEE Access - Semisupervised Rotor Imbalance",
        "script": "03_extraer_welch_psd.py",
        "representation": "Welch PSD log10",
        "source_path": str(SOURCE),
        "source_sha256": sha256_file(SOURCE),
        "output_path": str(OUTPUT),
        "output_sha256": sha256_file(OUTPUT),
        "source_shape": list(X.shape),
        "output_shape": list(features.shape),
        "output_dtype": str(features.dtype),
        "parameters": {
            "fs_hz": fs,
            "window": "hann",
            "nperseg": NPERSEG,
            "noverlap": NOVERLAP,
            "nfft": NFFT,
            "detrend": "constant",
            "scaling": "density",
            "average": "mean",
            "epsilon": EPSILON,
            "batch_size": BATCH_SIZE,
        },
        "frequency_bins_per_channel": N_FREQ,
        "number_of_channels": EXPECTED_CHANNELS,
        "features_per_window": N_FEATURES,
        "class_counts": counts,
        "unique_experiments": int(len(np.unique(groups))),
        "feature_min": float(features.min()),
        "feature_max": float(features.max()),
        "feature_mean": float(features.mean(dtype=np.float64)),
        "feature_std": float(features.std(dtype=np.float64)),
        "selection_applied": False,
        "standardization_applied": False,
        "data_split_applied": False,
        "extraction_seconds": round(extraction_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "peak_observed_process_rss_mib": max_rss_mib,
        "resource_monitoring": (
            "batch_snapshots_only"
            if psutil is not None else "unavailable"
        ),
        "output_size_mib": round(
            OUTPUT.stat().st_size / 1024**2, 2
        ),
    }

    for path in [
        REPORT,
        LOG_DIR / "03_welch_psd.json"
    ]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                report,
                f,
                indent=2,
                ensure_ascii=False
            )

    print("\n" + "=" * 65)
    print("WELCH PSD COMPLETED")
    print("=" * 65)
    print("Dataset:", features.shape)
    print("Classes:", counts)
    print("Experimentos:", len(np.unique(groups)))
    print("Tiempo extraccion (s):", report["extraction_seconds"])
    print("Tiempo total (s):", report["total_seconds"])
    print("File (MiB):", report["output_size_mib"])
    print("RAM observada (MiB):", max_rss_mib)
    print("Saved to:", OUTPUT)
    print("=" * 65)


if __name__ == "__main__":
    main()
