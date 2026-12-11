"""Consolidate original experimental acquisitions into NPZ."""



import os
import re
import csv
import json
import time
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "01_dataset_npz"
LOGS = ROOT / "09_logs"

SHAPE = (102400, 24)
FS = 1706.66

FOLDERS = [
    "01_dataset_npz",
    "02_ventanas",
    "03_representaciones/01_welch_psd",
    "03_representaciones/02_wpt",
    "03_representaciones/03_wavelet_scattering",
    "03_representaciones/04_temporales",
    "04_particiones",
    "05_seleccion_topk",
    "06_reductores/01_parametric_umap",
    "06_reductores/02_parametric_tsne",
    "06_reductores/03_vae",
    "06_reductores/04_siamese_ssl",
    "07_clasificacion",
    "08_resultados",
    "09_logs",
    "10_scripts",
]

HEALTHY = [
    f"Data_{group}{i}.mat"
    for group in "ABCD"
    for i in range(10)
] + [f"Data_E{i}.mat" for i in range(5)]

FAULT = [
    f"Fallo{level}_{i}.mat"
    for level in range(1, 5)
    for i in range(1, 6)
]

NAMES = HEALTHY + FAULT
OUTPUT = OUT / "01_dataset_original_65_experimentos.npz"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_mat(path):
    """Read a MATLAB matrix without relying on whosmat()."""

    try:
        
        content = loadmat(
            str(path),
            verify_compressed_data_integrity=True
        )
        arrays = {
            name: value
            for name, value in content.items()
            if not name.startswith("__")
            and isinstance(value, np.ndarray)
            and value.shape == SHAPE
            and np.issubdtype(value.dtype, np.number)
            and not np.iscomplexobj(value)
        }
        method = "scipy.loadmat"

    except Exception as scipy_error:
        
        try:
            import h5py

            if not h5py.is_hdf5(str(path)):
                raise RuntimeError(
                    "The file is not HDF5 and SciPy could not read it."
                ) from scipy_error

            arrays = {}

            with h5py.File(path, "r") as f:
                def visit(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        if obj.shape in (SHAPE, SHAPE[::-1]):
                            if np.issubdtype(obj.dtype, np.number):
                                if obj.shape == SHAPE[::-1]:
                                    arrays[name] = obj[()].T
                                else:
                                    arrays[name] = obj[()]

                f.visititems(visit)

            method = "h5py"

        except Exception as alternative_error:
            raise RuntimeError(
                f"Unable to read file:\n{path}\n"
                f"SciPy error: {scipy_error}\n"
                f"Alternative error: {alternative_error}"
            ) from alternative_error

    if len(arrays) != 1:
        raise ValueError(
            f"{path.name}: se esperaba una sola matriz {SHAPE}. "
            f"Candidatas: {list(arrays.keys())}"
        )

    variable, raw = next(iter(arrays.items()))

    if raw.shape != SHAPE:
        raise ValueError(f"Dimensiones invalidas: {path.name}")

    if not np.isfinite(raw).all():
        raise ValueError(f"NaN o Inf: {path.name}")

    original_dtype = str(raw.dtype)
    converted = raw.astype(np.float32)

    if not np.isfinite(converted).all():
        raise ValueError(f"Conversion float32 invalida: {path.name}")

    error = float(np.max(np.abs(raw - converted)))

    return converted, variable, original_dtype, error, method


def main():
    start = time.perf_counter()

    print("=" * 65)
    print("SCRIPT 01 - DATASET ORIGINAL IEEE ACCESS")
    print("=" * 65)

    for folder in FOLDERS:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    print("[OK] Carpetas creadas/verificadas")

    if not DATA.exists():
        raise FileNotFoundError(DATA)

    found = {}

    for path in DATA.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".mat":
            found.setdefault(path.name, []).append(path)

    missing = [name for name in NAMES if name not in found]
    duplicates = {
        name: found[name]
        for name in NAMES
        if len(found.get(name, [])) > 1
    }

    print(f"Archivos encontrados: {65 - len(missing)}/65")

    if missing:
        print("FALTANTES:", missing)

    if duplicates:
        print("DUPLICADOS:", duplicates)

    if missing or duplicates:
        raise RuntimeError(
            "An incomplete or duplicate dataset will not be consolidated."
        )

    if OUTPUT.exists():
        raise FileExistsError(
            f"NPZ already exists: {OUTPUT}\n"
            "Se evita sobrescribirlo automaticamente."
        )

    X = np.empty((65, *SHAPE), dtype=np.float32)
    y = np.array(
        [0] * 45 + [
            level
            for level in range(1, 5)
            for _ in range(5)
        ],
        dtype=np.int8
    )

    inventory = []
    maximum_error = 0.0

    for i, name in enumerate(NAMES):
        path = found[name][0]

        
        print(
            f"[{i+1:02d}/65] Leyendo: "
            f"{path.relative_to(DATA)}",
            flush=True
        )

        signal, variable, dtype, error, method = read_mat(path)
        X[i] = signal
        maximum_error = max(maximum_error, error)

        inventory.append({
            "experiment_id": i,
            "file_name": name,
            "source_path": str(path.relative_to(DATA)),
            "class_id": int(y[i]),
            "variable": variable,
            "original_dtype": dtype,
            "reader": method,
            "source_sha256": sha256(path),
            "float32_max_abs_error": error
        })

    temp = OUT / "01_dataset_original_65_experimentos.tmp"

    try:
        with open(temp, "wb") as f:
            np.savez(
                f,
                X_original=X,
                labels_multiclass=y,
                experiment_id=np.arange(65, dtype=np.int32),
                file_names=np.array(NAMES),
                class_names=np.array([
                    "Healthy", "Fault1", "Fault2",
                    "Fault3", "Fault4"
                ]),
                fs_hz=np.float64(FS)
            )

        with np.load(temp, allow_pickle=False) as archive:
            assert archive["X_original"].shape == (65, 102400, 24)
            assert np.array_equal(archive["labels_multiclass"], y)
            assert np.isfinite(archive["X_original"]).all()

        os.replace(temp, OUTPUT)

    finally:
        if temp.exists():
            temp.unlink()

    inventory_path = OUT / "01_inventario_originales.csv"

    with open(
        inventory_path, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(inventory[0].keys())
        )
        writer.writeheader()
        writer.writerows(inventory)

    report = {
        "dataset_shape": list(X.shape),
        "dtype": str(X.dtype),
        "class_counts": {
            str(k): v
            for k, v in Counter(y.tolist()).items()
        },
        "sampling_frequency_hz_approx": FS,
        "max_float32_error": maximum_error,
        "normalization": False,
        "windowing": False,
        "execution_seconds": round(
            time.perf_counter() - start, 2
        ),
        "output_size_MiB": round(
            OUTPUT.stat().st_size / 1024**2, 2
        ),
        "output_sha256": sha256(OUTPUT),
        "output_path": str(OUTPUT)
    }

    for destination in [
        OUT / "01_reporte_consolidacion.json",
        LOGS / "01_consolidacion.json"
    ]:
        with open(destination, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("CONSOLIDACION COMPLETADA")
    print("=" * 65)
    print("Dataset:", X.shape)
    print("Classes:", report["class_counts"])
    print("Tamano:", report["output_size_MiB"], "MiB")
    print("Tiempo:", report["execution_seconds"], "s")
    print("File:", OUTPUT)
    print("=" * 65)


if __name__ == "__main__":
    main()
