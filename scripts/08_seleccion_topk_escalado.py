"""Select ANOVA-ranked features and apply leakage-safe scaling."""



import os
import csv
import json
import time
import hashlib
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

try:
    import psutil
except ImportError:
    psutil = None


ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ROOT / "04_particiones" / "07_particiones_5folds.npz"
OUT = ROOT / "05_seleccion_topk"
LOGS = ROOT / "09_logs"

REPRESENTATIONS = {
    "welch": (
        ROOT / "03_representaciones" / "01_welch_psd"
        / "03_welch_psd_2080.npz",
        "X_welch", 6168
    ),
    "wpt": (
        ROOT / "03_representaciones" / "02_wpt"
        / "04_wpt_2080.npz",
        "X_wpt", 768
    ),
    "wst": (
        ROOT / "03_representaciones" / "03_wavelet_scattering"
        / "05_wst_2080.npz",
        "X_wst", 3024
    ),
    "temporal": (
        ROOT / "03_representaciones" / "04_temporales"
        / "06_temporales_2080.npz",
        "X_temporal", 288
    )
}

REQUESTED_K = (512, 1024, 2048)
SCENARIOS = ("50", "60", "70")
FOLDS = range(1, 6)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def memory_mib():
    if psutil is None:
        return None
    return (
        psutil.Process(os.getpid()).memory_info().rss
        / 1024**2
    )


def write_json(path, content):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SCRIPT 08 - TOP-K AND STANDARD SCALER")
    print("=" * 70)

    require(PARTITIONS.is_file(), "Script 07 is missing.")

    with np.load(PARTITIONS, allow_pickle=False) as archive:
        partitions = {
            key: archive[key]
            for key in archive.files
        }

    
    for name, (path, _, _) in REPRESENTATIONS.items():
        require(path.is_file(), f"Missing {name}: {path}")

    for fold in FOLDS:
        prefix = f"fold_{fold:02d}"

        train = partitions[f"{prefix}_train_idx"]
        validation = partitions[f"{prefix}_val_idx"]
        test = partitions[f"{prefix}_test_idx"]

        require(
            len(train) == 1248
            and len(validation) == 416
            and len(test) == 416,
            f"Fold {fold}: incorrect sizes."
        )

        require(
            np.array_equal(
                np.sort(np.concatenate(
                    [train, validation, test]
                )),
                np.arange(2080)
            ),
            f"Fold {fold}: indices incorrectos."
        )

        for scenario in SCENARIOS:
            key = f"{prefix}_pct_{scenario}"
            labeled = partitions[f"{key}_labeled_idx"]
            unlabeled = partitions[f"{key}_unlabeled_idx"]
            labeled_y = partitions[f"{key}_labeled_y"]

            require(
                len(labeled_y) == len(labeled),
                f"{key}: incomplete labels."
            )

            require(
                set(labeled).isdisjoint(set(unlabeled))
                and set(labeled) | set(unlabeled) == set(train),
                f"{key}: particion incorrecta."
            )

            require(
                set(np.unique(labeled_y)) == set(range(5)),
                f"{key}: not all five classes are present."
            )

    
    
    planned = [
        OUT / (
            f"08_{name}_fold_{fold:02d}_"
            f"pct_{scenario}.npz"
        )
        for name in REPRESENTATIONS
        for fold in FOLDS
        for scenario in SCENARIOS
    ]

    existing = [path for path in planned if path.exists()]
    require(
        not existing,
        "Existing script 08 artifacts were found. "
        "Verificarlos antes de repetir:\n"
        + "\n".join(str(p) for p in existing[:10])
    )

    rows = []
    peak_observed_ram = memory_mib()

    
    for rep_name, (source, data_key, expected_features) in (
        REPRESENTATIONS.items()
    ):
        print("\n" + "-" * 70)
        print("Representacion:", rep_name)

        with np.load(source, allow_pickle=False) as data:
            required = {
                data_key, "group_ids", "window_id", "y_windows"
            }
            require(
                required.issubset(data.files),
                f"{rep_name}: metadatos incompletos."
            )

            X = data[data_key]
            groups = data["group_ids"]
            window_ids = data["window_id"]
            source_y = data["y_windows"]

        require(
            X.shape == (2080, expected_features),
            f"{rep_name}: forma incorrecta {X.shape}"
        )
        require(
            np.isfinite(X).all(),
            f"{rep_name}: contiene NaN o Inf."
        )
        require(
            np.array_equal(window_ids, np.arange(2080)),
            f"{rep_name}: orden de filas inesperado."
        )
        require(
            len(np.unique(groups)) == 65,
            f"{rep_name}: grupos incorrectos."
        )

        
        
        
        

        for fold in FOLDS:
            for scenario in SCENARIOS:
                t_config = time.perf_counter()

                prefix = f"fold_{fold:02d}_pct_{scenario}"
                labeled = partitions[f"{prefix}_labeled_idx"]
                unlabeled = partitions[f"{prefix}_unlabeled_idx"]
                labeled_y = partitions[f"{prefix}_labeled_y"]

                require(
                    np.array_equal(source_y[labeled], labeled_y),
                    f"{rep_name}/{prefix}: differing labels."
                )

                require(
                    len(set(groups[labeled])) * 32 == len(labeled),
                    f"{rep_name}/{prefix}: grupos incompletos."
                )

                X_labeled = X[labeled].astype(
                    np.float64, copy=False
                )

                
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    scores, pvalues = f_classif(
                        X_labeled,
                        labeled_y
                    )

                scores = np.nan_to_num(
                    scores,
                    nan=0.0,
                    posinf=np.finfo(np.float64).max,
                    neginf=0.0
                )

                scores = np.maximum(scores, 0.0)

                
                ranking = np.lexsort((
                    np.arange(expected_features),
                    -scores
                )).astype(np.int32)

                require(
                    np.array_equal(
                        np.sort(ranking),
                        np.arange(expected_features)
                    ),
                    "Incorrect ANOVA ranking."
                )

                
                scaler = StandardScaler(
                    with_mean=True,
                    with_std=True
                )
                scaler.fit(X_labeled)

                mean = np.asarray(scaler.mean_, dtype=np.float64)
                scale = np.asarray(scaler.scale_, dtype=np.float64)

                require(
                    np.isfinite(mean).all()
                    and np.isfinite(scale).all()
                    and np.all(scale > 0),
                    "Parametros de escalado invalidos."
                )

                effective_k = sorted(set(
                    min(k, expected_features)
                    for k in REQUESTED_K
                ))

                
                for k in effective_k:
                    selected = ranking[:k]

                    transformed = (
                        X_labeled[:8, selected] - mean[selected]
                    ) / scale[selected]

                    require(
                        transformed.shape == (8, k)
                        and np.isfinite(transformed).all(),
                        f"Transformacion invalida para K={k}."
                    )

                output = OUT / (
                    f"08_{rep_name}_fold_{fold:02d}_"
                    f"pct_{scenario}.npz"
                )
                temp = output.with_suffix(".tmp")

                try:
                    with open(temp, "wb") as f:
                        np.savez(
                            f,
                            feature_ranking=ranking,
                            anova_f_scores=scores,
                            scaler_mean=mean,
                            scaler_scale=scale,
                            available_k=np.asarray(
                                effective_k, dtype=np.int32
                            ),
                            labeled_idx=labeled,
                            unlabeled_idx=unlabeled,
                            labeled_y=labeled_y,
                            representation=np.asarray(rep_name),
                            fold=np.int32(fold),
                            scenario=np.asarray(scenario)
                        )

                    with np.load(temp, allow_pickle=False) as check:
                        require(
                            np.array_equal(
                                check["feature_ranking"], ranking
                            ),
                            "Ranking alterado al guardar."
                        )
                        require(
                            np.array_equal(
                                check["scaler_mean"], mean
                            ),
                            "Media alterada al guardar."
                        )
                        require(
                            np.array_equal(
                                check["scaler_scale"], scale
                            ),
                            "Escala alterada al guardar."
                        )

                    os.replace(temp, output)

                finally:
                    if temp.exists():
                        temp.unlink()

                duration = time.perf_counter() - t_config
                current_ram = memory_mib()

                if current_ram is not None:
                    peak_observed_ram = max(
                        peak_observed_ram or 0,
                        current_ram
                    )

                row = {
                    "representation": rep_name,
                    "fold": fold,
                    "scenario": scenario,
                    "original_features": expected_features,
                    "available_k": ",".join(
                        str(k) for k in effective_k
                    ),
                    "labeled_windows": len(labeled),
                    "unlabeled_windows": len(unlabeled),
                    "scaler_fit": "labeled_train_only",
                    "anova_fit": "labeled_train_only",
                    "seconds": round(duration, 4),
                    "output_file": output.name
                }
                rows.append(row)

                print(
                    f"Fold {fold} | {scenario}% | "
                    f"K={effective_k} | {duration:.2f} s",
                    flush=True
                )

        del X

    require(
        len(rows) == 4 * 5 * 3,
        f"Unexpected configuration count: {len(rows)}"
    )

    csv_path = OUT / "08_resumen_configuraciones.csv"

    with open(
        csv_path, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "script": "08_seleccion_topk_escalado.py",
        "source_partitions": str(PARTITIONS),
        "partitions_sha256": sha256_file(PARTITIONS),
        "n_external_folds": 5,
        "scenarios": list(SCENARIOS),
        "representations": list(REPRESENTATIONS),
        "requested_k": list(REQUESTED_K),
        "saved_preprocessing_configurations": len(rows),
        "feature_selection": "ANOVA F",
        "feature_selection_fit": "labeled_training_only",
        "scaler": "StandardScaler",
        "scaler_fit": "labeled_training_only",
        "test_data_used_for_fit": False,
        "validation_data_used_for_fit": False,
        "unlabeled_data_used_for_fit": False,
        "sklearn_version": sklearn.__version__,
        "execution_seconds": round(
            time.perf_counter() - started, 3
        ),
        "max_observed_process_rss_mib": (
            round(peak_observed_ram, 2)
            if peak_observed_ram is not None else None
        ),
        "memory_monitoring": "periodic_snapshots",
        "configuration_table": str(csv_path)
    }

    for path in [
        OUT / "08_reporte_preprocesamiento.json",
        LOGS / "08_preprocesamiento.json"
    ]:
        write_json(path, report)

    print("\n" + "=" * 70)
    print("TOP-K PREPROCESSING COMPLETED")
    print("=" * 70)
    print("Configuraciones guardadas:", len(rows))
    print("Folds:", 5)
    print("Escenarios:", list(SCENARIOS))
    print("Representaciones:", list(REPRESENTATIONS))
    print("Tiempo total (s):", report["execution_seconds"])
    print("RAM observada (MiB):",
          report["max_observed_process_rss_mib"])
    print("Results:", OUT)
    print("=" * 70)


if __name__ == "__main__":
    main()
