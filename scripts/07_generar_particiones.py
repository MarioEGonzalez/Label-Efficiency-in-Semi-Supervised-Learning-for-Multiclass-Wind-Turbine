"""Generate acquisition-grouped data partitions."""



import os
import csv
import json
import time
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedKFold
import sklearn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "02_ventanas" / "02_dataset_ventanas_2080.npz"
OUT = ROOT / "04_particiones"
LOGS = ROOT / "09_logs"

OUTPUT = OUT / "07_particiones_5folds.npz"
MANIFEST = OUT / "07_manifiesto_particiones.json"
CSV_PATH = OUT / "07_asignaciones_experimentos.csv"

SEED = 20261109
N_FOLDS = 5
SCENARIOS = {
    "50": 0.50,
    "60": 0.60,
    "70": 0.70,
}

EXPECTED_COUNTS = {0: 45, 1: 5, 2: 5, 3: 5, 4: 5}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def class_counts(labels):
    return {
        str(c): int(np.sum(labels == c))
        for c in range(5)
    }


def select_nested_labeled(train_ids, id_to_label, seed):
    """
    Construye una unica secuencia estratificada de adquisiciones.
    Los escenarios de menor porcentaje son prefijos de la misma.
    """
    rng = np.random.default_rng(seed)

    pools = {
        c: rng.permutation([
            int(g) for g in train_ids
            if id_to_label[int(g)] == c
        ]).tolist()
        for c in range(5)
    }

    proportions = {
        c: len(pools[c]) / len(train_ids)
        for c in range(5)
    }

    selected_counts = {c: 0 for c in range(5)}
    sequence = []

    
    
    for step in range(len(train_ids)):
        choices = [
            c for c in range(5)
            if selected_counts[c] < len(pools[c])
        ]

        
        chosen = max(
            choices,
            key=lambda c: (
                (step + 1) * proportions[c] - selected_counts[c],
                -c,
            )
        )

        sequence.append(pools[chosen][selected_counts[chosen]])
        selected_counts[chosen] += 1

    require(
        len(sequence) == len(train_ids)
        and len(set(sequence)) == len(train_ids),
        "Seleccion etiquetada incompleta."
    )

    result = {}

    for name, fraction in SCENARIOS.items():
        n_labeled = int(np.floor(len(train_ids) * fraction + 0.5))

        labeled = np.asarray(sequence[:n_labeled], dtype=np.int32)
        unlabeled = np.asarray(sequence[n_labeled:], dtype=np.int32)

        labeled_classes = {
            id_to_label[int(g)] for g in labeled
        }

        require(
            labeled_classes == set(range(5)),
            f"Scenario {name}: labeled classes are missing."
        )

        result[name] = (labeled, unlabeled)

    require(
        set(result["50"][0]).issubset(set(result["60"][0]))
        and set(result["60"][0]).issubset(set(result["70"][0])),
        "Scenarios are not nested."
    )

    return result


def main():
    started = time.perf_counter()

    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SCRIPT 07 - ACQUISITION PARTITIONS")
    print("=" * 70)

    require(SOURCE.is_file(), f"Does not exist: {SOURCE}")

    for target in (OUTPUT, MANIFEST, CSV_PATH):
        require(
            not target.exists(),
            f"A validated result already exists: {target}"
        )

    
    with np.load(SOURCE, allow_pickle=False) as data:
        groups = data["group_ids"].astype(np.int32)
        labels = data["y_windows"].astype(np.int8)
        window_ids = data["window_id"]
        experiment_ids = data["experiment_id"].astype(np.int32)
        filenames = data["file_names"]

        signal_shape = data["X_windows"].shape

    require(signal_shape == (2080, 3200, 24),
            f"Dimensiones inesperadas: {signal_shape}")
    require(len(groups) == 2080 and len(labels) == 2080,
            "Metadatos incompletos.")
    require(len(np.unique(window_ids)) == 2080,
            "IDs de ventana repetidos.")
    require(len(experiment_ids) == 65,
            "Cantidad incorrecta de experimentos.")
    require(len(np.unique(experiment_ids)) == 65,
            "IDs de experimentos repetidos.")
    require(len(filenames) == 65,
            "Cantidad incorrecta de nombres.")

    id_to_label = {}
    id_to_name = {}

    for i, exp_id in enumerate(experiment_ids):
        exp_id = int(exp_id)
        mask = groups == exp_id

        require(
            int(np.sum(mask)) == 32,
            f"Acquisition {exp_id}: does not have 32 windows."
        )

        unique_labels = np.unique(labels[mask])
        require(
            len(unique_labels) == 1,
            f"Acquisition {exp_id}: inconsistent labels."
        )

        id_to_label[exp_id] = int(unique_labels[0])
        id_to_name[exp_id] = str(filenames[i])

    exp_y = np.asarray([
        id_to_label[int(g)] for g in experiment_ids
    ], dtype=np.int8)

    actual = {
        c: int(np.sum(exp_y == c))
        for c in range(5)
    }

    require(
        actual == EXPECTED_COUNTS,
        f"Distribucion experimental inesperada: {actual}"
    )

    print("[OK] Experimentos:", len(experiment_ids))
    print("[OK] Distribucion:", actual)
    print("[OK] Windows per acquisition: 32")

    outer_cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    output_arrays = {}
    assignment_rows = []
    manifest_folds = []

    all_test_ids = []

    for fold, (outer_train_pos, test_pos) in enumerate(
        outer_cv.split(experiment_ids, exp_y),
        start=1
    ):
        outer_train_ids = experiment_ids[outer_train_pos]
        test_ids = experiment_ids[test_pos]

        
        
        inner_y = np.asarray([
            id_to_label[int(g)] for g in outer_train_ids
        ])

        inner_cv = StratifiedKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED + fold
        )

        inner_train_pos, val_pos = next(
            inner_cv.split(outer_train_ids, inner_y)
        )

        train_ids = outer_train_ids[inner_train_pos]
        val_ids = outer_train_ids[val_pos]

        train_set = set(map(int, train_ids))
        val_set = set(map(int, val_ids))
        test_set = set(map(int, test_ids))

        require(
            not (train_set & val_set)
            and not (train_set & test_set)
            and not (val_set & test_set),
            f"Fold {fold}: leakage across partitions."
        )

        require(
            train_set | val_set | test_set
            == set(map(int, experiment_ids)),
            f"Fold {fold}: unassigned acquisitions."
        )

        train_labels = np.asarray([
            id_to_label[g] for g in train_ids
        ])
        val_labels = np.asarray([
            id_to_label[g] for g in val_ids
        ])
        test_labels = np.asarray([
            id_to_label[g] for g in test_ids
        ])

        require(
            class_counts(train_labels) == {
                "0": 27, "1": 3, "2": 3, "3": 3, "4": 3
            },
            f"Fold {fold}: entrenamiento desbalanceado."
        )

        require(
            class_counts(val_labels) == {
                "0": 9, "1": 1, "2": 1, "3": 1, "4": 1
            },
            f"Fold {fold}: invalid validation split."
        )

        require(
            class_counts(test_labels) == {
                "0": 9, "1": 1, "2": 1, "3": 1, "4": 1
            },
            f"Fold {fold}: prueba incorrecta."
        )

        all_test_ids.extend(map(int, test_ids))

        scenarios = select_nested_labeled(
            train_ids,
            id_to_label,
            SEED + fold * 100
        )

        prefix = f"fold_{fold:02d}"

        
        
        train_idx = np.flatnonzero(np.isin(groups, train_ids))
        val_idx = np.flatnonzero(np.isin(groups, val_ids))
        test_idx = np.flatnonzero(np.isin(groups, test_ids))

        output_arrays[f"{prefix}_train_idx"] = train_idx
        output_arrays[f"{prefix}_val_idx"] = val_idx
        output_arrays[f"{prefix}_test_idx"] = test_idx

        output_arrays[f"{prefix}_train_experiment_ids"] = train_ids
        output_arrays[f"{prefix}_val_experiment_ids"] = val_ids
        output_arrays[f"{prefix}_test_experiment_ids"] = test_ids

        require(
            (len(train_idx), len(val_idx), len(test_idx))
            == (1248, 416, 416),
            f"Fold {fold}: incorrect window count."
        )

        scenario_summary = {}

        for scenario_name, fraction in SCENARIOS.items():
            labeled_ids, unlabeled_ids = scenarios[scenario_name]

            labeled_idx = np.flatnonzero(
                np.isin(groups, labeled_ids)
            )
            unlabeled_idx = np.flatnonzero(
                np.isin(groups, unlabeled_ids)
            )

            require(
                set(labeled_idx).isdisjoint(set(unlabeled_idx)),
                "Overlap between labeled and unlabeled sets."
            )
            require(
                set(labeled_idx) | set(unlabeled_idx)
                == set(train_idx),
                "Scenario does not cover the complete training set."
            )

            scenario_prefix = f"{prefix}_pct_{scenario_name}"

            output_arrays[
                f"{scenario_prefix}_labeled_idx"
            ] = labeled_idx

            output_arrays[
                f"{scenario_prefix}_unlabeled_idx"
            ] = unlabeled_idx

            output_arrays[
                f"{scenario_prefix}_labeled_experiment_ids"
            ] = labeled_ids

            output_arrays[
                f"{scenario_prefix}_unlabeled_experiment_ids"
            ] = unlabeled_ids

            
            
            output_arrays[
                f"{scenario_prefix}_labeled_y"
            ] = labels[labeled_idx]

            actual_percent = (
                100.0 * len(labeled_ids) / len(train_ids)
            )

            scenario_summary[scenario_name] = {
                "requested_labeled_percent": fraction * 100,
                "actual_labeled_percent": round(actual_percent, 4),
                "labeled_experiments": len(labeled_ids),
                "unlabeled_experiments": len(unlabeled_ids),
                "labeled_windows": len(labeled_idx),
                "unlabeled_windows": len(unlabeled_idx),
                "labeled_class_counts": class_counts(
                    np.asarray([
                        id_to_label[int(g)] for g in labeled_ids
                    ])
                )
            }

            for exp_id in train_ids:
                assignment_rows.append({
                    "fold": fold,
                    "scenario": scenario_name,
                    "experiment_id": int(exp_id),
                    "file_name": id_to_name[int(exp_id)],
                    "partition": (
                        "train_labeled"
                        if int(exp_id) in set(map(int, labeled_ids))
                        else "train_unlabeled"
                    )
                })

            print(
                f"Fold {fold} | {scenario_name}%: "
                f"{len(labeled_ids)} etiquetados, "
                f"{len(unlabeled_ids)} unlabeled "
                f"({actual_percent:.2f}% real)"
            )

        for partition, ids in [
            ("validation", val_ids),
            ("test", test_ids)
        ]:
            for exp_id in ids:
                assignment_rows.append({
                    "fold": fold,
                    "scenario": "all",
                    "experiment_id": int(exp_id),
                    "file_name": id_to_name[int(exp_id)],
                    "partition": partition
                })

        manifest_folds.append({
            "fold": fold,
            "train_experiments": len(train_ids),
            "validation_experiments": len(val_ids),
            "test_experiments": len(test_ids),
            "train_class_counts": class_counts(train_labels),
            "validation_class_counts": class_counts(val_labels),
            "test_class_counts": class_counts(test_labels),
            "scenarios": scenario_summary
        })

        print(
            f"[OK] Fold {fold}: "
            f"train=39, val=13, test=13\n"
        )

    
    
    test_counter = Counter(all_test_ids)

    require(
        len(test_counter) == 65
        and all(v == 1 for v in test_counter.values()),
        "The external CV does not cover all 65 acquisitions exactly once."
    )

    
    for fold in range(1, N_FOLDS + 1):
        prefix = f"fold_{fold:02d}"
        train_idx = output_arrays[f"{prefix}_train_idx"]
        val_idx = output_arrays[f"{prefix}_val_idx"]
        test_idx = output_arrays[f"{prefix}_test_idx"]

        require(
            np.array_equal(
                np.sort(np.concatenate([
                    train_idx, val_idx, test_idx
                ])),
                np.arange(2080)
            ),
            f"Fold {fold}: indices duplicados o ausentes."
        )

    temp = OUT / "07_particiones_5folds.tmp"

    try:
        with open(temp, "wb") as f:
            np.savez(f, **output_arrays)

        with np.load(temp, allow_pickle=False) as check:
            require(
                set(check.files) == set(output_arrays),
                "Variables incompletas al guardar."
            )
            for key, value in output_arrays.items():
                require(
                    np.array_equal(check[key], value),
                    f"Data changed during saving: {key}"
                )

        os.replace(temp, OUTPUT)

    finally:
        if temp.exists():
            temp.unlink()

    with open(
        CSV_PATH, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "fold", "scenario", "experiment_id",
                "file_name", "partition"
            ]
        )
        writer.writeheader()
        writer.writerows(assignment_rows)

    elapsed = time.perf_counter() - started

    report = {
        "script": "07_generar_particiones.py",
        "seed": SEED,
        "n_outer_folds": N_FOLDS,
        "outer_split": "StratifiedKFold at experiment level",
        "inner_split": "StratifiedKFold(4), first validation fold",
        "experiment_count": 65,
        "windows_per_experiment": 32,
        "scenarios": SCENARIOS,
        "scenario_rounding": "floor(n*fraction + 0.5)",
        "scenarios_nested": True,
        "labels_hidden_from_unlabeled_training": (
            "Only labeled_y is exported for training; "
            "unlabeled labels must not be retrieved from source."
        ),
        "source_path": str(SOURCE),
        "source_sha256": sha256_file(SOURCE),
        "partition_file": str(OUTPUT),
        "partition_sha256": sha256_file(OUTPUT),
        "sklearn_version": sklearn.__version__,
        "folds": manifest_folds,
        "external_test_coverage_verified": True,
        "experiment_leakage_checks_passed": True,
        "execution_seconds": round(elapsed, 3)
    }

    for destination in [
        MANIFEST,
        LOGS / "07_particiones.json"
    ]:
        with open(destination, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 70)
    print("PARTITIONS COMPLETED")
    print("=" * 70)
    print("Folds externos:", N_FOLDS)
    print("Train / Val / Test por fold: 39 / 13 / 13 experimentos")
    print("Windows per fold: 1248 / 416 / 416")
    print("Cobertura externa: 65/65 experimentos, una sola vez")
    print("Escenarios: 50%, 60%, 70% (aproximados)")
    print("Tiempo total (s):", round(elapsed, 3))
    print("Saved to:", OUTPUT)
    print("=" * 70)


if __name__ == "__main__":
    main()
