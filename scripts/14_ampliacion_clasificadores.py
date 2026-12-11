"""Evaluate additional classifiers and supervised controls."""


import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path


for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "4")

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.semi_supervised import LabelPropagation
from sklearn.metrics import pairwise_distances
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "03_representaciones/01_welch_psd/03_welch_psd_2080.npz"
PREV = ROOT / "06_eficiencia_etiquetas"
OUT = ROOT / "07_ampliacion_clasificadores"
FOLDS = range(1, 6)
BUDGETS = (12, 16, 20)
SEED = 20261109
N_CLASSES = 5
METHODS = ("svm_rbf", "svm_self_training", "random_forest", "hist_gradient_boosting",
           "knn", "logistic_regression", "mlp", "label_propagation", "co_training")
GRIDS = {
    "svm_rbf": ({"C": 1.0}, {"C": 10.0}),
    "svm_self_training": ({"C": 1.0, "threshold": 0.85},
                          {"C": 10.0, "threshold": 0.95}),
    "random_forest": ({"min_samples_leaf": 1}, {"min_samples_leaf": 2}),
    "hist_gradient_boosting": ({"learning_rate": 0.05, "max_leaf_nodes": 15},
                               {"learning_rate": 0.1, "max_leaf_nodes": 31}),
    "knn": ({"n_neighbors": 3}, {"n_neighbors": 7}),
    "logistic_regression": ({"C": 0.1}, {"C": 1.0}),
    "mlp": ({"hidden_layer_sizes": (64,), "alpha": 0.01},
            {"hidden_layer_sizes": (128,), "alpha": 0.1}),
    "label_propagation": ({"gamma_factor": 0.5}, {"gamma_factor": 2.0}),
    "co_training": ({"threshold": 0.85}, {"threshold": 0.95}),
}


def require(test, message):
    if not bool(test):
        raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temp, path)


def atomic_npz(path, **arrays):
    temp = path.with_suffix(".tmp")
    with open(temp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(temp, path)


def csv_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    with open(temp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def process_resources():
    r = {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
         "platform": platform.platform(), "cpu_logical": os.cpu_count(),
         "gpu_used": False}
    try:
        import psutil
        r["rss_mib"] = round(psutil.Process().memory_info().rss / 2**20, 2)
    except ImportError:
        pass
    return r


def score(y, pred):
    return {"macro_f1": float(f1_score(y, pred, labels=range(5), average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(accuracy_score(y, pred)),
            "macro_precision": float(precision_score(y, pred, labels=range(5), average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y, pred, labels=range(5), average="macro", zero_division=0))}


def prob_aligned(model, X):
    raw = model.predict_proba(X)
    p = np.zeros((len(X), N_CLASSES), dtype=np.float64)
    p[:, np.asarray(model.classes_, dtype=int)] = raw
    require(np.isfinite(p).all(), "Non-finite probabilities")
    return p


def aggregate(y, groups, probs):
    gids = np.unique(groups)
    truth = np.empty(len(gids), dtype=np.int8)
    pred = np.empty(len(gids), dtype=np.int8)
    for i, gid in enumerate(gids):
        mask = groups == gid
        require(mask.sum() == 32 and np.unique(y[mask]).size == 1,
                f"Acquisition {gid}: metadatos incorrectos")
        truth[i] = y[mask][0]
        pred[i] = probs[mask].mean(axis=0).argmax()
    return gids, truth, pred


def make_model(method, cfg, seed):
    if method in ("svm_rbf", "svm_self_training"):
        return SVC(kernel="rbf", C=cfg["C"], gamma="scale", probability=True,
                   class_weight="balanced", random_state=seed, cache_size=512)
    if method == "random_forest":
        return RandomForestClassifier(n_estimators=300,
                    min_samples_leaf=cfg["min_samples_leaf"], class_weight="balanced",
                    n_jobs=4, random_state=seed)
    if method == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=150,
                    learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
                    l2_regularization=1.0, random_state=seed)
    if method == "knn":
        return KNeighborsClassifier(n_neighbors=cfg["n_neighbors"],
                                    weights="distance", n_jobs=4)
    if method == "logistic_regression":
        return LogisticRegression(C=cfg["C"], max_iter=1500,
                                  class_weight="balanced", solver="lbfgs")
    if method == "mlp":
        return MLPClassifier(hidden_layer_sizes=cfg["hidden_layer_sizes"],
                             alpha=cfg["alpha"], max_iter=200, early_stopping=False,
                             random_state=seed)
    raise ValueError(method)


def group_candidates(probabilities, groups, threshold):
    """Asigna una pseudoetiqueta por adquisicion, nunca por ventana aislada."""
    selected = {}
    for gid in np.unique(groups):
        avg = probabilities[groups == gid].mean(axis=0)
        cls = int(avg.argmax())
        if avg[cls] >= threshold:
            selected[int(gid)] = cls
    return selected


def iterative_svm(XL, yL, XU, gU, cfg, seed):
    train_x, train_y = XL.copy(), yL.copy()
    eligible = np.ones(len(XU), dtype=bool)
    model = None
    for iteration in range(4):
        model = make_model("svm_rbf", cfg, seed + iteration)
        model.fit(train_x, train_y)
        idx = np.flatnonzero(eligible)
        if not len(idx):
            break
        selected = group_candidates(prob_aligned(model, XU[idx]), gU[idx], cfg["threshold"])
        if not selected:
            break
        use = idx[np.isin(gU[idx], list(selected))]
        train_x = np.concatenate((train_x, XU[use]))
        train_y = np.concatenate((train_y,
            np.array([selected[int(group)] for group in gU[use]], dtype=np.int8)))
        eligible[use] = False
    model = make_model("svm_rbf", cfg, seed + 10)
    model.fit(train_x, train_y)
    return lambda A: prob_aligned(model, A)


def co_training(XL, yL, XU, gU, cfg, seed):
    """Adapted co-training: two disjoint views of the 1024 ANOVA-selected features.

    Cada vista recibe la mitad de las variables seleccionadas (indices pares/impares).
    Se agregan exclusivamente adquisiciones con acuerdo y alta confianza.
    No se asume la independencia condicional de las vistas.
    """
    views = (np.arange(0, XL.shape[1], 2), np.arange(1, XL.shape[1], 2))
    data_x = [XL[:, v].copy() for v in views]
    data_y = [yL.copy(), yL.copy()]
    done = set()
    for iteration in range(4):
        classifiers = []
        for k in range(2):
            clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=1,
                    class_weight="balanced", random_state=seed + k + 10*iteration, n_jobs=4)
            clf.fit(data_x[k], data_y[k])
            classifiers.append(clf)
        candidates = {}
        for gid in np.unique(gU):
            if int(gid) in done:
                continue
            mask = gU == gid
            p = [prob_aligned(classifiers[k], XU[mask][:, views[k]]).mean(axis=0)
                 for k in range(2)]
            classes = [int(q.argmax()) for q in p]
            if classes[0] == classes[1] and min(p[k][classes[k]] for k in range(2)) >= cfg["threshold"]:
                candidates[int(gid)] = classes[0]
        if not candidates:
            break
        take = np.flatnonzero(np.isin(gU, list(candidates)))
        pseudo = np.array([candidates[int(a)] for a in gU[take]], dtype=np.int8)
        for k in range(2):
            data_x[k] = np.concatenate((data_x[k], XU[take][:, views[k]]))
            data_y[k] = np.concatenate((data_y[k], pseudo))
        done.update(candidates)
    final_models = []
    for k in range(2):
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                    n_jobs=4, random_state=seed + 100 + k)
        clf.fit(data_x[k], data_y[k])
        final_models.append(clf)
    return lambda A: sum(prob_aligned(final_models[k], A[:, views[k]])
                         for k in range(2))/2


def predictor(method, cfg, X, y, groups, L, U, seed):
    XL, yL = X[L], y[L]
    XU, gU = X[U], groups[U]
    require(set(map(int, np.unique(yL))) == set(range(5)), "Missing classes in L")
    if method == "svm_self_training":
        return iterative_svm(XL, yL, XU, gU, cfg, seed)
    if method == "co_training":
        return co_training(XL, yL, XU, gU, cfg, seed)
    model = None if method == "label_propagation" else make_model(method, cfg, seed)
    if method == "label_propagation":
        
        
        
        
        train_all = np.concatenate((XL, XU))
        require(np.isfinite(train_all).all(), "Label propagation: non-finite training output")
        rng = np.random.default_rng(seed)
        subset = train_all[rng.choice(len(train_all), size=min(256, len(train_all)), replace=False)]
        squared = pairwise_distances(subset, metric="sqeuclidean", n_jobs=1)
        upper = squared[np.triu_indices(len(subset), k=1)]
        positive = upper[np.isfinite(upper) & (upper > 0)]
        require(len(positive) > 0, "Label propagation: all distances are zero")
        reference = float(np.median(positive))
        gamma = float(cfg["gamma_factor"]) / reference
        require(np.isfinite(gamma) and gamma > 0, "LP: gamma invalido")
        model = LabelPropagation(kernel="rbf", gamma=gamma, max_iter=100,
                                 tol=1e-4, n_jobs=4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            model.fit(train_all,
                      np.concatenate((yL, -np.ones(len(XU), dtype=np.int8))))
        require(np.isfinite(model.label_distributions_).all(),
                "RBF label propagation: non-finite distributions after training")
    else:
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            model.fit(XL, yL)
    return lambda A: prob_aligned(model, A)


def load_context():
    for path in (SOURCE, PREV / "auditoria.json", PREV / "asignaciones.csv",
                 PREV / "manifest_final.json"):
        require(path.is_file(), f"Missing input: {path}")
    source_hash = sha256_file(SOURCE)
    with open(PREV / "auditoria.json", encoding="utf-8") as f:
        audit = json.load(f)
    with open(PREV / "manifest_final.json", encoding="utf-8") as f:
        manifest = json.load(f)
    require(manifest["status"] == "completed", "Script 13 did not finish")
    require(source_hash == audit["source_sha256"] == manifest["source_sha256"],
            "The NPZ has changed since the previous run")
    require(audit["top_k"] == 1024 and audit["budgets"] == [12, 16, 20],
            "Protocolo previo incompatible")
    with np.load(SOURCE, allow_pickle=False) as a:
        X = a["X_welch"].astype(np.float32)
        y = a["y_windows"].astype(np.int8)
        groups = a["group_ids"].astype(np.int32)
        wid = a["window_id"].astype(int)
    require(X.shape == (2080, 6168) and np.isfinite(X).all(), "Invalid Welch data")
    require(np.array_equal(wid, np.arange(2080)), "Orden alterado")
    require(np.unique(groups).size == 65, "Grupos incorrectos")
    assignments = csv_rows(PREV / "asignaciones.csv")
    mapping = {}
    for row in assignments:
        key = (int(row["fold"]), int(row["budget"]), row["partition"])
        mapping.setdefault(key, set()).add(int(row["experiment_id"]))
    for fold in FOLDS:
        for budget in BUDGETS:
            psets = [mapping[(fold, budget, p)] for p in
                     ("labeled", "unlabeled", "validation", "test")]
            require([len(a) for a in psets] == [budget, 39-budget, 13, 13],
                    "Tamanos de particiones incorrectos")
            require(sum(len(z) for z in psets) == len(set.union(*psets)) == 65,
                    "Acquisition leakage")
            pf = PREV / f"fold_{fold:02d}" / f"etiquetadas_{budget:02d}" / "preprocesamiento.npz"
            require(pf.is_file(), f"Original preprocessing is missing: {pf}")
            with np.load(pf, allow_pickle=False) as a:
                require(np.array_equal(np.sort(a["labeled_experiment_ids"]), sorted(psets[0])),
                        "L does not match script 13")
                require(np.array_equal(np.sort(a["unlabeled_experiment_ids"]), sorted(psets[1])),
                        "U does not match script 13")
                require(np.array_equal(np.sort(a["validation_experiment_ids"]), sorted(psets[2])),
                        "Validacion no coincide")
                require(np.array_equal(np.sort(a["test_experiment_ids"]), sorted(psets[3])),
                        "Test no coincide")
    return X, y, groups, mapping, source_hash


def prepare(X, groups, mapping, fold, budget):
    parts = [mapping[(fold, budget, p)] for p in
             ("labeled", "unlabeled", "validation", "test")]
    idx = [np.flatnonzero(np.isin(groups, list(ids))) for ids in parts]
    require([len(z) for z in idx] == [32*budget, 32*(39-budget), 416, 416],
            "Incorrect windows per partition")
    path = PREV / f"fold_{fold:02d}" / f"etiquetadas_{budget:02d}" / "preprocesamiento.npz"
    with np.load(path, allow_pickle=False) as a:
        selected = a["feature_indices"]
        mean = a["scaler_mean"]
        scale = a["scaler_scale"]
    require(selected.shape == mean.shape == scale.shape == (1024,), "Top-K no valido")
    require(np.all(scale > 0) and np.unique(selected).size == 1024, "Parametros invalidos")
    transformed = ((X[:, selected].astype(np.float64) - mean) / scale).astype(np.float32)
    require(np.isfinite(transformed).all(), "Escalado no finito")
    return transformed, idx


def run_trial(method, cfg, fold, budget, X, y, groups, indices, source_hash, folder):
    signature = json.dumps({"method": method, "cfg": cfg, "fold": fold, "budget": budget,
                            "source_hash": source_hash, "version": 2 if method == "label_propagation" else 1}, sort_keys=True)
    short = hashlib.sha256(signature.encode()).hexdigest()[:16]
    file = folder / f"VAL_{method}_{short}.json"
    if file.exists():
        with open(file, encoding="utf-8") as f:
            old = json.load(f)
        require(old.get("signature") == signature and old.get("status") == "completed",
                f"Validacion incompleta: {file}")
        return old
    seed = SEED + fold*1000 + budget*10 + int(short[:5], 16) % 1000
    t = time.perf_counter()
    L, U, V, _ = indices
    pred = predictor(method, cfg, X, y, groups, L, U, seed)
    probs = pred(X[V])
    ids, yt, yp = aggregate(y[V], groups[V], probs)
    report = {"status": "completed", "signature": signature, "config": cfg,
              "seed": seed, "validation": score(yt, yp),
              "seconds": round(time.perf_counter()-t, 3), "n_val_groups": len(ids)}
    atomic_json(file, report)
    return report


def final_test(method, best, fold, budget, X, y, groups, indices, source_hash, folder):
    p = folder / f"FINAL_{method}_p{budget}.npz"
    j = folder / f"FINAL_{method}_p{budget}.json"
    if p.exists() and j.exists():
        with open(j, encoding="utf-8") as f:
            report = json.load(f)
        require(report["source_sha256"] == source_hash and
                report["selected_config"] == best["config"] and
                report["prediction_sha256"] == sha256_file(p),
                "Incompatible previous results")
        return report
    require(not p.exists() and not j.exists(), "Partial final output; inspect: " + str(folder))
    L, U, V, T = indices
    start = time.perf_counter()
    model = predictor(method, best["config"], X, y, groups, L, U, best["seed"])
    probs = model(X[T])
    gids, yt, yp = aggregate(y[T], groups[T], probs)
    report = {"status": "completed", "method": method, "fold": fold, "budget": budget,
              "selected_config": best["config"], "seed": best["seed"],
              "validation_macro_f1": best["validation"]["macro_f1"],
              "test_acquisition": score(yt, yp),
              "test_window": score(y[T], np.argmax(probs, axis=1)),
              "seconds_final_fit_and_test": round(time.perf_counter()-start, 3),
              "source_sha256": source_hash}
    atomic_npz(p, test_experiment_ids=gids, y_true=yt, y_pred=yp,
               test_window_indices=T, window_true=y[T], window_pred=probs.argmax(axis=1),
               probabilities=probs)
    report["prediction_sha256"] = sha256_file(p)
    atomic_json(j, report)
    return report


def collect_results(source_hash):
    rows, predictions = [], {}
    for budget in BUDGETS:
        for fold in FOLDS:
            directory = OUT / f"fold_{fold:02d}" / f"etiquetadas_{budget:02d}"
            for method in METHODS:
                report_path = directory / f"FINAL_{method}_p{budget}.json"
                pred_path = directory / f"FINAL_{method}_p{budget}.npz"
                if not (report_path.exists() and pred_path.exists()):
                    continue
                with open(report_path, encoding="utf-8") as f:
                    report = json.load(f)
                require(report["source_sha256"] == source_hash and
                        report["prediction_sha256"] == sha256_file(pred_path),
                        "Result changed")
                rows.append({"fold": fold, "budget": budget, "method": method,
                    "test_macro_f1": report["test_acquisition"]["macro_f1"],
                    "test_accuracy": report["test_acquisition"]["accuracy"],
                    "test_balanced_accuracy": report["test_acquisition"]["balanced_accuracy"],
                    "test_window_macro_f1": report["test_window"]["macro_f1"],
                    "validation_macro_f1": report["validation_macro_f1"],
                    "seconds_final": report["seconds_final_fit_and_test"]})
                with np.load(pred_path, allow_pickle=False) as a:
                    predictions[(fold, budget, method)] = dict(zip(
                        map(int, a["test_experiment_ids"]),
                        zip(map(int, a["y_true"]), map(int, a["y_pred"]))))
    write_csv(OUT / "resultados_por_fold_nuevos.csv", rows)
    summary = []
    for budget in BUDGETS:
        for method in METHODS:
            keys = [(fold, budget, method) for fold in FOLDS]
            if not all(k in predictions for k in keys):
                continue
            d = {}
            for key in keys:
                for gid, pair in predictions[key].items():
                    require(gid not in d, "Acquisition test repetida")
                    d[gid] = pair
            require(len(d) == 65, "OOF incompleto")
            yt, yp = zip(*(d[k] for k in sorted(d)))
            v = [r["test_macro_f1"] for r in rows if r["budget"]==budget and r["method"]==method]
            agg = score(np.array(yt), np.array(yp))
            summary.append({"budget": budget, "method": method,
                "fold_mean_macro_f1": float(np.mean(v)),
                "fold_sd_macro_f1": float(np.std(v, ddof=1)),
                "oof_macro_f1": agg["macro_f1"], "oof_accuracy": agg["accuracy"],
                "oof_balanced_accuracy": agg["balanced_accuracy"]})
    write_csv(OUT / "resumen_oof_nuevos.csv", summary)
    previous = csv_rows(PREV / "resumen_oof.csv")
    combined = [{"budget": r["budget"], "method": r["method"],
                 "oof_macro_f1": r["oof_macro_f1"],
                 "oof_accuracy": r["oof_accuracy"], "source": "script_13"}
                for r in previous]
    combined += [{"budget": r["budget"], "method": r["method"],
                  "oof_macro_f1": r["oof_macro_f1"],
                  "oof_accuracy": r["oof_accuracy"], "source": "script_14"}
                 for r in summary]
    write_csv(OUT / "comparacion_13_vs_14.csv", sorted(combined,
             key=lambda r: (int(r["budget"]), -float(r["oof_macro_f1"]))))
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--max-jobs", type=int, default=0,
                        help="Number of new validation evaluations (0=all)")
    args = parser.parse_args()
    require(args.max_jobs >= 0, "--max-jobs must be >= 0")
    start = time.perf_counter()
    X, y, groups, mapping, source_hash = load_context()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "auditoria_compatibilidad.json", {
        "source_sha256": source_hash, "source_shape": list(X.shape),
        "n_folds": 5, "budgets": list(BUDGETS), "new_methods": list(METHODS),
        "original_preprocessing_reused": True,
        "validation_labels_not_counted_in_budget": True,
        "co_training_adapted_not_canonical": True,
        "external_test_excluded_from_validation": True,
        "label_propagation_kernel": "rbf",
        "label_propagation_gamma": "gamma_factor / median_positive_squared_distance_from_L_plus_U_only",
        "label_propagation_version": 2})
    print("AUDIT OK: reused folds, L/U acquisitions, and ANOVA/scaler parameters from script 13", flush=True)
    if args.audit_only:
        print("Tiempo auditoria: %.2f segundos" % (time.perf_counter()-start))
        return
    new_jobs = 0
    interrupted = False
    for budget in BUDGETS:
        for fold in FOLDS:
            XX, indices = prepare(X, groups, mapping, fold, budget)
            folder = OUT / f"fold_{fold:02d}" / f"etiquetadas_{budget:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            for method in METHODS:
                trial_reports = []
                for cfg in GRIDS[method]:
                    cfg = dict(cfg)
                    
                    cfg = json.loads(json.dumps(cfg))
                    signature = json.dumps({"method": method, "cfg": cfg, "fold": fold,
                        "budget": budget, "source_hash": source_hash, "version": 2 if method == "label_propagation" else 1}, sort_keys=True)
                    short = hashlib.sha256(signature.encode()).hexdigest()[:16]
                    valid_file = folder / f"VAL_{method}_{short}.json"
                    if not valid_file.exists() and args.max_jobs and new_jobs >= args.max_jobs:
                        interrupted = True
                        break
                    was_new = not valid_file.exists()
                    try:
                        trial_reports.append(run_trial(method, cfg, fold, budget, XX, y,
                                                     groups, indices, source_hash, folder))
                    except Exception as exc:
                        error = {"fold": fold, "budget": budget, "method": method,
                                 "config": cfg, "error": str(exc), "traceback": traceback.format_exc()}
                        atomic_json(folder / f"ERROR_{method}_{short}.json", error)
                        print(f"[HANDLED ERROR] Fold {fold}, L={budget}, {method}, "
                              f"cfg={cfg}: {exc}. The next configuration will be evaluated.", flush=True)
                        continue
                    if was_new:
                        new_jobs += 1
                if interrupted:
                    break
                if not trial_reports:
                    print(f"[NO EVALUADO] Fold {fold}, L={budget}, {method}: "
                          "ninguna configuracion fue valida", flush=True)
                    continue
                best = max(enumerate(trial_reports), key=lambda item: (
                    item[1]["validation"]["macro_f1"],
                    item[1]["validation"]["accuracy"],
                    -item[1]["seconds"], -item[0]))[1]
                report = final_test(method, best, fold, budget, XX, y,
                                    groups, indices, source_hash, folder)
                print(f"Fold {fold}/5 | L={budget} | {method:23s} | "
                      f"F1 test={report['test_acquisition']['macro_f1']:.4f}", flush=True)
            if interrupted:
                break
        if interrupted:
            break
    rows, summary = collect_results(source_hash)
    completed = len(rows)
    expected = len(METHODS)*len(BUDGETS)*len(FOLDS)
    atomic_json(OUT / "manifest_ampliacion.json", {
        "status": "completed" if completed == expected else "partial",
        "completed_final_evaluations": completed, "expected_final_evaluations": expected,
        "new_validation_jobs_this_run": new_jobs,
        "elapsed_seconds_this_run": round(time.perf_counter()-start, 3),
        "source_sha256": source_hash, "top_k": 1024, "methods": list(METHODS),
        "resources": process_resources(),
        "notes": "Previously inspected test set; adapted co-training; validation excluded from training-label count"})
    print(f"COMPLETED: {completed}/{expected} final evaluations. "
          f"Tiempo de esta ejecucion: {time.perf_counter()-start:.1f} s", flush=True)
    print("Comparison:", OUT / "comparacion_13_vs_14.csv", flush=True)
    if interrupted:
        print("Intentionally partial run: repeat the command without --max-jobs to continue.")


if __name__ == "__main__":
    main()
