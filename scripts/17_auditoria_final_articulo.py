"""Audit predictions, metrics, and paired model comparisons."""


import ast
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DIR15 = ROOT / "08_robustez_multisemilla"
DIR16 = ROOT / "09_ssl_comparacion_equitativa"
OUT = ROOT / "11_auditoria_final_articulo"
SEEDS = (11, 22, 33, 44, 55)
BUDGETS = (12, 16, 20)
METHODS15 = ("svm_rbf", "svm_self_training", "extratrees", "label_spreading")
METHODS16 = ("et_self", "tri_supervised", "tri_ssl", "co_supervised", "co_ssl")
PAIRINGS = (("svm_self_training", "svm_rbf"),
            ("et_self", "extratrees"),
            ("tri_ssl", "tri_supervised"),
            ("co_ssl", "co_supervised"),
            ("co_ssl", "svm_rbf"))  

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def ensure(condition, message):
    if not condition:
        raise ValueError(message)

def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def macro_f1(y, p):
    
    vals = []
    for c in range(5):
        tp = int(np.sum((y == c) & (p == c)))
        fp = int(np.sum((y != c) & (p == c)))
        fn = int(np.sum((y == c) & (p != c)))
        den = 2 * tp + fp + fn
        vals.append((2 * tp / den) if den else 0.0)
    return float(np.mean(vals))

def validate_scripts(checks):
    paths = [SCRIPTS / f"{i:02d}_{name}.py" for i, name in
             ((15, "robustez_multisemilla"), (16, "comparacion_ssl_equitativa"))]
    for path in paths:
        ensure(path.is_file(), f"Missing audit script: {path}")
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        checks.append({"check": f"Script {path.name} sintaxis", "status": "OK", "detail": sha256(path)})
    source15 = paths[0].read_text(encoding="utf-8-sig")
    source16 = paths[1].read_text(encoding="utf-8-sig")
    ensure("StandardScaler().fit(X[L]" in source15 and "f_classif(X[L]" in source15,
           "Manual audit needed to confirm fitting uses L only")
    ensure("SCRIPT15" in source16 and "transform_from_15" in source16,
           "Script 16 no parece reutilizar preprocesamiento de 15")
    ensure("np.arange(0,X.shape[1],2)" in source16 and "np.arange(1,X.shape[1],2)" in source16,
           "Co-Training views changed; inspect the code")
    checks.append({"check": "ANOVA feature selection and scaling as implemented", "status": "OK_CODIGO",
                   "detail": "Fitted using L; artifact signatures to be checked"})
    checks.append({"check": "Vistas Co-Training", "status": "ADVERTENCIA",
                   "detail": "co_supervised/co_ssl emplean dos vistas pares/impares (512 por modelo), no SVM unico de 1024"})
    checks.append({"check": "Tri-Training", "status": "ADVERTENCIA",
                   "detail": "Implementacion adaptada, no Tri-Training canonico"})
    checks.append({"check": "Validez externa", "status": "LIMITACION",
                   "detail": "Previously inspected test data; five seeds reuse the same 65 acquisitions"})

def load_reference():
    source = ROOT / "03_representaciones" / "01_welch_psd" / "03_welch_psd_2080.npz"
    ensure(source.exists(), f"Missing original Welch data: {source}")
    with np.load(source, allow_pickle=False) as z:
        y = np.array(z["y_windows"], dtype=int)
        group = np.array(z["group_ids"], dtype=int)
        window_ids = np.array(z["window_id"])
        shape = z["X_welch"].shape  
    ensure(shape == (2080, 6168), f"Dimensiones inesperadas: {shape}")
    ensure(np.array_equal(window_ids, np.arange(2080)), "Incorrect window order")
    ids = np.unique(group)
    ensure(len(ids) == 65 and len(y) == 2080, "Grupos inesperados")
    truth = {}
    for gid in ids:
        labels = np.unique(y[group == gid])
        ensure((group == gid).sum() == 32 and len(labels) == 1,
               f"Acquisition invalida: {gid}")
        truth[int(gid)] = int(labels[0])
    ensure(np.array_equal(np.bincount(list(truth.values()), minlength=5), [45, 5, 5, 5, 5]),
           "Incorrect class distribution")
    return source, y, group, truth

def load_prediction(path, ref_y, ref_group, truth):
    with np.load(path, allow_pickle=False) as z:
        gids = np.array(z["ids"], dtype=int)
        yt = np.array(z["truth"], dtype=int)
        yp = np.array(z["pred"], dtype=int)
        wi = np.array(z["test_window_idx"], dtype=int)
        wy = np.array(z["window_true"], dtype=int)
        wp = np.array(z["window_pred"], dtype=int)
    ensure(len(gids) == 13 and len(np.unique(gids)) == 13, f"13 grupos test incorrectos {path}")
    ensure(len(wi) == 416 and len(np.unique(wi)) == 416 and np.all((wi >= 0) & (wi < 2080)),
           f"Indices test incorrectos {path}")
    ensure(len(wy) == len(wp) == len(wi), f"Incorrect test windows: {path}")
    ensure(np.array_equal(wy, ref_y[wi]), f"Incorrect window labels: {path}")
    ensure(set(gids) == set(ref_group[wi]) and all(np.sum(ref_group[wi] == gid) == 32 for gid in gids),
           f"Grupos de test no completos {path}")
    ensure(np.array_equal(yt, np.array([truth[int(gid)] for gid in gids])),
           f"Truth de adquisicion incorrecta {path}")
    ensure(np.all((yp >= 0) & (yp < 5)) and np.all((wp >= 0) & (wp < 5)), f"Predicciones invalidas {path}")
    return gids, yt, yp, wi

def load_assignment(folder, group, truth, seed, fold, budget, check_reports, source_hash):
    p = DIR15 / f"seed_{seed:03d}" / f"fold_{fold:02d}" / f"L_{budget:02d}"
    pre = p / "preprocessing.npz"
    meta = p / "preprocessing.json"
    ensure(pre.is_file() and meta.is_file(), f"Missing preprocessing: {p}")
    content = json_read(meta)
    ensure(content["sha256"] == sha256(pre), f"Hash fallido en {pre}")
    signature = content["signature"]
    ensure(signature["source_sha256"] == source_hash and signature["seed"] == seed
           and signature["fold"] == fold and signature["budget"] == budget and signature["K"] == 1024,
           f"Firma incompatible: {meta}")
    with np.load(pre, allow_pickle=False) as z:
        labeled_idx = np.array(z["labeled_idx"], dtype=int)
        idx = np.array(z["idx"])
        mu = np.array(z["mu"])
        scale = np.array(z["scale"])
    lab_groups = set(map(int, group[labeled_idx]))
    ensure(len(lab_groups) == budget and len(labeled_idx) == 32 * budget and
           all(np.sum(group[labeled_idx] == g) == 32 for g in lab_groups),
           f"Subconjunto etiquetado incompleto: {p}")
    ensure(sorted(lab_groups) == signature["labeled_ids"], f"Firma L incompatible: {p}")
    ensure(idx.shape == mu.shape == scale.shape == (1024,) and len(np.unique(idx)) == 1024
           and (scale > 0).all() and np.isfinite(mu).all(), f"Top-K/escalado invalido: {p}")
    ensure(set(truth[g] for g in lab_groups) == set(range(5)), f"Missing labeled classes: {p}")
    check_reports.append((seed, fold, budget, lab_groups, p, sha256(pre)))
    return lab_groups, p, sha256(pre)

def audit():
    began = time.perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    checks = []
    validate_scripts(checks)
    source, y, group, truth = load_reference()
    source_hash = sha256(source)
    for d, key, expected in ((DIR15, "completed_fold_models", 300), (DIR16, "models_completed", 375)):
        status_file = d / "estado_ejecucion.json"
        ensure(status_file.is_file(), f"Missing {status_file}")
        status = json_read(status_file)
        ensure(status[key] == expected and status["source_sha256"] == source_hash,
               f"Estado o dataset de origen incompatible: {status_file}")
    checks.append({"check": "Status of scripts 15 and 16 and input hash", "status": "OK", "detail": "300+375 jobs reported"})
    predictions = defaultdict(dict)
    folds_test = {}
    records = []
    assignments = []
    assignments_csv = DIR15 / "asignaciones_multisemilla.csv"
    ensure(assignments_csv.is_file(), f"Missing assignment manifest: {assignments_csv}")
    with open(assignments_csv, encoding="utf-8-sig", newline="") as fh:
        assign_rows = list(csv.DictReader(fh))
    manifest = defaultdict(lambda: defaultdict(set))
    for row in assign_rows:
        key = (int(row["seed"]), int(row["fold"]), int(row["budget"]))
        gid = int(row["experiment_id"])
        ensure(int(row["class_id"]) == truth[gid], f"Clase incorrecta en manifiesto {key}/{gid}")
        manifest[key][row["role"]].add(gid)
    for seed in SEEDS:
        for fold in range(1, 6):
            for budget in BUDGETS:
                L, folder15, pre_hash = load_assignment(DIR15, group, truth, seed, fold, budget,
                                                        assignments, source_hash)
                folder16 = DIR16 / f"seed_{seed:03d}" / f"fold_{fold:02d}" / f"L_{budget:02d}"
                key = (seed, fold, budget)
                part = manifest[key]
                ensure(set(part) == {"labeled", "unlabeled", "validation", "test"},
                       f"Roles faltantes en manifiesto: {key}")
                ensure([len(part[k]) for k in ("labeled", "unlabeled", "validation", "test")]
                       == [budget, 39-budget, 13, 13], f"Tamanos del manifiesto incorrectos: {key}")
                ensure(part["labeled"] == L, f"L distinto del manifiesto: {key}")
                ensure(len(set.union(*part.values())) == 65 and
                       sum(map(len, part.values())) == 65, f"Fuga entre particiones: {key}")
                for method in METHODS15 + METHODS16:
                    if method in METHODS15:
                        report_file = folder15 / f"FINAL_{method}.json"
                        pred_file = folder15 / f"FINAL_{method}.npz"
                    else:
                        report_file = folder16 / f"{method}.json"
                        pred_file = folder16 / f"{method}.npz"
                    ensure(report_file.is_file() and pred_file.is_file(), f"Missing result: {report_file}")
                    report = json_read(report_file)
                    sig = report["signature"]
                    ensure(report["status"] == "completed" and report["pred_sha256"] == sha256(pred_file),
                           f"Result changed or incomplete: {report_file}")
                    ensure(sig["seed"] == seed and sig["fold"] == fold and sig["budget"] == budget
                           and sig["method"] == method and sig["source_sha256"] == source_hash
                           and sig["labeled_ids"] == sorted(L), f"Firma incorrecta: {report_file}")
                    if method in METHODS16:
                        ensure(sig["preprocess_sha256"] == pre_hash,
                               f"Preprocesamiento de 16 diferente del 15: {report_file}")
                    ids, yt, yp, idx_test = load_prediction(pred_file, y, group, truth)
                    test_ids = set(map(int, ids))
                    ensure(test_ids == part["test"], f"Test predicho diferente al manifiesto: {report_file}")
                    ensure(not (L & test_ids), f"Fuga de grupos L/test: {report_file}")
                    if key in folds_test:
                        ensure(folds_test[key] == test_ids, f"Test distinto entre metodos: {key}")
                    else:
                        folds_test[key] = test_ids
                    metric = macro_f1(yt, yp)
                    ensure(abs(metric - float(report["test"]["macro_f1"])) < 1e-10,
                           f"Macro-F1 no reproduce JSON: {report_file}")
                    val_file = (folder15 / f"VALID_{method}.json" if method in METHODS15
                                else folder16 / f"{method}_validation.json")
                    ensure(val_file.exists(), f"Missing validation audit: {val_file}")
                    val_report = json_read(val_file)
                    valid = [r for r in val_report["trials"] if "validation" in r]
                    ensure(len(valid) > 0, f"No valid models: {val_file}")
                    best = max(valid, key=lambda r: (r["validation"]["macro_f1"],
                                                      r["validation"]["accuracy"],
                                                      -r.get("config_id", r.get("id", 0))))
                    ensure(best["config"] == report["selected_config"],
                           f"No coincide seleccion validacion: {report_file}")
                    lookup = predictions[(seed, budget, method)]
                    for gid, actual, estimated in zip(ids, yt, yp):
                        ensure(int(gid) not in lookup, f"Prediccion duplicada: {seed}/{budget}/{method}/{gid}")
                        lookup[int(gid)] = (int(actual), int(estimated))
                    records.append({"seed": seed, "fold": fold, "budget": budget, "method": method,
                                    "macro_f1": metric, "pseudo_acquisitions": report.get("pseudo_acquisitions", ""),
                                    "validation_macro_f1": float(report["validation"]["macro_f1"])})
    
    for fold in range(1, 6):
        canonical = folds_test[(SEEDS[0], fold, BUDGETS[0])]
        ensure(all(folds_test[(s, fold, b)] == canonical for s in SEEDS for b in BUDGETS),
               f"Test externo cambia: fold {fold}")
    ensure(len(set.union(*(folds_test[(SEEDS[0], f, BUDGETS[0])] for f in range(1,6)))) == 65,
           "External tests do not cover 65 acquisitions")
    for seed, fold, budget, labeled, folder, prehash in assignments:
        if budget != 12:
            prev = next(v[3] for v in assignments if v[0] == seed and v[1] == fold and v[2] == (12 if budget == 16 else 16))
            ensure(prev < labeled, f"No anidamiento L: {seed}/{fold}/{budget}")
    checks.append({"check": "Particiones, anidamiento, test y firmas por trabajo", "status": "OK",
                   "detail": "675 modelos verificados (300 del 15, 375 del 16)"})
    checks.append({"check": "Macro-F1 y seleccion mediante validacion", "status": "OK",
                   "detail": "Metricas reproducidas desde predicciones, configuracion coincide con mejor validacion"})
    out_oof = []
    for (seed, budget, method), lookup in sorted(predictions.items()):
        ensure(len(lookup) == 65 and set(lookup) == set(truth),
               f"OOF incompleto {seed} {budget} {method}")
        arr = np.array([lookup[gid] for gid in sorted(truth)], dtype=int)
        out_oof.append({"seed":seed,"budget":budget,"method":method,
                        "macro_f1":macro_f1(arr[:,0],arr[:,1]),
                        "accuracy":float(np.mean(arr[:,0] == arr[:,1]))})
    
    
    rng = np.random.default_rng(20261117)
    ids_sorted = sorted(truth)
    pair_rows = []
    for budget in BUDGETS:
        for ssl, control in PAIRINGS:
            deltas = []
            matrix_ssl = []
            matrix_control = []
            for seed in SEEDS:
                pa = predictions[(seed,budget,ssl)]
                pb = predictions[(seed,budget,control)]
                aa = np.array([pa[g] for g in ids_sorted], dtype=int)
                bb = np.array([pb[g] for g in ids_sorted], dtype=int)
                ensure(np.array_equal(aa[:,0], bb[:,0]), "Ground-truth values differ in comparison")
                deltas.append(macro_f1(aa[:,0],aa[:,1])-macro_f1(bb[:,0],bb[:,1]))
                matrix_ssl.append(aa[:,1]); matrix_control.append(bb[:,1])
            a = np.array(matrix_ssl); b = np.array(matrix_control)
            actual = np.array([truth[g] for g in ids_sorted])
            boot=[]
            for i in range(2000):
                
                draw=np.concatenate([rng.choice(np.flatnonzero(actual == c),
                                                size=int(np.sum(actual == c)), replace=True)
                                     for c in range(5)])
                boot.append(float(np.mean([macro_f1(actual[draw],a[j,draw])-
                                           macro_f1(actual[draw],b[j,draw]) for j in range(5)])))
            ds=np.array(deltas)
            lo,hi=np.quantile(boot,[.025,.975])
            pair_rows.append({"budget":budget,"method":ssl,"control":control,
                              "delta_mean":float(ds.mean()),"delta_sd_between_seeds":float(ds.std(ddof=1)),
                              "positive_seeds":int((ds>1e-12).sum()),
                              "ties":int((np.abs(ds)<=1e-12).sum()),
                              "negative_seeds":int((ds < -1e-12).sum()),
                              "bootstrap_95pct_lower_conditional":float(lo),
                              "bootstrap_95pct_upper_conditional":float(hi)})
    
    agreement=[]
    for budget in BUDGETS:
        matches=[]
        for seed in SEEDS:
            p1=predictions[(seed,budget,"co_supervised")]
            p2=predictions[(seed,budget,"svm_rbf")]
            matches.extend(int(p1[g][1] == p2[g][1]) for g in ids_sorted)
        agreement.append({"budget":budget,"same_predictions_fraction":float(np.mean(matches)),
                          "n_predictions":len(matches)})
    save_csv(OUT/"17_resultados_oof_recalculados.csv",out_oof)
    save_csv(OUT/"17_diferencias_pareadas_bootstrap.csv",pair_rows)
    save_csv(OUT/"17_resultados_fold_auditados.csv",records)
    save_csv(OUT/"17_acuerdo_controles.csv",agreement)
    save_csv(OUT/"17_verificaciones.csv",checks)
    report={"status":"COMPLETED_WITH_CAVEATS", "source_sha256":source_hash,
            "n_models_audited":len(records), "n_oof_rows":len(out_oof),
            "paired_comparisons":len(pair_rows),
            "bootstrap_method":"Resampling IDs of 65 acquisitions jointly across five seeds, conditional descriptive interval",
            "limitations":["Five seeds share the same 65-acquisition test population and are not independent cohorts",
                           "Training-label budget excludes 13 labeled validation acquisitions per fold",
                           "Test utilizado en proyectos previos: no completamente ciego",
                           "Co-Training 2 vistas de 512 atributos vs SVM unico de 1024: solo comparar co_ssl con co_supervised como control principal",
                           "Tri-Training adaptado, no implementacion canonica",
                           "Does not establish generalization beyond the dataset or novelty relative to the literature",
                           "Static code audit does not prove universal absence of leakage or exact conceptual equivalence"],
            "duration_seconds":round(time.perf_counter()-began,3),
            "outputs":["17_resultados_oof_recalculados.csv","17_diferencias_pareadas_bootstrap.csv",
                       "17_resultados_fold_auditados.csv","17_acuerdo_controles.csv","17_verificaciones.csv"]}
    save_json(OUT/"17_informe_final.json",report)
    print("\n"+"="*75)
    print("AUDIT COMPLETED: ", len(records), "models,", len(out_oof), "OOF results")
    print("="*75)
    for row in pair_rows:
        print(f'L={row["budget"]:2d} {row["method"]:19s} vs {row["control"]:15s} '
              f'delta={row["delta_mean"]:+.4f} | +/=/−={row["positive_seeds"]}/{row["ties"]}/{row["negative_seeds"]} '
              f'| IC descriptivo [{row["bootstrap_95pct_lower_conditional"]:+.4f}, {row["bootstrap_95pct_upper_conditional"]:+.4f}]')
    print("\nWARNING: Confidence intervals are conditional on the same 65 acquisitions, not five independent samples.")
    print("Results:",OUT)
    print(f'Tiempo total: {report["duration_seconds"]:.2f} s')

if __name__ == "__main__":
    try:
        audit()
    except Exception as exc:
        print("[AUDITORIA DETENIDA]",type(exc).__name__,str(exc))
        raise
