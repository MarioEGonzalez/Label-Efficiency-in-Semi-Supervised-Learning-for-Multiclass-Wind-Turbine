"""Generate manuscript tables and result figures."""


from __future__ import annotations
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, ConfusionMatrixDisplay)
from sklearn.metrics.pairwise import euclidean_distances
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "11_auditoria_final_articulo"
SENS = ROOT / "12_sensibilidad_representaciones"
DIR15 = ROOT / "08_robustez_multisemilla"
DIR16 = ROOT / "09_ssl_comparacion_equitativa"
SOURCE = ROOT / "03_representaciones" / "01_welch_psd" / "03_welch_psd_2080.npz"
OUT = ROOT / "13_figuras_resultados_ieee"
OUT.mkdir(parents=True, exist_ok=True)

BUDGETS = (12, 16, 20)
SEEDS = (11, 22, 33, 44, 55)
METHODS = ("svm_rbf", "svm_self_training", "extratrees", "label_spreading",
           "et_self", "tri_supervised", "tri_ssl", "co_supervised", "co_ssl")
PAIRS = (("svm_self_training", "svm_rbf"),
         ("et_self", "extratrees"),
         ("tri_ssl", "tri_supervised"),
         ("co_ssl", "co_supervised"))
LABELS = ["Healthy", "Fault 1", "Fault 2", "Fault 3", "Fault 4"]
DISPLAY = {"svm_rbf":"SVM-RBF", "svm_self_training":"SVM Self-Training",
           "extratrees":"ExtraTrees", "label_spreading":"Label Spreading",
           "et_self":"ET Self-Training", "tri_supervised":"Tri-Supervised",
           "tri_ssl":"Tri-SSL", "co_supervised":"Co-Supervised", "co_ssl":"Co-SSL"}






PASTEL_METHOD = {
    "svm_rbf": "#6A9FD3",          
    "svm_self_training": "#E59B76",
    "extratrees": "#7CB89D",       
    "label_spreading": "#D98FA1",  
    "et_self": "#AB9AD3",          
    "tri_supervised": "#C8B477",   
    "tri_ssl": "#82BDCB",          
    "co_supervised": "#B5A9A0",   
    "co_ssl": "#B5B968",          
}
PASTEL_CLASSES = ("#82AFD8", "#E9AB8A", "#91C7AA", "#B8A3DC", "#E1BF81")
PASTEL_REP = {"welch": "#6A9FD3", "fft": "#E59B76", "stft": "#7CB89D"}
CMAP_CONFUSION = LinearSegmentedColormap.from_list(
    "confusion_pastel", ["#FCFCFF", "#DCEBF7", "#A7CBE8", "#679ECA"]
)
CMAP_DISTANCE = LinearSegmentedColormap.from_list(
    "distance_pastel", ["#F5F2FB", "#C7B6E3", "#8DBED5", "#74AF9B"]
)
FONT_BASE = 16
FONT_TITLE = 19
FONT_SUPTITLE = 21
FONT_LEGEND = 16
FONT_TICKS = 15
FONT_MATRIX_VALUES = 17
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": FONT_BASE,
    "axes.titlesize": FONT_TITLE,
    "axes.labelsize": 18,
    "xtick.labelsize": FONT_TICKS,
    "ytick.labelsize": FONT_TICKS,
    "legend.fontsize": FONT_LEGEND,
    "figure.titlesize": FONT_SUPTITLE,
    "axes.edgecolor": "#555D67",
    "text.color": "#263340",
    "axes.labelcolor": "#263340",
    "xtick.color": "#263340",
    "ytick.color": "#263340",
    "grid.color": "#CBD2DA",
    "grid.alpha": 0.45,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def ensure(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_csv(file, cols):
    ensure(file.is_file(), f"Missing audited file: {file}")
    frame = pd.read_csv(file, encoding="utf-8-sig")
    ensure(set(cols).issubset(frame.columns), f"Columnas faltantes en {file}: {set(cols)-set(frame.columns)}")
    return frame


def savefig(fig, stem):
    fig.savefig(OUT / (stem + ".png"), dpi=350, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(OUT / (stem + ".pdf"), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def fmt(x):
    return f"{x:.4f}"


def oof_path(seed, fold, budget, method):
    folder = (DIR15 if method in METHODS[:4] else DIR16) / f"seed_{seed:03d}" / f"fold_{fold:02d}" / f"L_{budget:02d}"
    filename = f"FINAL_{method}.npz" if method in METHODS[:4] else f"{method}.npz"
    return folder / filename


def get_predictions(seed, budget, method, expected_macro=None):
    """Read five existing fold NPZs: unique held-out acquisition predictions."""
    records = []
    for fold in range(1, 6):
        path = oof_path(seed, fold, budget, method)
        ensure(path.is_file(), f"Missing OOF prediction: {path}")
        with np.load(path, allow_pickle=False) as z:
            gid, truth, pred = (np.asarray(z[k], dtype=int) for k in ("ids", "truth", "pred"))
        ensure(len(gid) == 13 and len(np.unique(gid)) == 13, f"Expected 13 acquisitions: {path}")
        for g, t, p in zip(gid, truth, pred):
            records.append((int(g), int(t), int(p)))
    df = pd.DataFrame(records, columns=["acquisition", "truth", "pred"]).sort_values("acquisition")
    ensure(len(df) == df.acquisition.nunique() == 65, "OOF must contain 65 unique acquisitions")
    ensure(set(df.truth) == set(range(5)) and set(df.pred).issubset(set(range(5))), "Invalid class counts")
    score = f1_score(df.truth, df.pred, labels=list(range(5)), average="macro", zero_division=0)
    if expected_macro is not None:
        ensure(np.isclose(score, expected_macro, atol=1e-10),
               f"Macro-F1 recomputado ({score}) != auditoria ({expected_macro}) para {method}/{budget}/{seed}")
    return df


def latex_escape(text):
    return str(text).replace("_", "\\_")


def save_latex_table(summary):
    lines = [r"\begin{table*}[!t]", r"\caption{Acquisition-level out-of-fold macro-F1 across five label-assignment seeds (mean $\pm$ SD).}",
             r"\label{tab:overall_classification_results}", r"\centering", r"\small",
             r"\begin{tabular}{lccc}", r"\toprule",
             r"Method & $L=12$ & $L=16$ & $L=20$ \\", r"\midrule"]
    for method in METHODS:
        vals = []
        for b in BUDGETS:
            x = summary.loc[(summary.method == method) & (summary.budget == b)].iloc[0]
            vals.append(f"{x.f1_mean:.4f} $\\pm$ {x.f1_sd:.4f}")
        lines.append(f"{latex_escape(DISPLAY[method])} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\end{table*}"]
    (OUT / "19_tabla_principal_overleaf.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_confusions(lookup, winners):
    """One representative seed per budget, chosen by nearest-to-mean score, not best seed."""
    all_rows = []
    representative = {}
    for b in BUDGETS:
        method = winners[b]
        series = lookup[(lookup.budget == b) & (lookup.method == method)].copy()
        mu = series.macro_f1.mean()
        series["distance_to_mean"] = (series.macro_f1 - mu).abs()
        chosen = series.sort_values(["distance_to_mean", "seed"]).iloc[0]
        seed = int(chosen.seed)
        representative[b] = {"seed": seed, "method": method, "macro_f1": float(chosen.macro_f1)}
        
        control = dict(PAIRS).get(method)
        shown = [method] + ([control] if control and control != method else [])
        fig, axs = plt.subplots(1, len(shown), figsize=(8.4 * len(shown), 7.3))
        axs = np.atleast_1d(axs)
        for ax, m in zip(axs, shown):
            ref = lookup[(lookup.seed == seed) & (lookup.budget == b) & (lookup.method == m)].iloc[0]
            df = get_predictions(seed, b, m, expected_macro=float(ref.macro_f1))
            cm = confusion_matrix(df.truth, df.pred, labels=list(range(5)))
            ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(
                ax=ax, cmap=CMAP_CONFUSION, values_format="d", colorbar=False, xticks_rotation=35,
                text_kw={"fontsize": FONT_MATRIX_VALUES, "fontweight": "semibold"})
            ax.set_title(f"{DISPLAY[m]} | L={b}, seed={seed}\nOOF Macro-F1={ref.macro_f1:.4f}", pad=22)
            ax.tick_params(axis="both", labelsize=FONT_TICKS)
            ax.set_xlabel("Predicted label", fontsize=18, labelpad=10)
            ax.set_ylabel("True label", fontsize=18, labelpad=10)
            for i in range(5):
                for j in range(5):
                    all_rows.append({"budget":b, "seed":seed, "method":m,
                                     "true_class":i, "predicted_class":j, "count":int(cm[i,j])})
        fig.suptitle("Held-out acquisition predictions (65 acquisitions)", y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=3.2)
        savefig(fig, f"19_confusion_ganador_L{b}")
    pd.DataFrame(all_rows).to_csv(OUT / "19_matrices_confusion.csv", index=False)
    return representative


def plot_geometry(representative):
    """Visualize held-out fold-1 test windows; PCA fitted ONLY to labeled TRAIN windows.

    Important: these are INPUT features, not an SVM/SSL learned embedding.
    """
    if not SOURCE.is_file():
        print("[GEOMETRY SKIPPED] Welch NPZ missing:", SOURCE)
        return {"generated": False, "reason": "source Welch NPZ unavailable"}
    with np.load(SOURCE, allow_pickle=False) as z:
        X = np.asarray(z["X_welch"], dtype=np.float64)
        y = np.asarray(z["y_windows"], dtype=int)
        groups = np.asarray(z["group_ids"], dtype=int)
    ensure(X.shape == (2080, 6168) and y.shape == groups.shape == (2080,), "Unexpected input dimensions")
    ensure(np.isfinite(X).all(), "Welch contiene valores no finitos")
    geometry_rows, separation_rows, geometry_info = [], [], []
    for b in BUDGETS:
        seed = representative[b]["seed"]
        pre = DIR15 / f"seed_{seed:03d}" / "fold_01" / f"L_{b:02d}" / "preprocessing.npz"
        winner_pred = oof_path(seed, 1, b, representative[b]["method"])
        if not pre.is_file() or not winner_pred.is_file():
            print("[GEOMETRY SKIPPED] Preprocessing or predictions missing:", pre, winner_pred)
            geometry_info.append({"budget":b, "generated":False, "reason":"missing preprocessing or predictions"})
            continue
        with np.load(pre, allow_pickle=False) as z:
            selected = np.asarray(z["idx"], dtype=int)
            mu = np.asarray(z["mu"], dtype=np.float64)
            scale = np.asarray(z["scale"], dtype=np.float64)
            L = np.asarray(z["labeled_idx"], dtype=int)
        with np.load(winner_pred, allow_pickle=False) as z:
            T = np.asarray(z["test_window_idx"], dtype=int)
        ensure(selected.shape == mu.shape == scale.shape == (1024,), "TopK incompatible")
        ensure(len(T) == 416 and len(np.unique(groups[T])) == 13 and len(L) == 32*b,
               "Incorrect window count")
        ensure(set(groups[L]).isdisjoint(set(groups[T])), "Acquisition leakage L/test")
        ensure((scale > 0).all(), "Scale invalido")
        ZL = (X[L][:,selected] - mu) / scale
        ZT = (X[T][:,selected] - mu) / scale
        ensure(np.isfinite(ZL).all() and np.isfinite(ZT).all(), "No finitos")
        pca = PCA(n_components=3, svd_solver="full")
        pca.fit(ZL)
        projected = pca.transform(ZT)
        
        fig, ax = plt.subplots(figsize=(12, 8.5))
        for cls in range(5):
            sub = y[T] == cls
            ax.scatter(projected[sub,0],projected[sub,1],s=38,alpha=0.7,
                       color=PASTEL_CLASSES[cls], label=LABELS[cls], edgecolors="none")
            ax.scatter(np.mean(projected[sub,0]),np.mean(projected[sub,1]),s=260,marker="X",
                       color=PASTEL_CLASSES[cls],edgecolors="#344054",linewidths=1.2)
        ax.set(xlabel="PC1",ylabel="PC2",title=f"Welch Top-1024 | Fold 1 TEST | L={b}, seed={seed}\nPCA fit on labeled training only")
        ax.legend(ncol=3,fontsize=FONT_LEGEND, frameon=True,
                  loc="upper center", bbox_to_anchor=(0.5, -0.15))
        ax.grid(alpha=.25)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        savefig(fig, f"19_scatter_2d_L{b}")
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(projection="3d")
        for cls in range(5):
            sub = y[T] == cls
            ax.scatter(*projected[sub,:3].T,s=38,alpha=.72,
                       color=PASTEL_CLASSES[cls],label=LABELS[cls],depthshade=False)
            center = np.mean(projected[sub,:3],axis=0)
            ax.scatter(*center,s=250,marker="X",color=PASTEL_CLASSES[cls],
                       edgecolor="#344054",linewidth=1.2,depthshade=False)
        ax.set(xlabel="PC1",ylabel="PC2",zlabel="PC3",
               title=f"Welch Top-1024 | Fold 1 TEST | L={b}, seed={seed}")
        ax.legend(fontsize=FONT_LEGEND, ncol=3, loc="upper center",
                  bbox_to_anchor=(0.5, -0.04), frameon=True)
        ax.tick_params(labelsize=FONT_TICKS)
        fig.subplots_adjust(bottom=0.18, top=0.90)
        savefig(fig, f"19_scatter_3d_L{b}")
        centers = np.vstack([ZT[y[T] == c].mean(axis=0) for c in range(5)])
        D = euclidean_distances(centers)
        radii = np.array([np.linalg.norm(ZT[y[T] == c] - centers[c], axis=1).mean() for c in range(5)])
        for i in range(5):
            separation_rows.append({"budget":b,"seed":seed,"class":LABELS[i],
                                    "n_windows_test":int(sum(y[T]==i)),
                                    "n_acquisitions_test":int(len(np.unique(groups[T][y[T]==i]))),
                                    "mean_distance_to_class_centroid_1024d":float(radii[i])})
            for j in range(5):
                geometry_rows.append({"budget":b,"seed":seed,"class_i":LABELS[i],
                                      "class_j":LABELS[j],"centroid_distance_1024d":float(D[i,j])})
        fig, ax = plt.subplots(figsize=(10, 8.5))
        im = ax.imshow(D,cmap=CMAP_DISTANCE)
        ax.set_xticks(range(5),LABELS,rotation=35,ha="right")
        ax.set_yticks(range(5),LABELS)
        for i in range(5):
            for j in range(5):
                ax.text(j,i,f"{D[i,j]:.1f}",ha="center",va="center",
                        color="#223041",fontsize=FONT_MATRIX_VALUES, fontweight="semibold")
        ax.set_title(f"Euclidean centroid distances | 1024D | Fold 1 TEST | L={b}")
        cbar = fig.colorbar(im,ax=ax,label="Euclidean distance (standardized feature units)",
                            fraction=0.052, pad=0.035)
        cbar.ax.tick_params(labelsize=FONT_TICKS)
        fig.tight_layout()
        savefig(fig,f"19_centroides_distancias_L{b}")
        between = D[np.triu_indices(5,1)]
        within = float(np.mean(radii))
        geometry_info.append({"budget":b,"generated":True,"seed":seed,"fold":1,
                              "explained_variance_3pc":float(pca.explained_variance_ratio_.sum()),
                              "mean_interclass_centroid_distance_1024d":float(between.mean()),
                              "mean_within_class_radius_1024d":within,
                              "between_over_within_ratio":float(between.mean()/within) if within>0 else None,
                              "warning":"Test fold contains only one acquisition per fault; centroid and dispersion may not represent class population"})
    if geometry_rows:
        pd.DataFrame(geometry_rows).to_csv(OUT / "19_distancias_centroides_1024d.csv",index=False)
        pd.DataFrame(separation_rows).to_csv(OUT / "19_dispersion_intraclase_1024d.csv",index=False)
    return {"generated":bool(geometry_rows),"by_budget":geometry_info}


def main():
    print("IEEE Access Script 19 | Read-only access to previously saved predictions and preprocessing")
    raw = load_csv(AUDIT / "17_resultados_oof_recalculados.csv",
                   ("seed","budget","method","macro_f1","accuracy"))
    raw = raw[raw.budget.isin(BUDGETS)].copy()
    ensure(len(raw)==135 and not raw.duplicated(["seed","budget","method"]).any(),
           "Expected exactly 135 OOF records: 5 seeds x 3 budgets x 9 methods")
    ensure(set(raw.method)==set(METHODS) and set(raw.seed)==set(SEEDS), "Unexpected methods or seeds")
    summary = raw.groupby(["budget","method"]).agg(
        f1_mean=("macro_f1","mean"),f1_sd=("macro_f1","std"),
        acc_mean=("accuracy","mean"),acc_sd=("accuracy","std")
    ).reset_index()
    summary.to_csv(OUT/"19_tabla_principal_9_metodos.csv",index=False,float_format="%.10g")
    save_latex_table(summary)
    
    
    winners = {}
    co_winners = {}
    for b in BUDGETS:
        sub = summary[summary.budget == b]
        max_f1 = float(sub.f1_mean.max())
        tied = sub[np.isclose(sub.f1_mean, max_f1, rtol=0, atol=1e-12)].method.tolist()
        co_winners[int(b)] = tied
        winners[int(b)] = ("svm_rbf" if "svm_rbf" in tied else sorted(tied)[0])
    winner_summary = summary[(summary.apply(lambda r: r.method == winners[int(r.budget)],axis=1))]
    winner_summary.to_csv(OUT/"19_ganadores_por_presupuesto.csv",index=False)
    print("\nMEJORES POR PRESUPUESTO (incluye empates):", co_winners)
    print("REPRESENTATIVE FOR FIGURES (5-seed mean, Macro-F1):")
    print(winner_summary[["budget","method","f1_mean","f1_sd"]].to_string(index=False))
    fig,ax=plt.subplots(figsize=(15,9.2))
    for m in METHODS:
        s=summary[summary.method==m].sort_values("budget")
        ax.errorbar(s.budget,s.f1_mean,yerr=s.f1_sd,marker="o",capsize=3,
                    linewidth=3.0 if m in ("svm_rbf","svm_self_training","co_ssl") else 2.4,
                    markersize=10, elinewidth=2.0, color=PASTEL_METHOD[m],
                    alpha=1, label=DISPLAY[m])
    ax.set(xlabel="Labeled acquisitions",ylabel="OOF Macro-F1 (mean ± SD)",title="Label-efficiency across nine classifiers")
    ax.set_xticks(BUDGETS)
    ax.set_ylim(0,1.05)
    ax.grid(alpha=.25)
    ax.legend(ncol=3,fontsize=FONT_LEGEND,loc="lower center",
              bbox_to_anchor=(0.5, -0.38), frameon=True)
    fig.subplots_adjust(bottom=0.34, top=0.9)
    savefig(fig,"19_curvas_eficiencia_etiquetas")

    paired=load_csv(AUDIT / "17_diferencias_pareadas_bootstrap.csv",
                    ("budget","method","control","delta_mean","bootstrap_95pct_lower_conditional","bootstrap_95pct_upper_conditional","positive_seeds","negative_seeds"))
    paired=paired[[ (str(r.method),str(r.control)) in PAIRS for r in paired.itertuples() ]].copy()
    paired.to_csv(OUT/"19_pares_bootstrap.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(21,8.2),sharey=True)
    for ax,b in zip(axes,BUDGETS):
        s=paired[paired.budget==b].set_index("method").reindex([p[0] for p in PAIRS])
        x=s.delta_mean.to_numpy(dtype=float)
        low=s.bootstrap_95pct_lower_conditional.to_numpy(dtype=float)
        high=s.bootstrap_95pct_upper_conditional.to_numpy(dtype=float)
        ypos=np.arange(4)
        for i in range(len(ypos)):
            ax.errorbar(x[i], ypos[i], xerr=[[x[i]-low[i]], [high[i]-x[i]]],
                        fmt="o", capsize=6, markersize=10, elinewidth=2.5,
                        color=PASTEL_METHOD[PAIRS[i][0]])
        ax.axvline(0,color="black",linestyle="--",linewidth=.9)
        ax.set(yticks=ypos,yticklabels=[DISPLAY[p[0]] for p in PAIRS],
               xlabel="SSL - supervised Macro-F1",title=f"L={b}")
        ax.tick_params(axis="both",labelsize=FONT_TICKS)
        ax.grid(axis="x",alpha=.25)
    fig.suptitle("Paired differences and conditional 95% bootstrap intervals")
    fig.tight_layout(rect=(0,0,1,0.91), w_pad=3.5)
    savefig(fig,"19_diferencias_pareadas_bootstrap")

    sens=load_csv(SENS/"18_resumen_comparativo.csv",
                  ("representation","budget","method","macro_f1_mean","macro_f1_sd"))
    sens.to_csv(OUT/"19_tabla_sensibilidad_fft_stft_welch.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(18,8),sharey=True)
    for ax,method in zip(axes,("svm_rbf","svm_self_training")):
        for rep in ("welch","fft","stft"):
            s=sens[(sens.method==method)&(sens.representation==rep)].sort_values("budget")
            ax.errorbar(s.budget,s.macro_f1_mean,yerr=s.macro_f1_sd,marker="o",
                        capsize=5, markersize=10, linewidth=3, elinewidth=2,
                        color=PASTEL_REP[rep],label=rep.upper())
        ax.set(xticks=BUDGETS,xlabel="Labeled acquisitions",title=DISPLAY[method],ylim=(0,1.03))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("OOF Macro-F1 (mean ± SD)")
    axes[1].legend(fontsize=FONT_LEGEND, loc="lower right", frameon=True)
    fig.suptitle("Spectral representation sensitivity")
    fig.tight_layout(rect=(0,0,1,0.91),w_pad=3.5)
    savefig(fig,"19_sensibilidad_representaciones")

    
    preds_ok = all(oof_path(int(s),int(f),int(b),m).is_file()
                   for b in BUDGETS for s in SEEDS for f in range(1,6) for m in set(winners.values()))
    representative=None
    if preds_ok:
        representative=render_confusions(raw,winners)
        geometry=plot_geometry(representative)
    else:
        print("[NO DISPONIBLES] Predicciones NPZ individuales: se omiten matrices de confusion y geometria.")
        geometry={"generated":False,"reason":"missing per-fold predictions NPZ"}
    report={"top_tied_methods":{str(k):v for k,v in co_winners.items()},
            "representative_winners":{str(k):v for k,v in winners.items()},
            "representative_seed_for_confusion":representative,
            "geometry":geometry,
            "data_scope":"Same 65 acquisition cohort tested across five seeds; not independent replications",
            "notes":["No classifiers retrained", "PCA visualization fitted only on labeled training fold-1 observations",
                     "Centroids calculated in original 1024-dimensional standardized feature space on held-out fold-1 TEST windows",
                     "Selecting a winner from test OOF results is descriptive; not an independent evaluation of a selected model"]}
    (OUT/"19_manifiesto.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\nResultados guardados en:",OUT)
    print("Main figures: label efficiency, bootstrap, sensitivity; LaTeX table.")
    print("Confusion matrices:","SI" if representative else "NO - NPZ files missing")
    print("Geometric visualizations:","YES" if geometry["generated"] else "NO - inspect manifest")


if __name__=="__main__":
    main()
