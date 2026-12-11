# Multiclass Wind Turbine Rotor Imbalance Diagnosis — Reproducibility Code

Python code supporting the IEEE Access manuscript *Label Efficiency in Semi-Supervised Learning for Multiclass Wind Turbine Rotor Imbalance Diagnosis Using Vibration-Based Features*.

## Overview

The study uses 65 vibration acquisitions: 45 healthy recordings and five recordings for each of four rotor imbalance classes. Each acquisition contains 102,400 samples from 24 acceleration channels. The analysis uses 32 non-overlapping windows per acquisition, log-Welch power spectral density features, acquisition-grouped evaluation, and supervised and semi-supervised classifiers.

## Repository structure

- `scripts/`: data preparation, classification, diagnostics, and reproducibility checks.
- `data/raw/`: location for locally obtained experimental recordings; raw data are not distributed here.
- `requirements.txt`: Python dependencies.
- `MANIFEST.json`: script descriptions and SHA-256 checksums.
- `DATA_AND_CODE_AVAILABILITY.tex`: manuscript availability statement; replace the GitHub URL placeholder after publication.
- `LICENSE`: MIT License for repository code.

## Dataset

Original recordings: *Replication Data for: Detection of wind turbine rotor imbalance using unsupervised output-only vibration data analysis*, CORA Repositori de Dades de Recerca: https://doi.org/10.34810/data2304.

Download the dataset separately and comply with the dataset record's access and reuse conditions. Place authorized local copies under `data/raw/`. The original raw recordings, intermediate NPZ files, and previously generated numerical results are not included in this repository package.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Programs

| Script | Purpose | Category |
|---|---|---|
| [`01_consolidar_originales_npz.py`](scripts/01_consolidar_originales_npz.py) | Consolidate original experimental acquisitions into NPZ. | preprocessing |
| [`02_generar_ventanas.py`](scripts/02_generar_ventanas.py) | Segment each acquisition into 32 non-overlapping windows. | preprocessing |
| [`03_extraer_welch_psd.py`](scripts/03_extraer_welch_psd.py) | Extract Welch spectral features from vibration windows. | preprocessing |
| [`07_generar_particiones.py`](scripts/07_generar_particiones.py) | Generate acquisition-grouped data partitions. | preprocessing |
| [`08_seleccion_topk_escalado.py`](scripts/08_seleccion_topk_escalado.py) | Select ANOVA-ranked features and apply leakage-safe scaling. | preprocessing |
| [`13_experimento_eficiencia_etiquetas.py`](scripts/13_experimento_eficiencia_etiquetas.py) | Evaluate supervised and semi-supervised learning with limited labels. | historical |
| [`14_ampliacion_clasificadores.py`](scripts/14_ampliacion_clasificadores.py) | Evaluate additional classifiers and supervised controls. | historical |
| [`15_robustez_multisemilla.py`](scripts/15_robustez_multisemilla.py) | Run the primary five-seed, five-fold evaluation. | primary |
| [`16_comparacion_ssl_equitativa.py`](scripts/16_comparacion_ssl_equitativa.py) | Compare SSL committees against matched supervised controls. | primary |
| [`17_auditoria_final_articulo.py`](scripts/17_auditoria_final_articulo.py) | Audit predictions, metrics, and paired model comparisons. | audit |
| [`18_sensibilidad_representaciones.py`](scripts/18_sensibilidad_representaciones.py) | Compare FFT, STFT, and Welch feature representations. | supplementary |
| [`19_figuras_resultados_ieee.py`](scripts/19_figuras_resultados_ieee.py) | Generate manuscript tables and result figures. | visualization |
| [`20_auditoria_co_supervised.py`](scripts/20_auditoria_co_supervised.py) | Audit the agreement between Co-Supervised and SVM-RBF. | audit |
| [`20_presupuesto_total_equivalente.py`](scripts/20_presupuesto_total_equivalente.py) | Compare matched total annotation budgets of 25, 29, and 33. | supplementary |
| [`21_sensibilidad_etiquetas_sanas_fallas.py`](scripts/21_sensibilidad_etiquetas_sanas_fallas.py) | Evaluate healthy-versus-fault label allocation. | supplementary |
| [`22_auditoria_pseudoetiquetas.py`](scripts/22_auditoria_pseudoetiquetas.py) | Audit pseudo-label acceptance and correctness. | audit |
| [`23_composicion_conjunto_no_etiquetado_corregido.py`](scripts/23_composicion_conjunto_no_etiquetado_corregido.py) | Evaluate sensitivity to unlabeled-pool composition. | supplementary |

## Execution order

1. Prepare the original dataset using scripts `01`, `02`, and `03`.
2. Generate acquisition-grouped partitions and preprocessing artifacts using scripts `07` and `08`, where required by the selected experiment.
3. Run the primary comparison with scripts `15` and `16` and inspect the output with `17` and `22`.
4. Run representation analysis (`18`), generate figures (`19`), and perform complementary matched-budget, allocation, and unlabeled-composition experiments (`20`, `21`, and `23`).
5. Treat scripts `13` and `14` as historical development implementations rather than additional final experimental results.

Scripts may require intermediate artifacts produced by earlier runs. Inspect input constants and command-line arguments before execution. The supplementary studies use the same acquisition-grouped external evaluation, but not all studies use the same hyperparameter-selection protocol.

## Reproducibility scope

The scripts were checked for Python syntax, but a complete numerical reproduction was not performed as part of preparing this repository package. Numerical agreement with all manuscript tables and figures has therefore not been independently confirmed. The five label-selection seeds share the same original recordings and are not independent experimental replications.

Source-language filenames and output directory identifiers have been retained to preserve compatibility with existing artifacts and cross-script references. Program descriptions, documentation, and user-facing text are in English.

## License

Repository code is distributed under the MIT License. This does not change the original dataset's licensing conditions or grant rights to third-party material.
