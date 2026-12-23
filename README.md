# Span agreement against chance: code for the EduRABSA explanation study

This repository contains the code that produced the results of the paper
*Span agreement against chance: explaining aspect sentiment in student reviews*
(Binh Thanh Dang, Thi Phuong Thao Do, Le Nhat Duy). It trains aspect sentiment
classifiers on EduRABSA, explains them with SHAP, LIME and Integrated Gradients,
measures faithfulness by erasure against a random-ranking reference, scores the
agreement of each explanation with the annotated opinion span against its exact
chance level, and repeats the key measurements on the Coursera portion of OATS.

The result tables that the paper's numbers come from are included under
`analysis/tables/`. The corpora are not included: both are obtained from their
authors' distributions with `scripts/fetch_data.py` (see *Data*).

## Layout

```
absa_xai/                 the library: data, models, training, explainers, metrics, checks
absa_xai/config/          one YAML file per experiment (exact settings used for the paper)
scripts/                  experiment drivers (training, explanation, evaluation) and data download
analysis/<group>/         scripts that turn run outputs into the result tables
analysis/plotting/        figure scripts (read analysis/tables/ only)
analysis/tables/          the result tables used in the paper
data/checksums/           SHA-256 of every corpus file the code reads
MANIFEST.md               paper object -> table -> script -> modules
```

Run outputs are written to `runs/<experiment>/`, smoke runs and intermediate
files to `runs_smoke/`. Neither is distributed. A run directory that holds a
`DONE` file is complete, and the drivers refuse to write into it again; move or
delete the directory to repeat that run.

## Environment

- Python 3.12 (tested with 3.12.10) and PyTorch 2.13.0 with CUDA 12.6, on Windows 11
  with one NVIDIA RTX 3090 (24 GB). `requirements.txt` pins the CUDA 12.6 build of
  PyTorch; on another platform or CUDA version, install the matching PyTorch 2.13.0
  build first and then the rest of the file.
- Training a base-size encoder for one seed takes minutes. The full explanation
  audit on the test split (SHAP, LIME at 2,000 samples, IG at 50 or 500 steps,
  random references) takes many GPU-hours.
- The prompted-LLM baseline uses a local Ollama server with `qwen2.5:7b-instruct`
  and `llama3.1:8b`.

```
python -m venv .venv
.venv\Scripts\activate            # or: source .venv/bin/activate
pip install -r requirements.txt
set PYTHONPATH=%CD%               # or: export PYTHONPATH=$PWD
set CUBLAS_WORKSPACE_CONFIG=:4096:8   # or: export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

All commands below are run from the repository root. Encoders are downloaded
from the Hugging Face hub on first use (`microsoft/deberta-v3-base`,
`roberta-base`, `bert-base-uncased`, `distilbert-base-uncased`). Training requests
deterministic CUDA kernels, which is why `CUBLAS_WORKSPACE_CONFIG` must be set.

## Data

EduRABSA v2.1 is downloaded from its Zenodo record,
[zenodo.org/records/18500517](https://zenodo.org/records/18500517), and is licensed
CC BY-NC 4.0 as stated on that record. The Coursera portion of OATS is downloaded
from the authors' GitHub repository (`RiTUAL-MBZUAI/OATS-ABSA`) at commit
`2089631462f06fc0d0ac07186fa65236e19784ce`, the snapshot used for the paper; that
distribution states no licence, and the corpus is used in place and cited. Neither
corpus is redistributed here.

```
python scripts/fetch_data.py
```

downloads both archives and verifies every extracted file against
`data/checksums/`. Then build the splits:

```
python -m absa_xai.data_pipeline
python -m absa_xai.doclevel
python -m absa_xai.profile_data
python -m absa_xai.oats --train-frac 0.70 --val-frac 0.10 --test-frac 0.20 --seed 42
python scripts/oats_split_report.py
python -m absa_xai.qc --gates G0,G0B,G1,G2,G4
```

The first two commands write the review-level train/validation/test splits and the
document-level splits (seed 42); `profile_data` writes the corpus profile; `oats`
writes the OATS splits. The last command checks the raw-file checksums, the split
counts, that no review or normalised text crosses a split, and that the test splits
exist. Stages that must not see the test split run inside a read guard
(`absa_xai/seal.py`); only evaluation stages open it, and each read is recorded in
that stage's summary file.

## Reproducing the experiments

Steps marked **[GPU]** train or explain models. The order follows the
dependencies between run directories: every later step reads outputs of the
earlier ones. Each driver prints its options with `--help`.

**1. Classifier benchmark [GPU].** Hyper-parameter search, selection, five-seed
training of every arm, and the document-level and pre-adapted arms:

```
python -m absa_xai.round --config absa_xai/config/classifier_benchmark.yaml --phase hp
python scripts/select_hyperparameters.py --config absa_xai/config/classifier_benchmark.yaml --phase hp
python -m absa_xai.round --config absa_xai/config/classifier_benchmark.yaml --phase headline
python -m absa_xai.round --config absa_xai/config/classifier_benchmark.yaml --phase doclevel
python -m absa_xai.round --config absa_xai/config/classifier_benchmark.yaml --phase doclevel_overall
python -m absa_xai.round --config absa_xai/config/classifier_benchmark.yaml --phase preadapted
python scripts/classifier_report.py --config absa_xai/config/classifier_benchmark.yaml --run-dir runs/classifier_benchmark --winners runs/classifier_benchmark/hp/hp_winners.json --out runs/classifier_benchmark/round_report.json
python -m absa_xai.evaluate --config absa_xai/config/classifier_benchmark.yaml --stage select --run-dir runs/classifier_benchmark --out runs/classifier_benchmark/evaluation
python -m absa_xai.evaluate --config absa_xai/config/classifier_benchmark.yaml --stage eval --run-dir runs/classifier_benchmark --out runs/classifier_benchmark/evaluation
```

`select` fixes the checkpoints and decision rules on validation; `eval` applies
them to the test split. The optional phase `g3_replay` of the same config trains one
arm twice and checks that the two runs agree bit for bit.

**2. Explanation audit of the selected checkpoint [GPU].** SHAP, LIME, IG at 50
steps and the random-ranking reference, with faithfulness, plausibility and span
agreement rows. The pre-adapted comparison arm is trained first:

```
python -m absa_xai.round --config absa_xai/config/explanation_audit.yaml --phase preadapted
python scripts/explanation_audit.py --config absa_xai/config/explanation_audit.yaml --stage preflight
python scripts/explanation_audit.py --config absa_xai/config/explanation_audit.yaml --stage stability
python scripts/explanation_audit.py --config absa_xai/config/explanation_audit.yaml --stage truncation
python scripts/explanation_audit.py --config absa_xai/config/explanation_audit.yaml --stage explain
python scripts/explanation_audit.py --config absa_xai/config/explanation_audit.yaml --stage summarise
python scripts/explanation_audit.py --config absa_xai/config/explanation_audit.yaml --stage close
```

**3. Explainer adequacy on validation [GPU].** IG step count, random-draw count
and LIME/SHAP budgets:

```
python scripts/explainer_adequacy.py --stage explain
python scripts/explainer_adequacy.py --stage score
python scripts/explainer_adequacy.py --stage analyse
python scripts/explainer_adequacy.py --stage ties-r3
```

**4. Explainer ordering on further checkpoints [GPU]:**

```
python scripts/ranking_robustness.py --config absa_xai/config/ranking_robustness.yaml --bootstrap-resamples 20000
```

**5. Prompted LLM baseline (Ollama).** The validation run fixes the few-shot
exemplars that the test run reuses:

```
python scripts/prompted_llm.py --models qwen2.5:7b-instruct llama3.1:8b
python scripts/prompted_llm_test.py --models qwen2.5:7b-instruct llama3.1:8b --decodings free
```

**6. Training-composition runs [GPU]:**

```
python scripts/composition_subsets.py
python -m absa_xai.round --config absa_xai/config/training_composition.yaml --phase a2_matched
python -m absa_xai.round --config absa_xai/config/training_composition.yaml --phase a2_noteacher
python scripts/composition_testeval.py --split val
python scripts/composition_testeval.py --split test
```

**7. Heuristic baselines under erasure [GPU].** Re-scores the lexicon and position
rankings through the explanation audit's scorer (reads the outputs of step 2):

```
python scripts/heuristic_faithfulness.py --stage score --split test
python scripts/heuristic_faithfulness.py --stage analyse --split test
```

**8. Gold-category models [GPU].** Five seeds per target input, validation
selection, and the category-prior rule:

```
python scripts/category_model_training.py --stage check
python scripts/category_model_training.py --stage train
python scripts/category_model_training.py --stage select
python scripts/category_model_training.py --stage prior
python scripts/category_model_training.py --stage report
```

**9. IG at 500 steps and the category models on test [GPU]:**

```
python scripts/ig500_category_eval.py --stage eval
python scripts/ig500_category_eval.py --stage verify
```

**10. OATS replication [GPU].** `oats_checkpoint_block.py` prints the selected
checkpoint, which must match the `champion:` block already in
`oats_explanation_audit.yaml`:

```
python -m absa_xai.round --config absa_xai/config/oats_train.yaml --phase oats_headline
python scripts/oats_checkpoint_block.py --records-dir runs/oats_replication/train
python scripts/explanation_audit.py --config absa_xai/config/oats_explanation_audit.yaml --stage preflight
python scripts/explanation_audit.py --config absa_xai/config/oats_explanation_audit.yaml --stage explain
python scripts/explanation_audit.py --config absa_xai/config/oats_explanation_audit.yaml --stage summarise
python scripts/explanation_audit.py --config absa_xai/config/oats_explanation_audit.yaml --stage close
```

## Reproducing the tables and figures

The analysis scripts read the run outputs and write to `analysis/tables/`. They
use the CPU only. Run them in this order, because later scripts read earlier tables.

```
python analysis/split_sizes.py
python analysis/classifier/t_stage1.py
python analysis/classifier/t_stage2.py
python analysis/classifier/t_stage3.py
python analysis/explanation_audit/run_all.py --promote
python analysis/explanation_audit/bootstrap_absolute_levels.py
python analysis/explanation_audit/repeated_string_bound.py
python analysis/generalisation/run_all.py
python analysis/oats_replication/run_all.py
python analysis/reference_agreement/extract_test_spans.py
python analysis/reference_agreement/t01_prediction_unit.py
python analysis/reference_agreement/t02_plausibility_rescore.py
python analysis/reference_agreement/t03_implicit_and_spearman.py
python analysis/reference_agreement/t04_baselines.py
python analysis/reference_agreement/t05_chance_corrected.py
python analysis/reference_agreement/t06_seed_intervals.py
python analysis/reference_agreement/t07_within_encoder.py
python analysis/reference_agreement/t08_worked_examples.py
python analysis/reference_agreement/t09_two_level_bootstrap.py
python analysis/reference_agreement/t10_topk_overlap.py
python analysis/reference_agreement/copy_tables.py
python analysis/heuristic_faithfulness/rederive_heuristic.py analysis/heuristic_faithfulness
python analysis/heuristic_faithfulness/heuristic_tables.py
python analysis/ig500_category_eval/a1_ig.py
python analysis/ig500_category_eval/a2_contrib1.py
python analysis/ig500_category_eval/a2b_tail_faith.py
python analysis/ig500_category_eval/a3_classification.py
python analysis/ig500_category_eval/a4_span_category.py
python analysis/ig500_category_eval/a5_cat_faith.py
python analysis/ig500_category_eval/a7_exact_chance.py
python analysis/reference_agreement/t109_ig500_spearman.py
python analysis/plotting/make_schematics.py
python analysis/plotting/make_figures.py
```

The IG-500 scripts share a cache directory, `runs_smoke/analysis_cache` (or the
directory named by the `ANALYSIS_CACHE` environment variable), which must exist
before `a1_ig.py` runs. `extract_test_spans.py` copies the annotated test opinion
spans once into a guarded file, which the reference-agreement scripts read. The paper uses the figures `f0b_measurement_instrument`,
`f4_control_figure` and `f5_faithfulness_vs_plausibility`.

| Paper object | Table file(s) |
|---|---|
| Table: dataset splits | `00_dataset_profile`, `00b_split_sizes` |
| Table: classifier benchmark | `02_headline_benchmark`, `03_seed_level_metrics`, `12_mechanism_telemetry`, `05_focal_vs_wce`, `09b_floors`, `69_prediction_unit`, `00h_accuracy_ceiling`, `74_seed_intervals`, `46_prompted_llm_test` |
| Table: faithfulness against the random reference | `98_ig50_vs_ig500_faithfulness`, `99_ig50_vs_ig500_rank_agreement`, `100_ig500_completeness_test` |
| Table: span agreement against exact chance; control figure | `108_exact_chance_agreement`, `101_simulated_chance_kappa_ig500`, `102_ig500_tail_faithfulness` |
| Table: explainers against heuristics | `80_heuristic_faithfulness_aopc` (with `98`, `108`, `72_baselines`) |
| Figure: faithfulness against span agreement | `109_ig500_spearman`, `71_implicit_and_spearman` |
| Table: gold-category sensitivity | `103_classification_test`, `104_classification_matched_seed_diffs`, `105_category_prior_decomposition`, `106_category_span_margin`, `107_category_faithfulness_own_random` |
| Table: OATS replication | `53`-`58` (`oats_*`) |
| Robustness checks in the text | `48_ranking_robustness_within_model`, `51_ranking_robustness_contrasts`, `52_evidence_density_by_explicitness`, `39b`, `39c`, `28b`, `28c`, `61`, `61b`, `76_worked_examples` |

## Notes

- Every result row carries the configuration hash, code hash, seed and timestamp of
  the run that produced it. These provenance columns, and free-text note columns
  (except the `note` column of `76_worked_examples`, which is part of that table), were
  removed from the tables in `analysis/tables/`. Internal labels in the text cells of
  `58_oats_comparability_flags` were replaced by plain words; all other cells are as produced.
- Per-instance attribution files are not distributed, because they contain review text.

## Licence

Code: MIT (see `LICENSE`). The corpora keep their own terms (see *Data*).

## Citation

To be added with the repository DOI.
