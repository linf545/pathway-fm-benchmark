# Systematic benchmarking of molecular foundation models for natural-product annotation and pathway prediction

This repository accompanies the manuscript of the same title. It provides code for dataset processing, molecular representation extraction, downstream evaluation, statistical analysis and figure generation.

## Benchmark tasks

| Task | Prediction target | Processed dataset size |
| --- | --- | ---: |
| NP-likeness | Binary natural-product versus synthetic-compound classification | 411,448 compounds |
| NP chemical class | Seven-class classification | 78,331 compounds |
| PMN pathway association | 18-label multilabel pathway prediction | 2,431 compounds |
| KEGG pathway association | 11-label multilabel pathway prediction | 5,288 compounds |
| PlantCyc reaction neighbors | Binary compound-pair classification | 10,444 pairs per negative-set variant |

The primary benchmark compares Morgan radius-2 and radius-3 fingerprints with ten frozen molecular foundation-model representations: ChemBERTa-77M, ChemBERTa-100M, MolFormer, MolCLR-GCN, MolCLR-GIN, GraphMVP-GIN, Mole-BERT-GIN, NaFM, CheMeleon and Mol-JEPA. Frozen representations are evaluated using logistic regression. Additional analyses examine structural generalization, sample efficiency, probability ensembles, full fine-tuning, LoRA adaptation and natural-product-specific continued pretraining.

Full-data evaluations use five split seeds. Sample-efficiency analyses use repeated nested training subsets, with fixed partitions for NP-likeness and NP classification and repeated partitions for PMN, KEGG and PlantCyc. The primary PMN evaluation uses a fixed temporal test set; additional pooled evaluations use random, scaffold and chemical-cluster splits. PlantCyc uses random and scaffold-pair splits and easy, mixed and hard negative sets.

## Data and supplementary materials

Data archive: [Zenodo DOI 10.5281/zenodo.25036248](https://doi.org/10.5281/zenodo.25036248). The associated record is intended to provide processed datasets, split assignments, precomputed molecular embeddings and supplementary numerical tables.

| Supplementary table | Filename |
| --- | --- |
| S3: Class and pathway prevalence | `benchmark_class_prevalence.tsv` |
| S4: Numerical frozen-representation benchmark results | `benchmark_performance.tsv` |
| S5: Pairwise statistical comparisons with Holm correction | `main_result_holm_tests.tsv` |

Large datasets, model checkpoints, embedding arrays and some intermediate prediction files are not tracked in Git. Obtain the required inputs from the data archive or original sources, and place them at the paths expected by the scripts. Selected numerical results and figures are provided under `results/`.

## Repository structure

- [`src/data_processing/`](src/data_processing/) — dataset preparation, splitting and quality control.
- [`src/modeling/`](src/modeling/) — embedding extraction, frozen-representation evaluation and task-specific adaptation.
- [`src/analysis/`](src/analysis/) — evaluation audits, statistics, result consolidation and figure generation.
- [`additional_experiment/`](additional_experiment/) — experiment-specific launch scripts.
- [`env/`](env/) — Conda environments and model-specific dependencies.
- [`results/`](results/) — numerical results, selected intermediate outputs and figures.
- [`qc/`](qc/) — quality-control reports.

## Environment and primary workflow

Run commands from the repository root. Some launch scripts contain machine-specific paths, GPU assignments and environment names; adapt these for your installation.

```bash
conda env create -f env/environment_processing.yml
conda activate plantfm_data
```

1. Prepare datasets using the [data-processing instructions](src/data_processing/data_processing_README.txt).
2. Extract molecular representations using the [embedding extraction instructions](src/modeling/embedding_extraction_usage.txt) and [model-specific environments](env/model_envs/).
3. Run the primary task-specific evaluations using the instructions below.
4. Consolidate original and E6 results for the complete twelve-representation benchmark before generating final figures.

| Task | Full-data evaluation | Sample-efficiency evaluation |
| --- | --- | --- |
| NP-likeness | [Instructions](src/modeling/np_likeness/usage.txt) | [Runner](src/modeling/np_likeness/run_np_likeness_label_efficiency.py) |
| NP classification | [Instructions](src/modeling/np_classification/usage.txt) | [Instructions](src/modeling/np_classification/data_efficiency/usage.txt) |
| PMN | [Instructions](src/modeling/pmn_secondary_pathway/usage.txt) | [Instructions](src/modeling/pmn_secondary_pathway/data_efficiency/usage.txt) |
| KEGG | [Instructions](src/modeling/kegg_pathway/usage.txt) | [Instructions](src/modeling/kegg_pathway/data_efficiency/usage.txt) |
| PlantCyc | [Instructions](src/modeling/plantcyc_reaction_neighbor/usage.sh) | [Instructions](src/modeling/plantcyc_reaction_neighbor/data_efficiency/usage.txt) |

## Additional experiments

| ID | Experiment | Code and entry points |
| --- | --- | --- |
| E1 | Property-matched NP-likeness and three-property baseline | [Launch script](additional_experiment/np_likeness/usage_E1.sh), [comparison](src/analysis/compare_np_likeness_e1.py) |
| E2 | Test-to-training maximum Tanimoto similarity | [Similarity audit](src/analysis/e2_test_train_similarity.py), [pooled PMN audit](src/analysis/pmn_combined_split_audit.py) |
| E3 | Tanimoto-weighted k-NN baselines | [Runner](src/analysis/e3_tanimoto_knn.py) |
| E4 | Chemical-cluster evaluation and pooled PMN | [KEGG](src/analysis/e4_chemical_cluster_split.py), [PMN splitting](src/analysis/pmn_combined_split_audit.py), [PMN evaluation](src/modeling/pmn_secondary_pathway/run_pmn_combined_individual_models.py) |
| E5 | Rare-label sensitivity for PMN | [Pooled analysis](src/analysis/e5_pmn_combined_rare_label_sensitivity.py), [temporal results](results/e5_pmn_rare_labels/), [pooled results](results/e5_pmn_combined_rare_labels/) |
| E6 | Extension to CheMeleon and Mol-JEPA | [Extraction](src/modeling/extract_chemeleon_moljepa_embeddings.py), [full-data consolidation](src/analysis/e6_consolidate_qc.py), [sample efficiency](src/analysis/e6_sample_efficiency.py), [sample-efficiency consolidation](src/analysis/e6_sample_efficiency_consolidate.py) |
| E7 | Full fine-tuning of five FMs and LoRA adaptation of two transformers | [Training scripts](src/modeling/e7/), [NP-likeness](additional_experiment/np_likeness/usage_E7_np_likeness_20ep.sh), [NP classification](additional_experiment/np_classification/usage_E7_npclass_20ep.sh), [KEGG](additional_experiment/kegg_pathway/usage_E7_kegg_20ep.sh), [NaFM](additional_experiment/usage_E7_nafm.sh) |
| E7b | CheMeleon fine-tuning sample efficiency | [Runner](src/modeling/e7/run_e7b_sample_efficiency.py), [results](results/e7/sample_efficiency/) |
| E8 | CheMeleon continued pretraining on COCONUT versus PubChem | [Pipeline](src/modeling/e8/e8_chemeleon.py), [example launch script](additional_experiment/e8/run_e8_gpu1.sh), [results](results/e8/) |

### Pooled PMN evaluation

The manuscript uses the individual-model evaluation, with five seeds per splitting strategy. Archived split assignments are available in [`results/pmn_combined_split_audit/`](results/pmn_combined_split_audit/). To regenerate the analysis after preparing the required inputs:

```bash
python src/analysis/pmn_combined_split_audit.py --threshold 0.70

python src/modeling/pmn_secondary_pathway/run_pmn_combined_individual_models.py \
    --split-mode all --split-seeds 2026 2027 2028 2029 2030 \
    --skip-ensembles --n-jobs 4

python src/analysis/e3_tanimoto_knn.py --tasks pmn --pmn-combined

python src/analysis/e5_pmn_combined_rare_label_sensitivity.py \
    --predictions results/pmn_combined/full/pmn_combined_individual_models_predictions.npz \
    --runs results/pmn_combined/full/pmn_combined_individual_models_repeated_runs.tsv \
    --min-positives 5 --n-bootstrap 1000
```

The pooled model runner produces the `pmn_combined_individual_models_*` files used in the manuscript analyses. The historical full-ensemble runner is not the primary pooled evaluation entry point.

### Temporal PMN rare-label sensitivity

The temporal analysis uses a fixed external test set and the original and E6 standalone-model predictions, with common compound-level bootstrap resamples across models and training seeds. The archived numerical results are in [`results/e5_pmn_rare_labels/`](results/e5_pmn_rare_labels/). The original calculation script, `src/analysis/e5_pmn_rare_label_sensitivity.py`, is recoverable from commit [`5e8ec16`](https://github.com/linf545/pathway-fm-benchmark/commit/5e8ec16faa0b551f9c4ce06abf3f334f284d42bb) if it has not yet been restored to the working branch.

Once that script and both original and E6 prediction files are available:

```bash
python src/analysis/e5_pmn_rare_label_sensitivity.py \
    --min-positives 5 --n-bootstrap 1000 --seed 2026
```

### Other analysis commands

```bash
python src/analysis/e2_test_train_similarity.py --tasks all
python src/analysis/e3_tanimoto_knn.py --tasks all
python src/analysis/e4_chemical_cluster_split.py
python src/analysis/e6_sample_efficiency.py --task all --dry-run
python src/analysis/e6_sample_efficiency.py --task all
python src/analysis/e6_sample_efficiency_consolidate.py
```

E7b requires saved training-subset indices or manifests and the CheMeleon checkpoint. For example, in the appropriate model environment:

```bash
python src/modeling/e7/run_e7b_sample_efficiency.py \
    --task kegg --all-sampling-seeds
```

## Statistical analysis and supplementary tables

- [Paired comparisons with Holm correction](src/analysis/statistics/run_main_result_holm_tests.py).
- [Supplementary table consolidation](src/analysis/consolidate_supplementary_tables_AUROC_AUPRC.py).
- [PMN error-overlap analysis](src/analysis/analyze_pmn_morgan_graphmvp_errors.py).
- [Final probability-ensemble calculation](src/analysis/recompute_pathway_ensembles.py).

The final PMN ensemble comparisons use the ten pairwise ensembles and one all-model ensemble in Figure 9. The relevant source data are [`results/e6/pathway_ensembles/pmn_ensemble_repeated_runs.tsv`](results/e6/pathway_ensembles/pmn_ensemble_repeated_runs.tsv). Historical all-model ensembles should not be included as additional candidates in the manuscript's Holm correction family. The archived Holm script and table should be checked against this final source before regenerating Table S5.

Generate the frozen-representation performance and prevalence tables with:

```bash
python src/analysis/consolidate_supplementary_tables_AUROC_AUPRC.py
```

Outputs are written to `results/supplementary_data/`.

## Figures

| Manuscript figure | Generator |
| --- | --- |
| 1–3, 5–6 | [Main task figures](src/analysis/make_figures/make_all_main_figures.py) |
| 4 | [Per-label AUROC heatmap](src/analysis/make_figures/make_per_label_auroc_heatmaps.py) |
| 7, S6 | [Fine-tuning and LoRA](src/analysis/make_figures/make_e7_finetuning_figure.py) |
| 8 | [PMN error overlap](src/analysis/make_figures/make_pmn_morgan_graphmvp_error_overlap_figures.py) |
| 9 | [PMN ensemble comparison](src/analysis/make_figures/make_pathway_ensemble_figure.py) |
| S1 | [Property matching](src/analysis/make_figures/make_e1_np_likeness_figure.py) |
| S2–S3 | [Similarity and cluster evaluation](src/analysis/make_figures/make_e2_e4_figures.py) |
| S4 | [Rare-label sensitivity](src/analysis/make_figures/make_e5_pmn_figure.py) |
| S5 | [PlantCyc sample efficiency](src/analysis/make_figures/plot_plantcyc_reaction_neighbor_sample_efficiency_variants.py) |
| S7 | [CheMeleon fine-tuning sample efficiency](src/modeling/e7/run_e7b_sample_efficiency.py) |
| S8 | [Continued pretraining](src/analysis/make_figures/make_e8_chemeleon_figure.py) |

Figure outputs are organized under [`results/figures/main/`](results/figures/main/), [`results/figures/supplementary/`](results/figures/supplementary/) and [`results/e7/sample_efficiency/`](results/e7/sample_efficiency/). Some figure generators require intermediate predictions or per-compound similarity files in addition to the summary tables; regenerate these inputs where necessary.

## Citation

Please cite the accompanying manuscript and the associated data archive when using this benchmark.
