# Systematic benchmarking of molecular foundation models for natural-product annotation and pathway prediction

This repository benchmarks molecular foundation models against Morgan fingerprints across five tasks: natural-product likeness, natural-product chemical classification, PMN and KEGG pathway association, and PlantCyc reaction-neighbor prediction. The evaluation covers frozen representations, sample efficiency, structural generalization, model fine-tuning and continued pretraining.

## Data and installation

Processed datasets, split assignments, molecular embeddings and supplementary results are associated with the [Zenodo data archive](https://doi.org/10.5281/zenodo.25036248).

Run commands from the repository root:

```bash
conda env create -f env/environment_processing.yml
conda activate plantfm_data
```

- [Data preparation](src/data_processing/data_processing_README.txt)
- [Molecular representation extraction](src/modeling/embedding_extraction_usage.txt)
- [Model-specific environments](env/model_envs/)

Adjust local data paths, environment names and GPU assignments in the launch scripts as needed.

## Benchmark evaluation

Frozen representations are evaluated using logistic regression. The benchmark includes Morgan r2/r3 fingerprints and ten foundation-model representations: ChemBERTa-77M, ChemBERTa-100M, MolFormer, MolCLR-GCN, MolCLR-GIN, GraphMVP-GIN, Mole-BERT-GIN, NaFM, CheMeleon and Mol-JEPA.

| Task | Full-data evaluation | Sample-efficiency evaluation |
| --- | --- | --- |
| NP-likeness | [Instructions](src/modeling/np_likeness/usage.txt) | [Runner](src/modeling/np_likeness/run_np_likeness_label_efficiency.py) |
| NP classification | [Instructions](src/modeling/np_classification/usage.txt) | [Instructions](src/modeling/np_classification/data_efficiency/usage.txt) |
| PMN | [Instructions](src/modeling/pmn_secondary_pathway/usage.txt) | [Instructions](src/modeling/pmn_secondary_pathway/data_efficiency/usage.txt) |
| KEGG | [Instructions](src/modeling/kegg_pathway/usage.txt) | [Instructions](src/modeling/kegg_pathway/data_efficiency/usage.txt) |
| PlantCyc | [Instructions](src/modeling/plantcyc_reaction_neighbor/usage.sh) | [Instructions](src/modeling/plantcyc_reaction_neighbor/data_efficiency/usage.txt) |

For example, after preparing the data and representations, run the KEGG frozen-representation benchmark from the repository root:

```bash
# Full-data evaluation
python src/modeling/kegg_pathway/run_kegg_pathway_full_ensemble.py \
    --split-mode both --split-seeds 2026 2027 2028 2029 2030

# Sample-efficiency evaluation
python src/modeling/kegg_pathway/data_efficiency/run_kegg_pathway_data_efficiency.py \
    --split-mode both --split-seeds 2026 2027 2028 2029 2030 \
    --sampling-seeds 0 1 2 3 4 --n-per-label 4 8 16 24 32 64
```

These examples use the original eight FM defaults. For CheMeleon and Mol-JEPA, specify the corresponding `--fm-patterns` and output directories for the extended evaluation; see the [full-data consolidation](src/analysis/e6_consolidate_qc.py), [sample-efficiency runner](src/analysis/e6_sample_efficiency.py) and [sample-efficiency consolidation](src/analysis/e6_sample_efficiency_consolidate.py). Detailed task-specific options are provided in the linked instructions and scripts.

## Evaluation and analysis

| Analysis | Scripts |
| --- | --- |
| Property matching | [NP-likeness evaluation](additional_experiment/np_likeness/usage_E1.sh) |
| Structural similarity and chemical-cluster splitting | [Similarity audit](src/analysis/e2_test_train_similarity.py), [KEGG cluster evaluation](src/analysis/e4_chemical_cluster_split.py), [PMN pooled splits](src/analysis/pmn_combined_split_audit.py), [PMN pooled evaluation](src/modeling/pmn_secondary_pathway/run_pmn_combined_individual_models.py) |
| Similarity-based baselines | [Tanimoto k-NN](src/analysis/e3_tanimoto_knn.py) |
| Rare-label sensitivity | [Temporal PMN](src/analysis/e5_pmn_rare_label_sensitivity.py), [Pooled PMN](src/analysis/e5_pmn_combined_rare_label_sensitivity.py) |
| Ensemble and error analysis | [Probability ensembles](src/analysis/recompute_pathway_ensembles.py), [Error overlap](src/analysis/analyze_pmn_morgan_graphmvp_errors.py) |
| Statistics and result consolidation | [Holm-adjusted comparisons](src/analysis/statistics/run_main_result_holm_tests.py), [Full performance table with AUROC and AUCPR](src/analysis/consolidate_supplementary_tables_AUROC_AUPRC.py) |

## Model adaptation

- **Full fine-tuning and LoRA:** [Training code](src/modeling/e7/), [NP-likeness](additional_experiment/np_likeness/usage_E7_np_likeness_20ep.sh), [NP classification](additional_experiment/np_classification/usage_E7_npclass_20ep.sh), [KEGG](additional_experiment/kegg_pathway/usage_E7_kegg_20ep.sh) and [NaFM](additional_experiment/usage_E7_nafm.sh) launch scripts.
- **Fine-tuning sample efficiency:** [CheMeleon evaluation](src/modeling/e7/run_e7b_sample_efficiency.py).
- **Continued pretraining:** [CheMeleon pipeline](src/modeling/e8/e8_chemeleon.py) and [launch script](additional_experiment/e8/run_e8_gpu1.sh) for the COCONUT and PubChem comparison.

Numerical results are organized under [`results/`](results/). Large intermediate files and model checkpoints must be obtained separately or regenerated where required.
