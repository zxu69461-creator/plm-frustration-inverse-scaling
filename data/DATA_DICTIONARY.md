# Data Dictionary — Cohort Numbering Mapping

To preserve backward compatibility with the original analysis pipelines (`scripts/reproduce_all_values.py`), the processed TSV files inside `data/` retain their original filenames while mapping unambiguously to the manuscript's **Cohorts 1–4** and **Supplementary Tables S1–S5**:

| Manuscript Cohort | Dataset / Experimental Modality | Files in `data/` |
|---|---|---|
| **Cohort 1** | ProteinGym v1.3 (`63` qualifying stability assays; `216` assays across 5 phenotypes) | `table5_proteingym_216assays_5phenotypes.tsv`, `table6_proteingym_12families_inverse_scaling.tsv` |
| **Cohort 2** | Tsuboyama mega-scale proteolysis (`145` natural vs `89` *de novo* domains; `207,765` mutants) | `table1_cohortC_natural145_vs_denovo89_all_models.tsv`, `cohortC_nat_vs_denovo_per_domain_esm2_mpnn.tsv`, `table4a_esm2_3B_36layers_summary_nat_vs_denovo.tsv`, `table4b_esm2_650M_33layers_summary_nat_vs_denovo.tsv`, `table4c_esm2_150M_30layers_summary_nat_vs_denovo.tsv`, `esm2_{150M,650M,3B}_*layers_nat_vs_denovo.tsv` |
| **Cohort 3** | Domainome v1 live-cell yeast abundance (`346` native human domains; `340,796` variants) | `table2_cohortB_domainome346_pure_human_esm2.tsv`, `cohortB_domainome_per_domain_esm2.tsv`, `table4e_cohortB_domainome346_esm2_3B_L24_36.tsv`, `cohortB_domainome346_exactN010_esm2_3B_L24_36.tsv` |
| **Cohort 4** | Full-length thermal & chemical denaturation (`4,385` mutations across `197` PDB chains: FireProtDB, S669, Ssym) | `table3_cohortA_calorimetry_4385muts_all_models.tsv`, `table4d_cohortA_calorimetry_esm2_3B_36layers.tsv` |

Formatted multi-sheet Supplementary Tables 1–5 are provided in `../supplementary/Supplementary_Tables_1_5.xlsx`.
