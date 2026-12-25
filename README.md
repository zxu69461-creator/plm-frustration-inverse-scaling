# Evolutionary frustration inverts protein language model scaling via late-layer overwrite

Reproducible analysis code and processed summary datasets supporting the manuscript **"Evolutionary frustration inverts protein language model scaling via late-layer overwrite"**.

## Overview

Scaling evolutionary protein language models (pLMs) to billions of parameters monotonically improves detection of destabilizing mutations ($\mathrm{AUROC}_{\mathrm{brk}}$) and organismal fitness, yet systematically degrades and inverts ranking of thermostabilizing substitutions on natural proteins ($\mathrm{AUROC}_{\mathrm{imp}} < 0.50$). Under identical frozen weights across 145 natural PDB domains and 89 *de novo* designed folds lacking evolutionary homologues, scaling degrades natural stabilization while monotonically improving *de novo* stabilization—a divergence unexplained by sequence perplexity. Zero-training logit-lens probing across ESM-2 150M (30 layers), 650M (33 layers), and 3B (36 layers) reveals an expanding terminal evolutionary overwrite circuit (0 → 1 → 6 layers) that penalizes functionally frustrated stabilizing sites.

## Repository Structure

```text
.
├── data/                                               # Processed per-domain, per-assay, calorimetry & layerwise TSV tables
│   ├── DATA_DICTIONARY.md                              # Exact mapping between processed TSVs and manuscript Cohorts 1–4
│   ├── table1_cohortC_natural145_vs_denovo89_all_models.tsv
│   ├── table2_cohortB_domainome346_pure_human_esm2.tsv
│   ├── table3_cohortA_calorimetry_4385muts_all_models.tsv
│   ├── table4a_esm2_3B_36layers_summary_nat_vs_denovo.tsv
│   ├── table4b_esm2_650M_33layers_summary_nat_vs_denovo.tsv
│   ├── table4c_esm2_150M_30layers_summary_nat_vs_denovo.tsv
│   ├── table4d_cohortA_calorimetry_esm2_3B_36layers.tsv
│   ├── table4e_cohortB_domainome346_esm2_3B_L24_36.tsv
│   ├── table5_proteingym_216assays_5phenotypes.tsv
│   ├── table6_proteingym_12families_inverse_scaling.tsv
│   ├── cohortC_nat_vs_denovo_per_domain_esm2_mpnn.tsv
│   ├── cohortB_domainome_per_domain_esm2.tsv
│   ├── esm2_3B_36layers_nat_vs_denovo.tsv
│   ├── esm2_650M_33layers_nat_vs_denovo.tsv
│   ├── esm2_150M_30layers_nat_vs_denovo.tsv
│   └── cohortB_domainome346_exactN010_esm2_3B_L24_36.tsv
├── figures/                                            # Publication-ready main figures (Figs. 1–5, PDF + 600 dpi PNG)
├── supplementary/
│   └── Supplementary_Tables_1_5.xlsx                   # Multi-sheet Supplementary Tables 1–5
├── scripts/
│   └── reproduce_all_values.py                         # Deterministic verification of all manuscript statistics & Table 1
├── output/                                             # Reproduced headline metrics and Table 1 summary
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt
python3 scripts/reproduce_all_values.py
```

Running `scripts/reproduce_all_values.py` verifies all sample-size invariants (Cohort 1: `63`/`216` ProteinGym assays; Cohort 2: `234` natural vs *de novo* Tsuboyama domains; Cohort 3: `346` native human domains assayed in yeast from Domainome; Cohort 4: `4,385` full-length denaturation mutations across `197` PDB chains; plus three-scale logit-lens trajectories) and writes reproduced statistics to `output/reproduced_values.json` and `output/table1_summary.tsv`.

## Public Data Sources

- **ProteinGym v1.3 (Cohort 1)**: https://proteingym.org
- **Tsuboyama Mega-Scale Folding Dataset (Cohort 2)**: https://doi.org/10.5281/zenodo.7992926
- **Domainome v1 (Cohort 3, human domains in yeast aPCA)**: https://doi.org/10.5281/zenodo.13913786
- **FireProtDB / S669 / Ssym (Cohort 4)**: https://loschmidt.chemi.muni.cz/fireprotdb/ ; https://folding.biofold.org/ddgun/
- **Pretrained Models**: ESM-2 / ESMC (Meta AI / EvolutionaryScale), RITA (LightOn), ProteinMPNN (IPD).

## Licence

Released under the MIT Licence (see `LICENSE`).
