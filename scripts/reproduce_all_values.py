#!/usr/bin/env python3
"""
Deterministic reproduction of manuscript statistics and Table 1 from processed summary tables.
Reads strictly from ./data/ relative to repository root (no external paths required).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "data"
OUT = REPO_ROOT / "output"
OUT.mkdir(parents=True, exist_ok=True)


def fmt_p(p: float) -> str:
    if p < 1e-3:
        s = f"{p:.2e}"
        base, exp = s.split("e")
        return f"{base}e{int(exp)}"
    return f"{p:.3f}"


def main() -> None:
    v = {}

    # 1. Cohort C: Clean 145 Natural vs 89 De Novo (71 Rosetta + 18 TrROS)
    t1 = pd.read_csv(DATA / "table1_cohortC_natural145_vs_denovo89_all_models.tsv", sep="\t")
    nat = t1[t1["is_nat"] == 1].copy()
    den = t1[t1["is_nat"] == 0].copy()
    ros = t1[t1["true_origin"] == "DeNovo_Rosetta"].copy()
    trr = t1[t1["true_origin"] == "DeNovo_TrROS"].copy()
    assert len(t1) == 234 and len(nat) == 145 and len(den) == 89 and len(ros) == 71 and len(trr) == 18

    d_nat_35_3b = nat["imp_esm2_3B"] - nat["imp_esm2_35M"]
    d_den_35_3b = den["imp_esm2_3B"] - den["imp_esm2_35M"]
    d_nat_8_3b = nat["imp_esm2_3B"] - nat["imp_esm2_8M"]
    d_den_8_3b = den["imp_esm2_3B"] - den["imp_esm2_8M"]

    v["cohortC_nat_35M_to_3B_imp"] = [round(float(nat["imp_esm2_35M"].mean()), 3), round(float(nat["imp_esm2_3B"].mean()), 3)]
    v["cohortC_nat_35M_to_3B_p"] = fmt_p(stats.wilcoxon(d_nat_35_3b).pvalue)
    v["cohortC_den_8M_to_3B_imp"] = [round(float(den["imp_esm2_8M"].mean()), 3), round(float(den["imp_esm2_3B"].mean()), 3)]
    v["cohortC_den_8M_to_3B_p"] = fmt_p(stats.wilcoxon(d_den_8_3b).pvalue)
    v["cohortC_interaction_35M_to_3B_p"] = fmt_p(stats.mannwhitneyu(d_nat_35_3b, d_den_35_3b).pvalue)
    v["cohortC_mpnn_vs_3b_nat_hit20_pct"] = [round(float(nat["hit20_mpnn_van"].mean() * 100), 1), round(float(nat["hit20_esm2_3B"].mean() * 100), 1)]
    v["cohortC_mpnn_vs_3b_nat_p"] = fmt_p(stats.wilcoxon(nat["hit20_mpnn_van"] - nat["hit20_esm2_3B"]).pvalue)
    v["cohortC_3b_vs_mpnn_den_hit20_pct"] = [round(float(den["hit20_esm2_3B"].mean() * 100), 1), round(float(den["hit20_mpnn_van"].mean() * 100), 1)]
    v["cohortC_3b_vs_mpnn_den_p"] = fmt_p(stats.wilcoxon(den["hit20_esm2_3B"] - den["hit20_mpnn_van"]).pvalue)
    v["cohortC_3b_vs_mpnn_ros_hit20_pct"] = [round(float(ros["hit20_esm2_3B"].mean() * 100), 1), round(float(ros["hit20_mpnn_van"].mean() * 100), 1)]
    v["cohortC_3b_vs_mpnn_ros_p"] = fmt_p(stats.wilcoxon(ros["hit20_esm2_3B"] - ros["hit20_mpnn_van"]).pvalue)

    # Perplexity control (Goldilocks bin [3,6] & quadratic OLS)
    gold_nat = nat[(nat["ppl_esm2_3B"] >= 3) & (nat["ppl_esm2_3B"] < 6)]
    gold_den = den[(den["ppl_esm2_3B"] >= 3) & (den["ppl_esm2_3B"] < 6)]
    v["cohortC_goldilocks_n"] = [len(gold_nat), len(gold_den)]
    v["cohortC_goldilocks_p"] = fmt_p(stats.mannwhitneyu(
        gold_nat["imp_esm2_3B"] - gold_nat["imp_esm2_35M"],
        gold_den["imp_esm2_3B"] - gold_den["imp_esm2_35M"],
    ).pvalue)
    X_ppl = pd.DataFrame({
        "const": 1.0,
        "is_nat": t1["is_nat"].astype(float),
        "log_ppl": np.log(t1["ppl_esm2_3B"].astype(float)),
        "log_ppl_sq": np.log(t1["ppl_esm2_3B"].astype(float)) ** 2,
    })
    ols = sm.OLS((t1["imp_esm2_3B"] - t1["imp_esm2_35M"]).astype(float), X_ppl).fit()
    v["cohortC_ols_is_nat_beta"] = round(float(ols.params["is_nat"]), 3)
    v["cohortC_ols_is_nat_p"] = fmt_p(ols.pvalues["is_nat"])

    # Autoregressive RITA & ESMC
    dn_rita = nat["rita_xl_imp"] - nat["rita_s_imp"]
    dd_rita = den["rita_xl_imp"] - den["rita_s_imp"]
    v["cohortC_rita_nat_p"] = fmt_p(stats.wilcoxon(dn_rita).pvalue)
    v["cohortC_rita_interaction_p"] = fmt_p(stats.mannwhitneyu(dn_rita, dd_rita).pvalue)
    v["cohortC_esmc_interaction_p"] = fmt_p(stats.mannwhitneyu(
        nat["imp_esmc_6B"] - nat["imp_esmc_300M"],
        den["imp_esmc_6B"] - den["imp_esmc_300M"],
    ).pvalue)

    # 2. Cohort B: 346 Pure Human Domainome Domains
    t2 = pd.read_csv(DATA / "table2_cohortB_domainome346_pure_human_esm2.tsv", sep="\t")
    assert len(t2) == 346
    v["cohortB_8M_to_3B_imp"] = [round(float(t2["esm2_8M_imp"].mean()), 3), round(float(t2["esm2_3B_imp"].mean()), 3)]
    v["cohortB_8M_to_3B_imp_p"] = fmt_p(stats.wilcoxon(t2["esm2_3B_imp"] - t2["esm2_8M_imp"]).pvalue)
    v["cohortB_8M_to_3B_siteZ"] = [round(float(t2["esm2_8M_siteZ"].mean()), 3), round(float(t2["esm2_3B_siteZ"].mean()), 3)]
    v["cohortB_8M_to_3B_siteZ_p"] = fmt_p(stats.wilcoxon(t2["esm2_3B_siteZ"] - t2["esm2_8M_siteZ"]).pvalue)
    v["cohortB_650M_to_3B_hit10_pct"] = [round(float(t2["esm2_650M_hit10"].mean() * 100), 1), round(float(t2["esm2_3B_hit10"].mean() * 100), 1)]
    v["cohortB_650M_to_3B_hit10_p"] = fmt_p(stats.wilcoxon(t2["esm2_3B_hit10"] - t2["esm2_650M_hit10"]).pvalue)

    # 3. Cohort A: Calorimetry (4,385 mutations, 197 chains) & Hero Cases
    ca = pd.read_csv(DATA / "table3_cohortA_calorimetry_4385muts_all_models.tsv", sep="\t")
    assert len(ca) == 4385 and ca["pdb_key"].nunique() == 197

    def hero_pct(pdb_key, pos0, mut, col, within=True):
        row = ca[(ca["pdb_key"] == pdb_key) & (ca["pos0"] == pos0) & (ca["mut"] == mut)].iloc[0]
        ref = ca[ca["pdb_key"] == pdb_key] if within else ca
        return round(float((ref[col] <= row[col]).mean() * 100), 1)

    v["hero_p53_N239Y_150M_3B_MPNN_pct"] = [
        hero_pct("2OCJ_A", 143, "Y", "esm2_150M", True),
        hero_pct("2OCJ_A", 143, "Y", "esm2_3B", True),
        hero_pct("2OCJ_A", 143, "Y", "mpnn_van", True),
    ]
    v["hero_lyz_E35A_RITAs_RITAxl_MPNN_pct"] = [
        hero_pct("4LYZ_A", 34, "A", "rita_s", True),
        hero_pct("4LYZ_A", 34, "A", "rita_xl", True),
        hero_pct("4LYZ_A", 34, "A", "mpnn_van", True),
    ]

    # Within-protein Z-scored calorimetry (>=10 muts/chain)
    cc = ca["pdb_key"].value_counts()
    ca10 = ca[ca["pdb_key"].isin(cc[cc >= 10].index)].copy()
    esm8 = ["esm2_8M", "esm2_35M", "esm2_150M", "esm2_650M", "esm2_3B", "esmc_300M", "esmc_600M", "esmc_6B"]
    brk_v, imp_v = [], []
    for m in esm8:
        z = ca10.groupby("pdb_key")[m].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
        mb = ca10["ddG_stab"].lt(-1.0) | ca10["ddG_stab"].between(-0.5, 0.5)
        mi = ca10["ddG_stab"].gt(0.5) | ca10["ddG_stab"].between(-0.5, 0.5)
        brk_v.append(roc_auc_score((ca10.loc[mb, "ddG_stab"] >= -0.5).astype(int), z.loc[mb]))
        imp_v.append(roc_auc_score((ca10.loc[mi, "ddG_stab"] > 0.5).astype(int), z.loc[mi]))
    r_bi, p_bi = stats.pearsonr(brk_v, imp_v)
    v["cohortA_r_brk_imp_8esm"] = round(float(r_bi), 2)
    v["cohortA_p_brk_imp_8esm"] = fmt_p(p_bi)

    # 4. ProteinGym 12-family & 5-phenotype summary
    t6 = pd.read_csv(DATA / "table6_proteingym_12families_inverse_scaling.tsv", sep="\t")
    stab = t6[t6["stratum"] == "Stability (n=63)"].set_index("family")
    v["pg_esm2_150M_15B_imp"] = [round(float(stab.loc["ESM2 (150M->15B)", "small_imp"]), 3), round(float(stab.loc["ESM2 (150M->15B)", "large_imp"]), 3)]
    v["pg_esm2_150M_15B_p"] = fmt_p(stab.loc["ESM2 (150M->15B)", "p_imp"])
    v["pg_protssn_p"] = fmt_p(stab.loc["ProtSSN_3D_CTRL (512->1280)", "p_imp"])

    # 5. Three-scale zero-training logit lens (3B L30 -> L36)
    l3b = pd.read_csv(DATA / "esm2_3B_36layers_nat_vs_denovo.tsv", sep="\t")
    n30 = l3b[(l3b["is_nat"] == 1) & (l3b["layer"] == 30)].set_index("pdb_name")
    n36 = l3b[(l3b["is_nat"] == 1) & (l3b["layer"] == 36)].set_index("pdb_name")
    d30 = l3b[(l3b["is_nat"] == 0) & (l3b["layer"] == 30)].set_index("pdb_name")
    d36 = l3b[(l3b["is_nat"] == 0) & (l3b["layer"] == 36)].set_index("pdb_name")
    v["lens3B_nat_L30_L36_imp"] = [round(float(n30["imp"].mean()), 3), round(float(n36["imp"].mean()), 3)]
    v["lens3B_den_L30_L36_imp"] = [round(float(d30["imp"].mean()), 3), round(float(d36["imp"].mean()), 3)]
    v["lens3B_interaction_L30_L36_p"] = fmt_p(stats.mannwhitneyu(n36["imp"] - n30["imp"], d36["imp"] - d30["imp"]).pvalue)

    (OUT / "reproduced_values.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    summary_rows = [{"metric": k, "value": str(val)} for k, val in v.items()]
    pd.DataFrame(summary_rows).to_csv(OUT / "table1_summary.tsv", sep="\t", index=False)
    print(f"Reproduced {len(v)} headline metrics cleanly into {OUT}")
    for k, val in v.items():
        print(f"  {k:38s}: {val}")


if __name__ == "__main__":
    main()
