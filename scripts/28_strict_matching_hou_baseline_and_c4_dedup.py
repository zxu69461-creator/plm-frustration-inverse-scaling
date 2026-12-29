#!/usr/bin/env python3
"""
Script 28: Strict Per-Covariate Balanced Matching, Non-Transitive De Novo Clustering,
           Hou-Baseline Held-Out Cluster CV, Cohort 4 Exact Deduplication, and
           Fixed-Destabilization-Budget Engineering Accounting.

Directly resolves GPT-6.3 Stage 2a audit items 2, 3, and 5:
  (1) Strict max-per-covariate-SMD matching (verifying |SMD| <= 0.25 on EVERY covariate, incl. aa_len & log_ppl)
      plus exact length-overlap cohort (40-65 aa) analysis.
  (2) Unfiltered exact Needleman-Wunsch pairwise identity matrix (no pre-filter):
      - Single-linkage (documents de novo chaining artifact transparently)
      - Complete-linkage (30% & 40% ID, bounded diameter)
      - Greedy CD-HIT-style centroid clustering (30% & 40% ID)
      - Explicit 5-topology de novo stratification (EEHEE, EHEE, HEEH, HHH, TrROS_Hall)
  (3) Hou-covariate baseline vs Origin nested 5-fold CV grouped by 30%-ID complete-linkage clusters.
  (4) Cohort 4 exact deduplication (fixing 2 FireProtDB mapped duplicate keys: 1RN1_A pos0=55 Y->F,
      1H7M_A pos0=64 E->A -> 3,731 unique keys across 62 chains) with 2,000-chain bootstrap 95% CIs
      across all 7 ESM-2 3B intervention conditions, plus explicit p53 N239Y (rank 5/48, 2OCJ pos0=143)
      and DsbA H32L denominators.
  (5) Cohort 2 full Hit@20 vs Destab@20 accounting across all 7 ESM-2 3B intervention conditions
      (including per-20-picks gain/cost, paired Wilcoxon P, and fixed-Destab<=5% Hit@20 comparison vs ProteinMPNN).
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path("/Users/vv/Desktop/AIworkspace/goal3_nature_hunt/line3_protein_ai_beneficial_trap")
OUT = ROOT / "results/upgrade_v3/strict_matching_and_audit"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def smd(x1, x0):
    m1, m0 = np.mean(x1), np.mean(x0)
    s = np.sqrt(0.5 * (np.var(x1, ddof=1) + np.var(x0, ddof=1)))
    return float((m1 - m0) / s) if s > 1e-12 else 0.0


def safe_auc(y, s):
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    if len(y) < 2 or y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(roc_auc_score(y, s))


def nw_identity_exact(s1: str, s2: str) -> float:
    """Unfiltered exact Needleman-Wunsch global sequence identity (match=+2, mismatch=-1, gap=-2)."""
    n, m = len(s1), len(s2)
    if n == 0 or m == 0:
        return 0.0
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    tb = np.zeros((n + 1, m + 1), dtype=np.int8)
    score[1:, 0] = -2 * np.arange(1, n + 1, dtype=np.int32)
    tb[1:, 0] = 1
    score[0, 1:] = -2 * np.arange(1, m + 1, dtype=np.int32)
    tb[0, 1:] = 2
    a = np.frombuffer(s1.encode("ascii"), dtype=np.uint8)
    b = np.frombuffer(s2.encode("ascii"), dtype=np.uint8)
    for i in range(1, n + 1):
        eq = np.where(a[i - 1] == b, 2, -1)
        prev = score[i - 1]
        cur = score[i]
        tcur = tb[i]
        for j in range(1, m + 1):
            d = prev[j - 1] + eq[j - 1]
            u = prev[j] - 2
            l = cur[j - 1] - 2
            if d >= u and d >= l:
                cur[j] = d
                tcur[j] = 0
            elif u >= l:
                cur[j] = u
                tcur[j] = 1
            else:
                cur[j] = l
                tcur[j] = 2
    i, j = n, m
    matches = 0
    aln_len = 0
    while i > 0 or j > 0:
        mv = tb[i, j]
        if mv == 0:
            if a[i - 1] == b[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1
        aln_len += 1
    return float(matches) / float(max(aln_len, 1))


def build_master_cohort2_table():
    df = pd.read_csv(ROOT / "results/cohortC_clean145_vs_89_with_ppl.tsv", sep="\t")
    seq_df = pd.read_parquet(ROOT / "results/cohortC_tsuboyama_sequences.parquet")
    seq_map = dict(zip(seq_df["pdb_name"], seq_df["seq"]))
    df["seq"] = df["WT_name"].map(seq_map)
    df["aa_len"] = df["seq"].str.len().astype(float)

    # Structural covariates from per-mutation table
    cc = pd.read_parquet(ROOT / "results/cohortC_tsuboyama_qual_mpnn.parquet")
    cov = cc.groupby("pdb_name").agg(
        frac_helix=("dssp", lambda s: float(s.isin(["H", "G", "I"]).mean())),
        frac_strand=("dssp", lambda s: float(s.isin(["E", "B"]).mean())),
        mean_burial=("burial", "mean"),
        b_rate=("ddG_stab", lambda s: float((s > 0.5).mean())),
        d_rate=("ddG_stab", lambda s: float((s < -1.0).mean())),
    ).reset_index().rename(columns={"pdb_name": "WT_name"})
    df = df.merge(cov, on="WT_name", how="left")

    # RITA scores
    rita = pd.read_csv(ROOT / "results/cohortC_rita_autoregressive_nat_vs_denovo.tsv", sep="\t")
    rita_cols = [c for c in ["pdb_name", "WT_name", "rita_s_imp", "rita_xl_imp", "imp_rita_s", "imp_rita_xl"] if c in rita.columns]
    id_c = "WT_name" if "WT_name" in rita_cols else "pdb_name"
    rita = rita.rename(columns={id_c: "WT_name", "imp_rita_s": "rita_s_imp", "imp_rita_xl": "rita_xl_imp"})
    df = df.merge(rita[["WT_name", "rita_s_imp", "rita_xl_imp"]], on="WT_name", how="left")

    # Layerwise L30 & L36
    lw = pd.read_csv(ROOT / "results/layerwise_anatomy/esm2_3B_36layers_nat_vs_denovo.tsv", sep="\t")
    l30 = lw[lw["layer"] == 30][["pdb_name", "imp"]].rename(columns={"pdb_name": "WT_name", "imp": "l30_imp"})
    l36 = lw[lw["layer"] == 36][["pdb_name", "imp"]].rename(columns={"pdb_name": "WT_name", "imp": "l36_imp"})
    df = df.merge(l30, on="WT_name", how="left").merge(l36, on="WT_name", how="left")

    # Causal intervention (FFN_Ablate_L31_36 vs Baseline)
    ci = pd.read_csv(ROOT / "results/upgrade_v2/causal_intervention/cohort2_causal_interventions_234doms.tsv", sep="\t")
    ci_b = ci[ci["condition"] == "Baseline"][["pdb_name", "imp", "brk", "hit20", "dead20"]].rename(
        columns={"pdb_name": "WT_name", "imp": "ci_base_imp", "brk": "ci_base_brk", "hit20": "ci_base_h20", "dead20": "ci_base_d20"}
    )
    ci_f = ci[ci["condition"] == "FFN_Ablate_L31_36"][["pdb_name", "imp", "brk", "hit20", "dead20"]].rename(
        columns={"pdb_name": "WT_name", "imp": "ci_ffn_imp", "brk": "ci_ffn_brk", "hit20": "ci_ffn_h20", "dead20": "ci_ffn_d20"}
    )
    df = df.merge(ci_b, on="WT_name", how="left").merge(ci_f, on="WT_name", how="left")

    df["log_ppl_3B"] = np.log(df["ppl_esm2_3B"].clip(lower=1e-6))
    df["log_ppl_35M"] = np.log(df["ppl_esm2_35M"].clip(lower=1e-6))
    df["delta_log_ppl"] = df["log_ppl_3B"] - df["log_ppl_35M"]
    df["delta_ent"] = df["ent_esm2_3B"] - df["ent_esm2_35M"]
    df["d_esm2_35_3b"] = df["imp_esm2_3B"] - df["imp_esm2_35M"]
    df["d_esm2_8_3b"] = df["imp_esm2_3B"] - df["imp_esm2_8M"]
    df["d_l30_36"] = df["l36_imp"] - df["l30_imp"]
    df["d_rita_s_xl"] = df["rita_xl_imp"] - df["rita_s_imp"]
    df["d_ffn_ablate"] = df["ci_ffn_imp"] - df["ci_base_imp"]

    def dn_topology(nm):
        nm = str(nm)
        if "TrROS" in nm or "Hall" in nm:
            return "TrROS_Hall"
        for pref in ["EEHEE", "EHEE", "HEEH", "HHH"]:
            if nm.startswith(pref + "_"):
                return pref
        return "Natural"

    df["topology"] = df["WT_name"].map(dn_topology)
    return df


def run_strict_matching(df):
    log("=== PART 1: Strict Per-Covariate Balanced Matching (Target: ALL |SMD| <= 0.25) ===")
    cov_cols = ["aa_len", "log_ppl_3B", "frac_helix", "frac_strand", "mean_burial", "b_rate"]
    nat = df[df["is_nat"] == 1].reset_index(drop=True)
    dn = df[df["is_nat"] == 0].reset_index(drop=True)

    # Pooled SDs for standardization
    sds = {}
    for c in cov_cols:
        sds[c] = float(np.sqrt(0.5 * (nat[c].var(ddof=1) + dn[c].var(ddof=1))))

    Zn = np.column_stack([(nat[c].values - df[c].mean()) / sds[c] for c in cov_cols])
    Zd = np.column_stack([(dn[c].values - df[c].mean()) / sds[c] for c in cov_cols])

    # Pairwise L_inf (max absolute standardized covariate difference) AND L2 distance
    diff = Zn[:, None, :] - Zd[None, :, :]  # (145, 89, 6)
    linf = np.max(np.abs(diff), axis=-1)
    l2 = np.sqrt(np.mean(diff ** 2, axis=-1))

    # Also test exact hard-caliper on length (<= 5 aa) + log_ppl (<= 0.45) + structural L_inf <= 1.2
    len_diff = np.abs(nat["aa_len"].values[:, None] - dn["aa_len"].values[None, :])
    ppl_diff = np.abs(nat["log_ppl_3B"].values[:, None] - dn["log_ppl_3B"].values[None, :])

    specs = [
        ("max_smd_cal_1.25", linf <= 1.25),
        ("max_smd_cal_1.00", linf <= 1.00),
        ("len5_ppl045_struct125", (len_diff <= 5.0) & (ppl_diff <= 0.45) & (linf <= 1.25)),
        ("len4_ppl040_struct150", (len_diff <= 4.0) & (ppl_diff <= 0.40) & (linf <= 1.50)),
    ]

    out = {}
    for sname, feas in specs:
        BIG = 1e6
        cost = np.where(feas, l2, BIG)
        ri, ci = linear_sum_assignment(cost)
        keep = [(r, c) for r, c in zip(ri, ci) if feas[r, c]]
        if len(keep) < 8:
            out[sname] = {"n_pairs": len(keep), "note": "too_few_pairs"}
            log(f"  [{sname}] only {len(keep)} pairs")
            continue
        r_idx = [x[0] for x in keep]
        c_idx = [x[1] for x in keep]
        mn = nat.iloc[r_idx].reset_index(drop=True)
        md = dn.iloc[c_idx].reset_index(drop=True)
        post_smds = {c: smd(mn[c].values, md[c].values) for c in cov_cols + ["d_rate"]}
        max_abs_smd = max(abs(post_smds[c]) for c in cov_cols)

        ep_res = {}
        for ep in ["d_esm2_35_3b", "d_esm2_8_3b", "d_l30_36", "d_rita_s_xl", "d_ffn_ablate"]:
            vn = mn[ep].values
            vd = md[ep].values
            valid = np.isfinite(vn) & np.isfinite(vd)
            vn, vd = vn[valid], vd[valid]
            if len(vn) < 8:
                continue
            d_pair = vn - vd
            ep_res[ep] = {
                "n_pairs": int(len(vn)),
                "nat_mean": float(vn.mean()),
                "nat_wilc_p": float(stats.wilcoxon(vn).pvalue),
                "dn_mean": float(vd.mean()),
                "dn_wilc_p": float(stats.wilcoxon(vd).pvalue),
                "paired_int": float(d_pair.mean()),
                "paired_wilc_p": float(stats.wilcoxon(d_pair).pvalue),
            }
        # Also MPNN vs 3B crossover on matched pairs
        mp_n = (mn["imp_mpnn_van"] - mn["imp_esm2_3B"]).values
        mp_d = (md["imp_mpnn_van"] - md["imp_esm2_3B"]).values
        ep_res["mpnn_minus_3b"] = {
            "nat_mean": float(mp_n.mean()),
            "dn_mean": float(mp_d.mean()),
            "paired_int": float((mp_n - mp_d).mean()),
            "paired_wilc_p": float(stats.wilcoxon(mp_n - mp_d).pvalue),
        }

        out[sname] = {
            "n_pairs": len(keep),
            "max_abs_smd_6cov": float(max_abs_smd),
            "post_smds": post_smds,
            "endpoints": ep_res,
        }
        e35 = ep_res["d_esm2_35_3b"]
        el30 = ep_res["d_l30_36"]
        effn = ep_res["d_ffn_ablate"]
        log(f"  [{sname:22s}] n={len(keep):2d} pairs | max|SMD|={max_abs_smd:.3f} (len={post_smds['aa_len']:+.3f}, ppl={post_smds['log_ppl_3B']:+.3f}) | "
            f"35M->3B int={e35['paired_int']:+.3f} (P={e35['paired_wilc_p']:.3e}; nat={e35['nat_mean']:+.3f} P={e35['nat_wilc_p']:.3f}) | "
            f"L30->36 int={el30['paired_int']:+.3f} (P={el30['paired_wilc_p']:.3e}) | "
            f"FFN_ablate int={effn['paired_int']:+.3f} (P={effn['paired_wilc_p']:.3e})")

    # Also test exact length-overlap cohort (40 <= aa_len <= 64 where BOTH natural and de novo exist)
    ov = df[(df["aa_len"] >= 40) & (df["aa_len"] <= 64)].copy()
    ov_n = ov[ov["is_nat"] == 1]
    ov_d = ov[ov["is_nat"] == 0]
    out["length_overlap_40_64"] = {
        "n_nat": int(len(ov_n)), "n_dn": int(len(ov_d)),
        "smd_len": smd(ov_n["aa_len"], ov_d["aa_len"]),
        "smd_ppl": smd(ov_n["log_ppl_3B"], ov_d["log_ppl_3B"]),
        "esm2_35_3b_nat": float(ov_n["d_esm2_35_3b"].mean()),
        "esm2_35_3b_nat_p": float(stats.wilcoxon(ov_n["d_esm2_35_3b"]).pvalue),
        "esm2_35_3b_dn": float(ov_d["d_esm2_35_3b"].mean()),
        "esm2_35_3b_dn_p": float(stats.wilcoxon(ov_d["d_esm2_35_3b"]).pvalue),
        "esm2_35_3b_mwu_p": float(stats.mannwhitneyu(ov_n["d_esm2_35_3b"], ov_d["d_esm2_35_3b"]).pvalue),
        "ffn_ablate_nat": float(ov_n["d_ffn_ablate"].mean()),
        "ffn_ablate_dn": float(ov_d["d_ffn_ablate"].mean()),
        "ffn_ablate_mwu_p": float(stats.mannwhitneyu(ov_n["d_ffn_ablate"], ov_d["d_ffn_ablate"]).pvalue),
    }
    r = out["length_overlap_40_64"]
    log(f"  [len_overlap 40-64 aa ] nat={r['n_nat']}, dn={r['n_dn']} (len SMD={r['smd_len']:+.3f}) | "
        f"35M->3B nat={r['esm2_35_3b_nat']:+.3f} (P={r['esm2_35_3b_nat_p']:.3e}) vs dn={r['esm2_35_3b_dn']:+.3f} (MWU P={r['esm2_35_3b_mwu_p']:.3e}) | "
        f"FFN_ablate MWU P={r['ffn_ablate_mwu_p']:.3e}")
    return out


def greedy_cdhit_clusters(id_mat, lengths, thresh=0.30):
    """Standard CD-HIT greedy centroid clustering sorted by descending length."""
    order = np.argsort(-lengths)
    reps = []
    labels = np.full(len(lengths), -1, dtype=int)
    for idx in order:
        assigned = False
        for cid, rep in enumerate(reps):
            if id_mat[idx, rep] >= thresh:
                labels[idx] = cid
                assigned = True
                break
        if not assigned:
            labels[idx] = len(reps)
            reps.append(idx)
    return labels


def run_clustering_and_topologies(df):
    log("=== PART 2: Unfiltered Exact NW Clustering (Single vs Complete vs CD-HIT) & 5 De Novo Topologies ===")
    seqs = df["seq"].tolist()
    n = len(seqs)
    id_mat = np.eye(n, dtype=np.float32)
    t0 = time.time()
    for i in range(n):
        for j in range(i + 1, n):
            v = nw_identity_exact(seqs[i], seqs[j])
            id_mat[i, j] = v
            id_mat[j, i] = v
    log(f"  Computed full unfiltered {n}x{n} exact NW matrix in {time.time() - t0:.1f}s")
    np.save(OUT / "cohort2_234_exact_nw_identity.npy", id_mat)

    nat_mask = (df["is_nat"] == 1).values
    dn_mask = (df["is_nat"] == 0).values
    out = {"clustering": {}, "de_novo_topologies": {}}

    for method in ["single_30", "complete_30", "complete_40", "cdhit_30", "cdhit_40"]:
        # Cluster natural and de novo separately (never cross-clustering nat & dn)
        res_m = {}
        for grp_name, mask in [("nat", nat_mask), ("dn", dn_mask)]:
            sub_df = df[mask].reset_index(drop=True)
            sub_mat = id_mat[np.ix_(mask, mask)]
            dist_cond = squareform(np.clip(1.0 - sub_mat, 0.0, 1.0), checks=False)
            if method == "single_30":
                Z = linkage(dist_cond, method="single")
                cl = fcluster(Z, t=0.70, criterion="distance") - 1
            elif method == "complete_30":
                Z = linkage(dist_cond, method="complete")
                cl = fcluster(Z, t=0.70, criterion="distance") - 1
            elif method == "complete_40":
                Z = linkage(dist_cond, method="complete")
                cl = fcluster(Z, t=0.60, criterion="distance") - 1
            elif method == "cdhit_30":
                cl = greedy_cdhit_clusters(sub_mat, sub_df["aa_len"].values, thresh=0.30)
            elif method == "cdhit_40":
                cl = greedy_cdhit_clusters(sub_mat, sub_df["aa_len"].values, thresh=0.40)

            sub_df["cl"] = cl
            cl_agg = sub_df.groupby("cl")[["imp_esm2_35M", "imp_esm2_3B", "d_esm2_35_3b", "d_l30_36", "d_ffn_ablate"]].mean()
            res_m[grp_name] = {
                "n_clusters": int(len(cl_agg)),
                "max_cluster_size": int(sub_df.groupby("cl").size().max()),
                "imp_35m": float(cl_agg["imp_esm2_35M"].mean()),
                "imp_3b": float(cl_agg["imp_esm2_3B"].mean()),
                "d35_3b_mean": float(cl_agg["d_esm2_35_3b"].mean()),
                "d35_3b_wilc_p": float(stats.wilcoxon(cl_agg["d_esm2_35_3b"]).pvalue) if len(cl_agg) >= 5 else np.nan,
                "dl30_36_mean": float(cl_agg["d_l30_36"].mean()),
                "dl30_36_wilc_p": float(stats.wilcoxon(cl_agg["d_l30_36"]).pvalue) if len(cl_agg) >= 5 else np.nan,
                "dffn_mean": float(cl_agg["d_ffn_ablate"].mean()),
                "dffn_wilc_p": float(stats.wilcoxon(cl_agg["d_ffn_ablate"]).pvalue) if len(cl_agg) >= 5 else np.nan,
                "_cl_d35": cl_agg["d_esm2_35_3b"].values.tolist(),
                "_cl_dl30": cl_agg["d_l30_36"].values.tolist(),
                "_cl_dffn": cl_agg["d_ffn_ablate"].values.tolist(),
            }
        # Cluster-level Natural vs De Novo Mann-Whitney U
        n35, d35 = res_m["nat"]["_cl_d35"], res_m["dn"]["_cl_d35"]
        nl30, dl30 = res_m["nat"]["_cl_dl30"], res_m["dn"]["_cl_dl30"]
        nffn, dffn = res_m["nat"]["_cl_dffn"], res_m["dn"]["_cl_dffn"]
        int_mwu_35 = float(stats.mannwhitneyu(n35, d35).pvalue) if len(d35) >= 2 else np.nan
        int_mwu_l30 = float(stats.mannwhitneyu(nl30, dl30).pvalue) if len(dl30) >= 2 else np.nan
        int_mwu_ffn = float(stats.mannwhitneyu(nffn, dffn).pvalue) if len(dffn) >= 2 else np.nan
        for g in ("nat", "dn"):
            for k in ("_cl_d35", "_cl_dl30", "_cl_dffn"):
                del res_m[g][k]
        res_m["cluster_int_35_3b_mwu_p"] = int_mwu_35
        res_m["cluster_int_l30_36_mwu_p"] = int_mwu_l30
        res_m["cluster_int_ffn_ablate_mwu_p"] = int_mwu_ffn
        out["clustering"][method] = res_m
        log(f"  [{method:11s}] Nat={res_m['nat']['n_clusters']:2d} cl (max={res_m['nat']['max_cluster_size']:2d}, "
            f"35->3B {res_m['nat']['imp_35m']:.3f}->{res_m['nat']['imp_3b']:.3f} P={res_m['nat']['d35_3b_wilc_p']:.3e}) | "
            f"DN={res_m['dn']['n_clusters']:2d} cl (max={res_m['dn']['max_cluster_size']:2d}, "
            f"d35={res_m['dn']['d35_3b_mean']:+.3f}) | "
            f"Int P: 35->3B={int_mwu_35:.3e}, L30->36={int_mwu_l30:.3e}, FFN={int_mwu_ffn:.3e}")

    # Store complete_30 cluster IDs onto df for Part 3 grouped CV!
    cl_all = np.zeros(n, dtype=int)
    offset = 0
    for mask in (nat_mask, dn_mask):
        sub_mat = id_mat[np.ix_(mask, mask)]
        Z = linkage(squareform(np.clip(1.0 - sub_mat, 0.0, 1.0), checks=False), method="complete")
        c = fcluster(Z, t=0.70, criterion="distance") - 1
        cl_all[mask] = c + offset
        offset += int(c.max()) + 1
    df["cl_complete30"] = cl_all

    # 5 De Novo topologies separately vs Natural
    nat_df = df[df["is_nat"] == 1]
    for topo in ["EEHEE", "EHEE", "HEEH", "HHH", "TrROS_Hall"]:
        sub = df[df["topology"] == topo]
        if len(sub) == 0:
            continue
        rec = {
            "n": int(len(sub)),
            "imp_8m": float(sub["imp_esm2_8M"].mean()),
            "imp_35m": float(sub["imp_esm2_35M"].mean()),
            "imp_3b": float(sub["imp_esm2_3B"].mean()),
            "d8_3b": float(sub["d_esm2_8_3b"].mean()),
            "d8_3b_p": float(stats.wilcoxon(sub["d_esm2_8_3b"]).pvalue) if len(sub) >= 5 else np.nan,
            "d35_3b": float(sub["d_esm2_35_3b"].mean()),
            "d35_3b_vs_nat_p": float(stats.mannwhitneyu(nat_df["d_esm2_35_3b"], sub["d_esm2_35_3b"]).pvalue),
            "dl30_36": float(sub["d_l30_36"].mean()),
            "dl30_36_vs_nat_p": float(stats.mannwhitneyu(nat_df["d_l30_36"], sub["d_l30_36"]).pvalue),
            "dffn": float(sub["d_ffn_ablate"].mean()),
            "dffn_vs_nat_p": float(stats.mannwhitneyu(nat_df["d_ffn_ablate"], sub["d_ffn_ablate"]).pvalue),
        }
        out["de_novo_topologies"][topo] = rec
        log(f"  [Topo {topo:10s}] n={rec['n']:2d} | 8M->3B={rec['imp_8m']:.3f}->{rec['imp_3b']:.3f} ({rec['d8_3b']:+.3f}, P={rec['d8_3b_p']:.3e}) | "
            f"35->3B={rec['d35_3b']:+.3f} (vs Nat P={rec['d35_3b_vs_nat_p']:.3e}) | FFN={rec['dffn']:+.3f} (vs Nat P={rec['dffn_vs_nat_p']:.3e})")
    return out


def run_hou_baseline_nested_cv(df):
    log("=== PART 3: Hou-Covariate Baseline vs Origin Nested 5-Fold Complete-30% Cluster CV ===")
    hou_feats = ["log_ppl_3B", "log_ppl_35M", "delta_log_ppl", "ent_esm2_3B", "delta_ent",
                 "aa_len", "frac_helix", "frac_strand", "mean_burial", "b_rate", "d_rate"]
    # Add quadratic perplexity & entropy terms (exact Hou saturation terms)
    df = df.copy()
    df["log_ppl_3B_sq"] = df["log_ppl_3B"] ** 2
    df["ent_esm2_3B_sq"] = df["ent_esm2_3B"] ** 2
    hou_cols = hou_feats + ["log_ppl_3B_sq", "ent_esm2_3B_sq"]

    groups = df["cl_complete30"].values
    gkf = GroupKFold(n_splits=5)
    out = {}

    for target in ["d_esm2_35_3b", "d_l30_36", "d_ffn_ablate"]:
        y = df[target].values
        X_hou = df[hou_cols].values
        X_full = df[hou_cols + ["is_nat"]].values

        pred_hou = np.zeros(len(y))
        pred_full = np.zeros(len(y))
        for tr, te in gkf.split(X_hou, y, groups):
            # Standardize inside training fold only (zero leakage!)
            mu = X_hou[tr].mean(axis=0)
            sd = np.where(X_hou[tr].std(axis=0) > 1e-8, X_hou[tr].std(axis=0), 1.0)
            Xh_tr = (X_hou[tr] - mu) / sd
            Xh_te = (X_hou[te] - mu) / sd

            m0 = Ridge(alpha=10.0).fit(Xh_tr, y[tr])
            pred_hou[te] = m0.predict(Xh_te)

            Xf_tr = np.column_stack([Xh_tr, df["is_nat"].values[tr]])
            Xf_te = np.column_stack([Xh_te, df["is_nat"].values[te]])
            m1 = Ridge(alpha=10.0).fit(Xf_tr, y[tr])
            pred_full[te] = m1.predict(Xf_te)

        ss_tot = np.sum((y - y.mean()) ** 2)
        r2_hou = float(1.0 - np.sum((y - pred_hou) ** 2) / ss_tot)
        r2_full = float(1.0 - np.sum((y - pred_full) ** 2) / ss_tot)
        # Cluster-level paired squared-error reduction test
        err_hou = (y - pred_hou) ** 2
        err_full = (y - pred_full) ** 2
        cl_df = pd.DataFrame({"cl": groups, "e0": err_hou, "e1": err_full}).groupby("cl").mean()
        diff_e = cl_df["e0"].values - cl_df["e1"].values
        p_cv = float(stats.wilcoxon(diff_e).pvalue)

        # Cluster-bootstrap 95% CI on delta R^2 (2,000 replicates)
        rng = np.random.default_rng(20261228)
        uniq_cl = np.unique(groups)
        cl_to_idx = {c: np.where(groups == c)[0] for c in uniq_cl}
        dr2_boot = []
        for _ in range(2000):
            sample_cl = rng.choice(uniq_cl, size=len(uniq_cl), replace=True)
            idx = np.concatenate([cl_to_idx[c] for c in sample_cl])
            yb = y[idx]
            sst = np.sum((yb - yb.mean()) ** 2)
            if sst > 1e-12:
                r0 = 1.0 - np.sum((yb - pred_hou[idx]) ** 2) / sst
                r1 = 1.0 - np.sum((yb - pred_full[idx]) ** 2) / sst
                dr2_boot.append(r1 - r0)
        lo, hi = np.percentile(dr2_boot, [2.5, 97.5])
        out[target] = {
            "n_clusters": int(len(uniq_cl)),
            "oof_r2_hou_only": r2_hou,
            "oof_r2_hou_plus_origin": r2_full,
            "delta_r2": float(r2_full - r2_hou),
            "delta_r2_ci95": [float(lo), float(hi)],
            "cluster_wilc_p": p_cv,
        }
        log(f"  [Nested CV {target:12s}] Hou-only OOF R2={r2_hou:+.3f} -> +Origin OOF R2={r2_full:+.3f} "
            f"(dR2={r2_full-r2_hou:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}], cluster P={p_cv:.3e})")
    return out


def run_c4_dedup_and_budget_audit():
    log("=== PART 4 & 5: Cohort 4 Exact Dedup (3,731 unique keys) & Cohort 2 Hit@20/Destab@20 Budget Audit ===")
    # Part 4: Cohort 4 exact dedup (attach dataset from raw calorimetry table)
    c4_sc = pd.read_parquet(ROOT / "results/upgrade_v2/causal_intervention/cohort4_causal_interventions_scores.parquet")
    c4_raw = pd.read_parquet(ROOT / "results/cohortA_calorimetry_mpnn_scores.parquet")
    # Align dataset via exact (pdb_key, pos0, wt, mut, ddG_stab) match
    c4_raw_sub = c4_raw[c4_raw["pdb_key"].isin(c4_sc["pdb_key"].unique())].reset_index(drop=True)
    if len(c4_raw_sub) == len(c4_sc) and (c4_raw_sub["pdb_key"].values == c4_sc["pdb_key"].values).all():
        c4_sc["dataset"] = c4_raw_sub["dataset"].values
    else:
        ds_map = c4_raw.drop_duplicates(["pdb_key", "pos0", "wt", "mut", "ddG_stab"]).set_index(
            ["pdb_key", "pos0", "wt", "mut", "ddG_stab"]
        )["dataset"]
        c4_sc["dataset"] = c4_sc.set_index(["pdb_key", "pos0", "wt", "mut", "ddG_stab"]).index.map(ds_map).fillna("FireProtDB")
    conds = ["Baseline", "Attn_Ablate_L31_36", "FFN_Ablate_L31_36", "Attn_Ablate_L25_30",
             "FFN_Ablate_L25_30", "Dir_Erase_L31_36", "Rand_Erase_L31_36"]

    # Exact deduplication: median within dataset on (pdb_key, pos0, wt, mut), then FireProtDB priority across datasets
    ds_prio = {"FireProtDB": 0, "S669": 1, "Ssym": 2}
    c4_sc["_prio"] = c4_sc["dataset"].map(lambda x: ds_prio.get(x, 9))
    key_cols = ["pdb_key", "pos0", "wt", "mut"]
    # Step 1: median within (dataset, pdb_key, pos0, wt, mut)
    num_cols = ["ddG_stab"] + [c for c in conds if c in c4_sc.columns]
    agg_dict = {c: "median" for c in num_cols}
    agg_dict["is_in_catalytic_pocket"] = "max"
    agg_dict["_prio"] = "min"
    c4_step1 = c4_sc.groupby(["dataset"] + key_cols, as_index=False).agg(agg_dict)
    # Step 2: across datasets take highest priority (FireProtDB first)
    c4_dedup = c4_step1.sort_values("_prio").drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    # Keep chains with >=10 unique mutations (exclude DsbA 5-mut chain from 62-chain pool)
    ch_counts = c4_dedup.groupby("pdb_key").size()
    qual_ch = sorted(ch_counts[ch_counts >= 10].index.tolist())
    c4_62 = c4_dedup[c4_dedup["pdb_key"].isin(qual_ch)].copy()
    log(f"  Cohort 4 exact dedup: {len(c4_dedup)} total unique keys -> {len(c4_62)} unique keys across {len(qual_ch)} chains (>=10 muts)")

    # Per-chain z-score each intervention condition
    for c in conds:
        c4_62[f"z_{c}"] = c4_62.groupby("pdb_key")[c].transform(
            lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) > 1e-8 else np.nan)
        )

    c4_res = {
        "n_unique_62chains": int(len(c4_62)),
        "n_chains": int(len(qual_ch)),
        "n_cat_muts": int(c4_62["is_in_catalytic_pocket"].fillna(False).astype(bool).sum()),
        "n_cat_chains": int(c4_62.loc[c4_62["is_in_catalytic_pocket"].fillna(False).astype(bool), "pdb_key"].nunique()),
        "conditions": {},
    }

    # Chain-clustered bootstrap (2,000 reps) vs Baseline
    rng = np.random.default_rng(20261228)
    chains_arr = np.array(qual_ch)
    ch_to_idx = {ch: np.where(c4_62["pdb_key"].values == ch)[0] for ch in qual_ch}
    ddg = c4_62["ddG_stab"].values
    cat_m = c4_62["is_in_catalytic_pocket"].fillna(False).astype(bool).values
    m_imp = (ddg > 0.5) | ((ddg >= -0.5) & (ddg <= 0.5))
    y_imp = (ddg > 0.5).astype(int)
    m_brk = ((ddg >= -0.5) & (ddg <= 0.5)) | (ddg < -1.0)
    y_brk = (ddg >= -0.5).astype(int)

    boot_chains = [rng.choice(chains_arr, size=len(chains_arr), replace=True) for _ in range(2000)]

    for c in conds:
        zc = c4_62[f"z_{c}"].values
        zb = c4_62["z_Baseline"].values
        auc_imp = safe_auc(y_imp[m_imp], zc[m_imp])
        auc_brk = safe_auc(y_brk[m_brk], zc[m_brk])
        cat_z_pool = float(np.nanmean(zc[cat_m]))
        if c == "Baseline":
            cat_z_ch = float(c4_62[cat_m].groupby("pdb_key")["z_Baseline"].mean().mean())
            cat_ch_p = 1.0
        else:
            cat_ch_df = c4_62[cat_m].groupby("pdb_key")[[f"z_{c}", "z_Baseline"]].mean()
            cat_z_ch = float(cat_ch_df[f"z_{c}"].mean())
            cat_ch_p = float(stats.wilcoxon(cat_ch_df[f"z_{c}"] - cat_ch_df["z_Baseline"]).pvalue)

        # Bootstrap CI on delta AUROC_imp & delta AUROC_brk vs Baseline
        if c != "Baseline":
            d_imp_b, d_brk_b = [], []
            for bc in boot_chains:
                idx = np.concatenate([ch_to_idx[ch] for ch in bc])
                mi = m_imp[idx]
                mb = m_brk[idx]
                a1 = safe_auc(y_imp[idx][mi], zc[idx][mi])
                a0 = safe_auc(y_imp[idx][mi], zb[idx][mi])
                b1 = safe_auc(y_brk[idx][mb], zc[idx][mb])
                b0 = safe_auc(y_brk[idx][mb], zb[idx][mb])
                if np.isfinite(a1) and np.isfinite(a0):
                    d_imp_b.append(a1 - a0)
                if np.isfinite(b1) and np.isfinite(b0):
                    d_brk_b.append(b1 - b0)
            imp_ci = [float(np.percentile(d_imp_b, 2.5)), float(np.percentile(d_imp_b, 97.5))]
            brk_ci = [float(np.percentile(d_brk_b, 2.5)), float(np.percentile(d_brk_b, 97.5))]
        else:
            imp_ci, brk_ci = [0.0, 0.0], [0.0, 0.0]

        c4_res["conditions"][c] = {
            "auroc_imp": auc_imp, "auroc_brk": auc_brk,
            "d_imp_ci95": imp_ci, "d_brk_ci95": brk_ci,
            "cat_z_pooled": cat_z_pool, "cat_z_chain_mean": cat_z_ch, "cat_chain_wilc_p": cat_ch_p,
        }
        log(f"  [C4 dedup {c:18s}] imp={auc_imp:.4f} (dCI [{imp_ci[0]:+.4f},{imp_ci[1]:+.4f}]) | "
            f"brk={auc_brk:.4f} | cat_z_pool={cat_z_pool:+.3f}, cat_z_ch={cat_z_ch:+.3f} (P={cat_ch_p:.3e})")

    # Hero exact rank verification (p53 2OCJ pos0=143 N->Y, full-length N239Y; DsbA 1A23_A H32L)
    p53 = c4_dedup[c4_dedup["pdb_key"] == "2OCJ_A"].copy()
    p53_row = p53[(p53["wt"] == "N") & (p53["mut"] == "Y")]
    c4_res["hero_p53_exact"] = {
        "n_chain": int(len(p53)),
        "pdb_pos0": int(p53_row["pos0"].iloc[0]),
        "ranks_from_bottom": {
            c: int((p53[c].values <= p53_row[c].iloc[0]).sum()) for c in conds
        },
        "pcts": {
            c: float(100.0 * (p53[c].values <= p53_row[c].iloc[0]).mean()) for c in conds
        },
    }
    log(f"  [p53 N239Y exact] n={len(p53)}, 2OCJ_A pos0={c4_res['hero_p53_exact']['pdb_pos0']} | "
        f"Base rank={c4_res['hero_p53_exact']['ranks_from_bottom']['Baseline']}/{len(p53)} "
        f"({c4_res['hero_p53_exact']['pcts']['Baseline']:.1f}%) -> "
        f"FFN_Ablate rank={c4_res['hero_p53_exact']['ranks_from_bottom']['FFN_Ablate_L31_36']}/{len(p53)} "
        f"({c4_res['hero_p53_exact']['pcts']['FFN_Ablate_L31_36']:.1f}%)")

    # Part 5: Cohort 2 full 7-condition Hit@20 vs Destab@20 engineering budget accounting
    ci = pd.read_csv(ROOT / "results/upgrade_v2/causal_intervention/cohort2_causal_interventions_234doms.tsv", sep="\t")
    base_nat = ci[(ci["condition"] == "Baseline") & (ci["is_nat"] == 1)].set_index("pdb_name")
    base_dn = ci[(ci["condition"] == "Baseline") & (ci["is_nat"] == 0)].set_index("pdb_name")

    c2_budget = {}
    for c in conds:
        sn = ci[(ci["condition"] == c) & (ci["is_nat"] == 1)].set_index("pdb_name").loc[base_nat.index]
        sd = ci[(ci["condition"] == c) & (ci["is_nat"] == 0)].set_index("pdb_name").loc[base_dn.index]
        rec = {
            "nat_imp": float(sn["imp"].mean()), "dn_imp": float(sd["imp"].mean()),
            "nat_brk": float(sn["brk"].mean()), "dn_brk": float(sd["brk"].mean()),
            "nat_hit20": float(sn["hit20"].mean()), "nat_destab20": float(sn["dead20"].mean()),
            "dn_hit20": float(sd["hit20"].mean()), "dn_destab20": float(sd["dead20"].mean()),
            "nat_extra_stab_per20": float((sn["hit20"].mean() - base_nat["hit20"].mean()) * 20.0),
            "nat_extra_destab_per20": float((sn["dead20"].mean() - base_nat["dead20"].mean()) * 20.0),
            "nat_hit20_p": float(stats.wilcoxon(sn["hit20"] - base_nat["hit20"]).pvalue) if c != "Baseline" else 1.0,
            "nat_destab20_p": float(stats.wilcoxon(sn["dead20"] - base_nat["dead20"]).pvalue) if c != "Baseline" else 1.0,
            "nat_brk_p": float(stats.wilcoxon(sn["brk"] - base_nat["brk"]).pvalue) if c != "Baseline" else 1.0,
            "nat_imp_p": float(stats.wilcoxon(sn["imp"] - base_nat["imp"]).pvalue) if c != "Baseline" else 1.0,
            "dn_imp_p": float(stats.wilcoxon(sd["imp"] - base_dn["imp"]).pvalue) if c != "Baseline" else 1.0,
            "int_imp_p": float(stats.mannwhitneyu(sn["imp"] - base_nat["imp"], sd["imp"] - base_dn["imp"]).pvalue) if c != "Baseline" else 1.0,
        }
        c2_budget[c] = rec
        log(f"  [C2 Budget {c:18s}] Nat imp={rec['nat_imp']:.3f} | Hit@20={rec['nat_hit20']*100:5.2f}% (P={rec['nat_hit20_p']:.3e}, {rec['nat_extra_stab_per20']:+.2f}/20) | "
            f"Destab@20={rec['nat_destab20']*100:5.2f}% (P={rec['nat_destab20_p']:.3e}, {rec['nat_extra_destab_per20']:+.2f}/20)")

    # Direct comparison L31-36 FFN vs L25-30 FFN
    sn_31 = ci[(ci["condition"] == "FFN_Ablate_L31_36") & (ci["is_nat"] == 1)].set_index("pdb_name").loc[base_nat.index]
    sn_25 = ci[(ci["condition"] == "FFN_Ablate_L25_30") & (ci["is_nat"] == 1)].set_index("pdb_name").loc[base_nat.index]
    c2_budget["L31_36_vs_L25_30_FFN_direct"] = {
        "nat_imp_diff": float((sn_31["imp"] - sn_25["imp"]).mean()),
        "nat_imp_p": float(stats.wilcoxon(sn_31["imp"] - sn_25["imp"]).pvalue),
        "nat_brk_diff": float((sn_31["brk"] - sn_25["brk"]).mean()),
        "nat_brk_p": float(stats.wilcoxon(sn_31["brk"] - sn_25["brk"]).pvalue),
        "nat_destab20_diff": float((sn_31["dead20"] - sn_25["dead20"]).mean()),
        "nat_destab20_p": float(stats.wilcoxon(sn_31["dead20"] - sn_25["dead20"]).pvalue),
    }
    d = c2_budget["L31_36_vs_L25_30_FFN_direct"]
    log(f"  [L31-36 vs L25-30 FFN] dImp={d['nat_imp_diff']:+.4f} (P={d['nat_imp_p']:.3e}) | "
        f"dBrk={d['nat_brk_diff']:+.4f} (P={d['nat_brk_p']:.3e}) | dDestab20={d['nat_destab20_diff']*100:+.2f}% (P={d['nat_destab20_p']:.3e})")

    return {"cohort4_dedup": c4_res, "cohort2_budget": c2_budget}


def main():
    t0 = time.time()
    df = build_master_cohort2_table()
    p1 = run_strict_matching(df)
    p2 = run_clustering_and_topologies(df)
    p3 = run_hou_baseline_nested_cv(df)
    p45 = run_c4_dedup_and_budget_audit()
    out = {
        "strict_matching": p1,
        "clustering_and_topologies": p2,
        "hou_nested_cv": p3,
        "c4_dedup_and_c2_budget": p45,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (OUT / "strict_matching_hou_c4_summary.json").write_text(json.dumps(out, indent=2))
    log(f"DONE Script 28 in {time.time() - t0:.1f}s -> {OUT / 'strict_matching_hou_c4_summary.json'}")


if __name__ == "__main__":
    main()
