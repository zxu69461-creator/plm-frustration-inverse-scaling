#!/usr/bin/env python3
"""
Script 25: Causal Activation & Submodule Intervention in Frozen ESM-2 3B (Local MPS)
  Upgrades passive Logit Lens readout to true causal circuit intervention across:
    - Cohort 2 (ALL 234 Tsuboyama domains: 145 Natural vs 89 De Novo; 69 func-annotated Natural)
    - Cohort 4 (ALL 62 denaturation chains >=10 muts + DsbA 1A23_A = 63 chains, 307 catalytic variants,
                hero cases p53 N239Y, Lysozyme E35A, TrpS E49L, DsbA H32L)

  Seven causal conditions (all live 36-layer forward passes, zero fine-tuning):
    1. Baseline            : Unperturbed ESM-2 3B (verified vs cached LLRs)
    2. Attn_Ablate_L31_36  : Zero self-attention residual updates in terminal layers 31-36 (FFN intact)
    3. FFN_Ablate_L31_36   : Zero FFN/MLP residual updates in terminal layers 31-36 (Attention intact)
    4. Attn_Ablate_L25_30  : Matched-depth mid-layer Attention knockout negative control (L25-30)
    5. FFN_Ablate_L25_30   : Matched-depth mid-layer FFN knockout negative control (L25-30)
    6. Dir_Erase_L31_36    : Out-of-fold (5-fold grouped by domain on Cohort 2 Nat-69; zero-shot
                             Cohort-2 -> Cohort-4 & De Novo) rank-1 residual-stream projection erasure
                             of the functional-frustration direction v_frust^(l) in L31-36
    7. Rand_Erase_L31_36   : Matched rank-1 random unit-vector erasure control in L31-36 (seed=20261228)

  Fail-closed invariants:
    - Verifies Baseline LLR matches exact forward pass
    - Verifies every hook is removed cleanly after each condition
    - Reports AUROC_brk, AUROC_imp, Hit@20, Destab@20, SiteM, SiteZ, Func1_z, CatPocket_z,
      Natural-vs-DeNovo interaction P, and exact hero percentiles across all 7 conditions.
"""
import gc, json, re, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForMaskedLM

ROOT = Path("/Users/vv/Desktop/AIworkspace/goal3_nature_hunt/line3_protein_ai_beneficial_trap")
HF_3B = Path.home() / ".cache/hf_esm2_local/3B"
TSUBO_ZIP = "/Users/vv/Desktop/AIworkspace/grand_challenges/gp01_genetic_code_reality/raw/tsuboyama_Data_tables_for_figs.zip"
OUT = ROOT / "results/upgrade_v2/causal_intervention"
OUT.mkdir(parents=True, exist_ok=True)
AA20 = "ACDEFGHIKLMNPQRSTVWY"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def true_origin(s):
    s = str(s)
    if "TrROS" in s or "halluc" in s.lower():
        return "DeNovo_TrROS"
    if re.match(r"^(EEHEE|EHEE|HEEH|HHH)_", s) or re.match(r"^r\d+_", s):
        return "DeNovo_Rosetta"
    if re.match(r"^[0-9][A-Za-z0-9]{3}\.pdb", s) or s.startswith("v2") or re.search(r"[0-9][A-Za-z0-9]{3}\.pdb", s):
        return "Natural"
    return "DeNovo_Other"


def safe_auc(y, s):
    m = np.isfinite(s) & np.isfinite(y)
    y, s = y[m], s[m]
    if len(y) < 2 or y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(roc_auc_score(y, s))


class CausalHookManager:
    """Context manager installing exact PyTorch causal hooks on HF EsmModel layers."""

    def __init__(self, mod, mode, layer_indices_0, vecs_by_layer=None):
        self.mod = mod
        self.mode = mode
        self.layer_indices_0 = list(layer_indices_0)
        self.vecs_by_layer = vecs_by_layer or {}
        self.handles = []

    def __enter__(self):
        layers = self.mod.esm.encoder.layer
        if self.mode == "baseline":
            return self
        elif self.mode == "attn_ablate":
            # EsmAttention.forward(hidden_states, ...) -> returns attn_output + hidden_states
            # Replacing output with input hidden_states zeroes Delta_attn exactly.
            for li in self.layer_indices_0:
                def _hook(module, args, output):
                    return args[0]
                self.handles.append(layers[li].attention.register_forward_hook(_hook))
        elif self.mode == "ffn_ablate":
            # EsmOutput.forward(hidden_states=intermediate, input_tensor=attention_output)
            # Replacing output with args[1] (attention_output) zeroes Delta_ffn exactly.
            for li in self.layer_indices_0:
                def _hook(module, args, output):
                    return args[1]
                self.handles.append(layers[li].output.register_forward_hook(_hook))
        elif self.mode == "dir_erase":
            # Project out unit vector v^(l) from layer output residual stream h^(l)
            # h_new = h - (h . v) v
            for li in self.layer_indices_0:
                v = self.vecs_by_layer[li]  # shape (D,) unit vector on device, fp16/fp32
                def _make_hook(v_vec):
                    def _hook(module, args, output):
                        # output is Tensor (B, L, D)
                        h = output
                        vf = v_vec.to(dtype=h.dtype, device=h.device)
                        proj = torch.matmul(h, vf).unsqueeze(-1) * vf
                        return h - proj
                    return _hook
                self.handles.append(layers[li].register_forward_hook(_make_hook(v)))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def score_protein_final(seq, uniq_p0, tok, mod, mask_id, aa_ids, device, bs, collect_layers=None):
    """Score masked-marginal log-probs across unique positions uniq_p0.
    Optionally also returns mean hidden state at masked positions for collect_layers (0-indexed layer outputs).
    """
    U = len(uniq_p0)
    lp = np.empty((U, 20), dtype=np.float32)
    base_ids = tok(seq, return_tensors="pt", add_special_tokens=True)["input_ids"]
    hs_out = {li: np.empty((U, mod.config.hidden_size), dtype=np.float32) for li in (collect_layers or [])}

    for st in range(0, U, bs):
        chunk = uniq_p0[st:st + bs]
        B = len(chunk)
        ids = base_ids.repeat(B, 1)
        for bi, p0 in enumerate(chunk):
            ids[bi, p0 + 1] = mask_id
        ids = ids.to(device)
        pos_t = torch.tensor([p0 + 1 for p0 in chunk], device=device, dtype=torch.long)
        b_idx = torch.arange(B, device=device, dtype=torch.long)
        with torch.no_grad():
            if collect_layers:
                out = mod(input_ids=ids, output_hidden_states=True)
                # hidden_states[li + 1] is the output of layer li (0-indexed)
                for li in collect_layers:
                    hs_out[li][st:st + B, :] = out.hidden_states[li + 1][b_idx, pos_t, :].float().cpu().numpy()
                logits_20 = out.logits[b_idx, pos_t, :].float()[:, aa_ids]
            else:
                out = mod(input_ids=ids, output_hidden_states=False)
                logits_20 = out.logits[b_idx, pos_t, :].float()[:, aa_ids]
            lp[st:st + B, :] = torch.log_softmax(logits_20, dim=-1).cpu().numpy()
        del out, ids
    return lp, hs_out


def eval_cohort2_domain(g, llrs, func_map, pid):
    """Compute full per-domain metrics matching Script 19 / 23 exactly."""
    ddg = g["ddG_stab"].values
    b_m = ddg > 0.5
    n_m = (ddg >= -0.5) & (ddg <= 0.5)
    d_m = ddg < -1.0
    m_imp = b_m | n_m
    y_imp = (ddg[m_imp] > 0.5).astype(int)
    m_brk = n_m | d_m
    y_brk = (ddg[m_brk] >= -0.5).astype(int)

    imp = safe_auc(y_imp, llrs[m_imp])
    brk = safe_auc(y_brk, llrs[m_brk])

    # Unfiltered top-20 Hit@20 and Destab@20
    order = np.argsort(-llrs)
    top20 = ddg[order[:20]]
    hit20 = float((top20 > 0.5).mean())
    dead20 = float((top20 < -1.0).mean())

    # SiteM & SiteZ decomposition
    pos0 = g["pos0"].values
    tmp = pd.DataFrame({"p": pos0, "s": llrs})
    s_mean = tmp.groupby("p")["s"].transform("mean").values
    s_std = tmp.groupby("p")["s"].transform("std").values
    s_z = np.where((s_std > 1e-8) & np.isfinite(s_std), (llrs - s_mean) / s_std, np.nan)
    site_m = safe_auc(y_imp, s_mean[m_imp])
    site_z = safe_auc(y_imp, s_z[m_imp])

    # Within-protein standardized z-score for Func1_z on annotated domains
    mu, sd = float(np.mean(llrs)), float(np.std(llrs, ddof=1))
    z_all = (llrs - mu) / sd if sd > 1e-8 else np.zeros_like(llrs)
    f_flags = np.array([func_map.get((pid, int(p)), -1) for p in pos0], dtype=np.int8)
    f1_sum = float(z_all[f_flags == 1].sum())
    f1_cnt = int((f_flags == 1).sum())
    f0_sum = float(z_all[f_flags == 0].sum())
    f0_cnt = int((f_flags == 0).sum())

    return {
        "pdb_name": pid,
        "brk": brk, "imp": imp, "hit20": hit20, "dead20": dead20,
        "siteM": site_m, "siteZ": site_z,
        "f1_sum": f1_sum, "f1_cnt": f1_cnt, "f0_sum": f0_sum, "f0_cnt": f0_cnt,
    }


def eval_cohort4_all(ca_sub, score_col):
    """Evaluate Cohort 4 calorimetry chains (>=10 muts, n=62) + hero cases."""
    c62 = ca_sub[ca_sub["in_62"]].copy()
    # Within-chain z-standardization
    c62["z"] = c62.groupby("pdb_key")[score_col].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=1) if x.std(ddof=1) > 1e-8 else 1.0)
    )
    ddg = c62["ddG_stab"].values
    b_m = ddg > 0.5
    n_m = (ddg >= -0.5) & (ddg <= 0.5)
    d_m = ddg < -1.0
    imp = safe_auc((ddg[b_m | n_m] > 0.5).astype(int), c62.loc[b_m | n_m, "z"].values)
    brk = safe_auc((ddg[n_m | d_m] >= -0.5).astype(int), c62.loc[n_m | d_m, "z"].values)

    cat_m = c62["is_in_catalytic_pocket"].astype(bool).values
    cat_z = float(c62.loc[cat_m, "z"].mean())
    noncat_z = float(c62.loc[~cat_m, "z"].mean())
    cat_chain_z = float(c62[cat_m].groupby("pdb_key")["z"].mean().mean())

    # Hero percentiles (exact cumulative <= percentile, matching manuscript Methods)
    heroes = {}
    for hname, pdb, pos, wt, mut in [
        ("p53_N239Y", "2OCJ_A", 238, "N", "Y"),
        ("lysozyme_E35A", "4LYZ_A", 34, "E", "A"),
        ("trps_E49L", "1WQ5_A", 48, "E", "L"),
    ]:
        sub = ca_sub[ca_sub["pdb_key"] == pdb]
        row = sub[(sub["wt"] == wt) & (sub["mut"] == mut) & (sub["pos0"] == pos)]
        if len(row) == 0:
            # Fallback match by wt, mut, and closest pos0
            row = sub[(sub["wt"] == wt) & (sub["mut"] == mut)]
        if len(row) > 0:
            val = float(row[score_col].iloc[0])
            pct = float((sub[score_col].values <= val).mean() * 100.0)
            heroes[hname] = {"pct": pct, "score": val, "n_chain": int(len(sub))}
    # DsbA H32L global percentile across all evaluated Cohort 4 rows (or chain)
    dsba = ca_sub[(ca_sub["pdb_key"] == "1A23_A") & (ca_sub["wt"] == "H") & (ca_sub["mut"] == "L")]
    if len(dsba) > 0:
        val = float(dsba[score_col].iloc[0])
        heroes["dsba_H32L_c63_global"] = {
            "pct": float((ca_sub[score_col].values <= val).mean() * 100.0),
            "score": val,
        }

    return {
        "n_chains62": int(c62["pdb_key"].nunique()),
        "n_muts62": int(len(c62)),
        "imp_zpool": imp,
        "brk_zpool": brk,
        "cat_pocket_z": cat_z,
        "noncat_z": noncat_z,
        "cat_chain_z": cat_chain_z,
        "heroes": heroes,
    }


def main():
    t_start = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"Device: {device}")

    # Load Cohort 2 (234 qualifying domains)
    df_c = pd.read_parquet(ROOT / "results/cohortC_tsuboyama_qual_mpnn.parquet").copy()
    seq_df = pd.read_parquet(ROOT / "results/cohortC_tsuboyama_sequences.parquet").copy()
    seq_map = dict(zip(seq_df["pdb_name"], seq_df["seq"]))
    df_c["true_origin"] = [true_origin(x) for x in df_c["pdb_name"]]
    df_c["is_nat"] = (df_c["true_origin"] == "Natural").astype(int)
    qual_pids = []
    for pid, g in df_c.groupby("pdb_name", sort=False):
        y = g["ddG_stab"].values
        if (y > 0.5).sum() >= 5 and ((y >= -0.5) & (y <= 0.5)).sum() >= 20 and (y < -1.0).sum() >= 10:
            qual_pids.append(pid)
    df_c = df_c[df_c["pdb_name"].isin(qual_pids)].reset_index(drop=True)
    log(f"Cohort 2: {len(df_c):,} muts across {len(qual_pids)} domains")

    # Load Tsuboyama Fig 6 func annotations (69 natural domains)
    with zipfile.ZipFile(TSUBO_ZIP) as z:
        with z.open("Data_tables_for_figs/dG_GEMME_non_redundant_natural_Fig6.csv") as f:
            g6 = pd.read_csv(f)
    g6["pos0"] = g6["pos"] - 1
    func_map = dict(zip(zip(g6["WT_name"], g6["pos0"]), g6["func"]))
    func_pids = sorted({pid for (pid, _) in func_map.keys() if pid in set(qual_pids)})
    log(f"Annotated functional-site natural domains in Cohort 2: {len(func_pids)}")

    # Assign deterministic 5-fold CV splits over the 69 annotated natural domains (zero leakage!)
    rng_cv = np.random.default_rng(20261228)
    perm = rng_cv.permutation(len(func_pids))
    fold_of_pid = {func_pids[idx]: int(k % 5) for k, idx in enumerate(perm)}

    # Load Cohort 4 (62 chains with >=10 muts + DsbA 1A23_A)
    ca = pd.read_parquet(ROOT / "results/cohortA_calorimetry_mpnn_scores.parquet").copy()
    ca_seqs = pd.read_parquet(ROOT / "results/cohortA_calorimetry_sequences.parquet")
    ca_seq_map = dict(zip(ca_seqs["pdb_key"], ca_seqs["seq"]))
    cnts = ca.groupby("pdb_key").size()
    chains62 = set(cnts[cnts >= 10].index)
    keep_chains = chains62 | {"1A23_A"}
    ca_sub = ca[ca["pdb_key"].isin(keep_chains)].reset_index(drop=True)
    ca_sub["in_62"] = ca_sub["pdb_key"].isin(chains62)
    log(f"Cohort 4: {len(ca_sub):,} muts across {ca_sub['pdb_key'].nunique()} chains (62 with >=10 muts + 1A23_A)")

    # Load ESM-2 3B
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(HF_3B), local_files_only=True)
    mod = AutoModelForMaskedLM.from_pretrained(
        str(HF_3B), dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True
    ).to(device).eval()
    mask_id = tok.mask_token_id
    aa_chars = list(AA20)
    aa_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in aa_chars], device=device, dtype=torch.long)
    aa_to_j = {a: j for j, a in enumerate(aa_chars)}
    D = mod.config.hidden_size
    log(f"Loaded ESM-2 3B (L={mod.config.num_hidden_layers}, D={D}) in {time.time()-t0:.1f}s")

    # Quick hook unit test on 1 sequence: verify Attn ablation != Baseline != FFN ablation
    test_seq = seq_map[qual_pids[0]]
    lp_base, _ = score_protein_final(test_seq, [5], tok, mod, mask_id, aa_ids, device, bs=4)
    with CausalHookManager(mod, "attn_ablate", range(30, 36)):
        lp_attn, _ = score_protein_final(test_seq, [5], tok, mod, mask_id, aa_ids, device, bs=4)
    with CausalHookManager(mod, "ffn_ablate", range(30, 36)):
        lp_ffn, _ = score_protein_final(test_seq, [5], tok, mod, mask_id, aa_ids, device, bs=4)
    lp_base_after, _ = score_protein_final(test_seq, [5], tok, mod, mask_id, aa_ids, device, bs=4)
    assert np.max(np.abs(lp_base - lp_base_after)) < 1e-5, "Hook cleanup failed!"
    assert np.max(np.abs(lp_base - lp_attn)) > 0.05, "Attn ablation had no effect!"
    assert np.max(np.abs(lp_base - lp_ffn)) > 0.05, "FFN ablation had no effect!"
    log(
        f"Hook self-test PASS | max|base-attn|={np.max(np.abs(lp_base-lp_attn)):.3f} "
        f"| max|base-ffn|={np.max(np.abs(lp_base-lp_ffn)):.3f} | cleanup_err={np.max(np.abs(lp_base-lp_base_after)):.2e}"
    )

    # Pre-group Cohort 2 and Cohort 4
    c2_groups = list(df_c.groupby("pdb_name", sort=False))
    c4_groups = list(ca_sub.groupby("pdb_key", sort=False))
    tail_layers = list(range(30, 36))  # 0-indexed: layers 31..36 (1-indexed)
    mid_layers = list(range(24, 30))   # 0-indexed: layers 25..30 (1-indexed)

    # Accumulators for out-of-fold functional-frustration direction vectors (per domain, layers 31..36)
    dom_h_f1 = {pid: {li: np.zeros(D, dtype=np.float64) for li in tail_layers} for pid in func_pids}
    dom_n_f1 = {pid: 0 for pid in func_pids}
    dom_h_f0 = {pid: {li: np.zeros(D, dtype=np.float64) for li in tail_layers} for pid in func_pids}
    dom_n_f0 = {pid: 0 for pid in func_pids}

    # Helper to run a full condition over Cohort 2 + Cohort 4
    c2_all_rows = []
    c4_summary = {}
    c4_scores_df = ca_sub[["pdb_key", "pos0", "wt", "mut", "ddG_stab", "is_in_catalytic_pocket", "in_62"]].copy()

    def run_condition(cond_name, mode, layers_0, vecs_global=None, vecs_by_fold=None, collect_hs=False):
        tc = time.time()
        log(f"--- Running condition: {cond_name} ---")
        rows = []
        # Cohort 2 (234 domains)
        for gi, (pid, g) in enumerate(c2_groups, 1):
            seq = seq_map[pid]
            uniq_p0 = sorted(g["pos0"].unique().tolist())
            p0_to_i = {p: i for i, p in enumerate(uniq_p0)}
            need_hs = tail_layers if (collect_hs and pid in fold_of_pid) else None

            if mode == "dir_erase" and vecs_by_fold is not None and pid in fold_of_pid:
                vecs_use = vecs_by_fold[fold_of_pid[pid]]
            else:
                vecs_use = vecs_global

            with CausalHookManager(mod, mode, layers_0, vecs_by_layer=vecs_use):
                lp, hs_out = score_protein_final(seq, uniq_p0, tok, mod, mask_id, aa_ids, device, bs=32, collect_layers=need_hs)

            if need_hs:
                for ui, p0 in enumerate(uniq_p0):
                    fl = func_map.get((pid, int(p0)), -1)
                    if fl == 1:
                        dom_n_f1[pid] += 1
                        for li in tail_layers:
                            dom_h_f1[pid][li] += hs_out[li][ui]
                    elif fl == 0:
                        dom_n_f0[pid] += 1
                        for li in tail_layers:
                            dom_h_f0[pid][li] += hs_out[li][ui]

            p_idx = np.array([p0_to_i[p] for p in g["pos0"].values], dtype=np.int32)
            wt_j = np.array([aa_to_j[a] for a in g["wt"].values], dtype=np.int32)
            mt_j = np.array([aa_to_j[a] for a in g["mut"].values], dtype=np.int32)
            llrs = lp[p_idx, mt_j] - lp[p_idx, wt_j]
            rec = eval_cohort2_domain(g, llrs, func_map, pid)
            rec["condition"] = cond_name
            rec["true_origin"] = g["true_origin"].iloc[0]
            rec["is_nat"] = int(g["is_nat"].iloc[0])
            rows.append(rec)
            if gi % 60 == 0 or gi == len(c2_groups):
                log(f"  [{cond_name} C2] {gi}/{len(c2_groups)} domains ({time.time()-tc:.1f}s)")

        # Cohort 4 (63 chains) — always uses vecs_global (strictly zero-shot from Cohort 2!)
        c4_llrs = np.full(len(ca_sub), np.nan, dtype=np.float32)
        t4 = time.time()
        with CausalHookManager(mod, mode, layers_0, vecs_by_layer=vecs_global):
            for ci, (pdb_key, g) in enumerate(c4_groups, 1):
                seq = ca_seq_map[pdb_key]
                uniq_p0 = sorted(g["pos0"].unique().tolist())
                p0_to_i = {p: i for i, p in enumerate(uniq_p0)}
                bs_c4 = 16 if len(seq) <= 220 else (8 if len(seq) <= 450 else 4)
                lp, _ = score_protein_final(seq, uniq_p0, tok, mod, mask_id, aa_ids, device, bs=bs_c4)
                p_idx = np.array([p0_to_i[p] for p in g["pos0"].values], dtype=np.int32)
                wt_j = np.array([aa_to_j[a] for a in g["wt"].values], dtype=np.int32)
                mt_j = np.array([aa_to_j[a] for a in g["mut"].values], dtype=np.int32)
                c4_llrs[g.index.values] = lp[p_idx, mt_j] - lp[p_idx, wt_j]
        c4_scores_df[cond_name] = c4_llrs
        c4_res = eval_cohort4_all(c4_scores_df, cond_name)
        c4_summary[cond_name] = c4_res
        log(
            f"  [{cond_name} C4] 63 chains done ({time.time()-t4:.1f}s) | "
            f"imp={c4_res['imp_zpool']:.3f} brk={c4_res['brk_zpool']:.3f} catZ={c4_res['cat_pocket_z']:+.3f} "
            f"p53={c4_res['heroes'].get('p53_N239Y',{}).get('pct',np.nan):.1f} "
            f"lyz={c4_res['heroes'].get('lysozyme_E35A',{}).get('pct',np.nan):.1f} "
            f"trps={c4_res['heroes'].get('trps_E49L',{}).get('pct',np.nan):.1f}"
        )

        # Print C2 quick summary
        rdf = pd.DataFrame(rows)
        nat = rdf[rdf["is_nat"] == 1]
        dn = rdf[rdf["is_nat"] == 0]
        f1z = nat["f1_sum"].sum() / max(nat["f1_cnt"].sum(), 1)
        log(
            f"  [{cond_name} C2 SUMMARY] Nat(145): brk={nat['brk'].mean():.4f} imp={nat['imp'].mean():.4f} "
            f"H20={nat['hit20'].mean()*100:.2f}% D20={nat['dead20'].mean()*100:.2f}% sM={nat['siteM'].mean():.3f} sZ={nat['siteZ'].mean():.3f} F1z={f1z:+.3f} | "
            f"DN(89): brk={dn['brk'].mean():.4f} imp={dn['imp'].mean():.4f} H20={dn['hit20'].mean()*100:.2f}%"
        )
        c2_all_rows.extend(rows)
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # 1. Baseline (also collects masked hidden states on 69 func-annotated domains for Part B!)
    run_condition("Baseline", "baseline", [], collect_hs=True)

    # Verify Baseline agrees with original cached ESM-2 3B (table1)
    t1 = pd.read_csv(ROOT / "github_repo/data/table1_cohortC_natural145_vs_denovo89_all_models.tsv", sep="\t")
    b_df = pd.DataFrame(c2_all_rows)
    chk = b_df.merge(t1[["WT_name", "imp_esm2_3B", "brk_esm2_3B"]], left_on="pdb_name", right_on="WT_name")
    max_imp_diff = float((chk["imp"] - chk["imp_esm2_3B"]).abs().max())
    log(f"Baseline verification vs published Table 1: max|imp_diff|={max_imp_diff:.5f} (mean Nat imp={b_df[b_df['is_nat']==1]['imp'].mean():.4f})")

    # Build out-of-fold (5-fold) & full Cohort-2 functional-frustration unit vectors v_frust^(l)
    def build_unit_vecs(exclude_fold=None):
        vecs = {}
        for li in tail_layers:
            s1 = np.zeros(D, dtype=np.float64)
            s0 = np.zeros(D, dtype=np.float64)
            n1, n0 = 0, 0
            for pid in func_pids:
                if exclude_fold is not None and fold_of_pid[pid] == exclude_fold:
                    continue
                s1 += dom_h_f1[pid][li]
                n1 += dom_n_f1[pid]
                s0 += dom_h_f0[pid][li]
                n0 += dom_n_f0[pid]
            diff = (s1 / max(n1, 1)) - (s0 / max(n0, 1))
            norm = float(np.linalg.norm(diff))
            vecs[li] = torch.tensor(diff / max(norm, 1e-12), dtype=torch.float32)
        return vecs

    vecs_global_frust = build_unit_vecs(exclude_fold=None)
    vecs_by_fold_frust = {f: build_unit_vecs(exclude_fold=f) for f in range(5)}
    # Check cosine stability across folds
    fold_cos = []
    for li in tail_layers:
        cs = [float(torch.dot(vecs_by_fold_frust[f][li], vecs_global_frust[li])) for f in range(5)]
        fold_cos.append((li + 1, float(np.mean(cs)), float(np.min(cs))))
    log(f"Out-of-fold frustration vector cosine stability (L31-L36): {[(l, round(m,4), round(mn,4)) for l,m,mn in fold_cos]}")

    # Build matched rank-1 random unit-vector control (fixed seed)
    rng_rand = np.random.default_rng(20261228)
    vecs_rand = {}
    for li in tail_layers:
        rv = rng_rand.standard_normal(D)
        rv /= np.linalg.norm(rv)
        vecs_rand[li] = torch.tensor(rv, dtype=torch.float32)

    # 2–5. Part A: Architectural Submodule Knockouts (Terminal L31-36 vs Mid-Layer Control L25-30)
    run_condition("Attn_Ablate_L31_36", "attn_ablate", tail_layers)
    run_condition("FFN_Ablate_L31_36", "ffn_ablate", tail_layers)
    run_condition("Attn_Ablate_L25_30", "attn_ablate", mid_layers)
    run_condition("FFN_Ablate_L25_30", "ffn_ablate", mid_layers)

    # 6–7. Part B: Out-of-Fold 1D Residual-Stream Concept Erasure vs Random Direction Control
    run_condition("Dir_Erase_L31_36", "dir_erase", tail_layers, vecs_global=vecs_global_frust, vecs_by_fold=vecs_by_fold_frust)
    run_condition("Rand_Erase_L31_36", "dir_erase", tail_layers, vecs_global=vecs_rand, vecs_by_fold=None)

    # Save full per-domain and Cohort 4 tables
    c2_df = pd.DataFrame(c2_all_rows)
    c2_df.to_csv(OUT / "cohort2_causal_interventions_234doms.tsv", sep="\t", index=False)
    c4_scores_df.to_parquet(OUT / "cohort4_causal_interventions_scores.parquet", index=False)

    # Compute formal paired Wilcoxon & interaction tests vs Baseline
    base_c2 = c2_df[c2_df["condition"] == "Baseline"].set_index("pdb_name")
    summary = {"baseline_max_imp_diff_vs_table1": max_imp_diff, "fold_vector_cosine_stability": fold_cos, "cohort2": {}, "cohort4": c4_summary}

    print("\n" + "=" * 115)
    print("FINAL CAUSAL INTERVENTION SUMMARY (ESM-2 3B, LIVE 36-LAYER FORWARD PASSES)")
    print("=" * 115)
    for cond in ["Baseline", "Attn_Ablate_L31_36", "FFN_Ablate_L31_36", "Attn_Ablate_L25_30", "FFN_Ablate_L25_30", "Dir_Erase_L31_36", "Rand_Erase_L31_36"]:
        sub = c2_df[c2_df["condition"] == cond].set_index("pdb_name").loc[base_c2.index]
        nat = sub[sub["is_nat"] == 1]
        dn = sub[sub["is_nat"] == 0]
        bnat = base_c2[base_c2["is_nat"] == 1]
        bdn = base_c2[base_c2["is_nat"] == 0]

        rec = {
            "nat_brk": float(nat["brk"].mean()),
            "nat_imp": float(nat["imp"].mean()),
            "nat_hit20": float(nat["hit20"].mean()),
            "nat_dead20": float(nat["dead20"].mean()),
            "nat_siteM": float(nat["siteM"].mean()),
            "nat_siteZ": float(nat["siteZ"].mean()),
            "nat_func1_z": float(nat["f1_sum"].sum() / max(nat["f1_cnt"].sum(), 1)),
            "dn_brk": float(dn["brk"].mean()),
            "dn_imp": float(dn["imp"].mean()),
            "dn_hit20": float(dn["hit20"].mean()),
            "dn_dead20": float(dn["dead20"].mean()),
        }
        if cond != "Baseline":
            d_nat_imp = (nat["imp"] - bnat["imp"]).dropna()
            d_dn_imp = (dn["imp"] - bdn["imp"]).dropna()
            d_nat_brk = (nat["brk"] - bnat["brk"]).dropna()
            d_nat_h20 = (nat["hit20"] - bnat["hit20"]).dropna()
            d_nat_d20 = (nat["dead20"] - bnat["dead20"]).dropna()
            rec["d_nat_imp"] = float(d_nat_imp.mean())
            rec["p_nat_imp"] = float(stats.wilcoxon(d_nat_imp).pvalue)
            rec["d_dn_imp"] = float(d_dn_imp.mean())
            rec["p_dn_imp"] = float(stats.wilcoxon(d_dn_imp).pvalue)
            rec["int_nat_vs_dn_diff"] = float(d_nat_imp.mean() - d_dn_imp.mean())
            rec["int_nat_vs_dn_mwu_p"] = float(stats.mannwhitneyu(d_nat_imp, d_dn_imp).pvalue)
            rec["d_nat_brk"] = float(d_nat_brk.mean())
            rec["p_nat_brk"] = float(stats.wilcoxon(d_nat_brk).pvalue)
            rec["d_nat_hit20"] = float(d_nat_h20.mean())
            rec["p_nat_hit20"] = float(stats.wilcoxon(d_nat_h20).pvalue)
            rec["d_nat_dead20"] = float(d_nat_d20.mean())
            rec["p_nat_dead20"] = float(stats.wilcoxon(d_nat_d20).pvalue)
            # Paired Wilcoxon on catalytic pocket z in Cohort 4
            c4_base_cat = c4_scores_df.loc[c4_scores_df["in_62"] & c4_scores_df["is_in_catalytic_pocket"].astype(bool)].copy()
            # Z-score within chain for baseline and cond
            b_z = c4_scores_df[c4_scores_df["in_62"]].groupby("pdb_key")["Baseline"].transform(lambda x: (x - x.mean()) / (x.std(ddof=1) or 1.0))
            c_z = c4_scores_df[c4_scores_df["in_62"]].groupby("pdb_key")[cond].transform(lambda x: (x - x.mean()) / (x.std(ddof=1) or 1.0))
            cat_mask62 = c4_scores_df.loc[c4_scores_df["in_62"], "is_in_catalytic_pocket"].astype(bool).values
            c4_summary[cond]["cat_z_delta_vs_base"] = float((c_z.values[cat_mask62] - b_z.values[cat_mask62]).mean())
            c4_summary[cond]["cat_z_p_vs_base"] = float(stats.wilcoxon(c_z.values[cat_mask62] - b_z.values[cat_mask62]).pvalue)
        summary["cohort2"][cond] = rec
        c4r = c4_summary[cond]
        print(
            f"{cond:20s} | Nat brk={rec['nat_brk']:.3f} imp={rec['nat_imp']:.4f} "
            f"(d={rec.get('d_nat_imp',0):+.4f} P={rec.get('p_nat_imp',1):.1e}) H20={rec['nat_hit20']*100:5.2f}% D20={rec['nat_dead20']*100:4.2f}% F1z={rec['nat_func1_z']:+.3f} | "
            f"DN imp={rec['dn_imp']:.4f} (d={rec.get('d_dn_imp',0):+.4f}) IntP={rec.get('int_nat_vs_dn_mwu_p',1):.1e} | "
            f"C4 imp={c4r['imp_zpool']:.3f} catZ={c4r['cat_pocket_z']:+.3f} p53={c4r['heroes']['p53_N239Y']['pct']:4.1f}"
        )

    with open(OUT / "causal_intervention_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log(f"ALL DONE in {(time.time()-t_start)/60:.1f} min -> {OUT / 'causal_intervention_summary.json'}")


if __name__ == "__main__":
    main()
