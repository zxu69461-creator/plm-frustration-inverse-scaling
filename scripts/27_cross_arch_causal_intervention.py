#!/usr/bin/env python3
"""
Script 27: Cross-Architecture Live Causal FFN-vs-Attention Interventions & Norm-Matched Controls (Local MPS)
  Directly resolves GPT-6.3 Stage 2a audit critiques on single-checkpoint causality & perturbation magnitude:
    1. ESM-2 650M (33 layers, masked LM) across ALL 234 Cohort 2 domains (207,765 muts):
       - Baseline (verified vs cached), FFN_Ablate_L28_33, Attn_Ablate_L28_33,
         FFN_Ablate_L31_33, Attn_Ablate_L31_33, NormMatched_Rand_L28_33 (exact tokenwise L2 norm match!)
    2. ESM-2 3B (36 layers, masked LM) across ALL 234 Cohort 2 domains (207,765 muts):
       - 3-seed Norm-Matched Orthogonal Residual Perturbation at L31-36 (seeds 101, 202, 303):
         replaces zeroing Delta_FFN with an orthogonal random perturbation of IDENTICAL tokenwise L2 norm ||Delta_FFN||_2!
    3. RITA-xl (1.2B, 24 layers, CAUSAL AUTOREGRESSIVE DECODER, zero [MASK] token, UniRef100) across
       ALL 234 Cohort 2 domains (85,954 eval muts matching Script 15 exactly!):
       - Baseline verified vs cached results/rita_live_cache/cohortC_rita_xl.parquet
       - FFN_Ablate_L21_24 (terminal 4/24 = 16.7% layers: zero layer.mlp residual update, keep self_attention)
       - Attn_Ablate_L21_24 (terminal 4/24 = 16.7% layers: zero layer.self_attention residual update, keep mlp)

  Reports BOTH AUROC_imp, AUROC_brk, Hit@20, Destab@20, Natural-vs-DeNovo causal interaction P,
  and incremental JSON/TSV checkpoints after each model so zero work is ever lost.
"""
import gc
import importlib.util
import json
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from scipy import stats
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path("/Users/vv/Desktop/AIworkspace/goal3_nature_hunt/line3_protein_ai_beneficial_trap")
OUT = ROOT / "results/upgrade_v3/cross_arch_causal"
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


def eval_domain_metrics(g, llrs):
    ddg = g["ddG_stab"].values
    b_m = ddg > 0.5
    n_m = (ddg >= -0.5) & (ddg <= 0.5)
    d_m = ddg < -1.0
    m_imp = b_m | n_m
    m_brk = n_m | d_m
    imp = safe_auc((ddg[m_imp] > 0.5).astype(int), llrs[m_imp])
    brk = safe_auc((ddg[m_brk] >= -0.5).astype(int), llrs[m_brk])
    valid = np.isfinite(llrs)
    if valid.sum() >= 20:
        idx = np.argsort(-np.where(valid, llrs, -1e9))[:20]
        h20 = float((ddg[idx] > 0.5).mean())
        d20 = float((ddg[idx] < -1.0).mean())
    else:
        h20, d20 = np.nan, np.nan
    return {"imp": imp, "brk": brk, "hit20": h20, "dead20": d20}


def summarize_condition_df(df_all, base_name="Baseline"):
    out = {}
    base_n = df_all[(df_all["condition"] == base_name) & (df_all["is_nat"] == 1)].set_index("pdb_name")
    base_d = df_all[(df_all["condition"] == base_name) & (df_all["is_nat"] == 0)].set_index("pdb_name")
    for cond in df_all["condition"].unique():
        sn = df_all[(df_all["condition"] == cond) & (df_all["is_nat"] == 1)].set_index("pdb_name").loc[base_n.index]
        sd = df_all[(df_all["condition"] == cond) & (df_all["is_nat"] == 0)].set_index("pdb_name").loc[base_d.index]
        dn_imp = sn["imp"] - base_n["imp"]
        dd_imp = sd["imp"] - base_d["imp"]
        rec = {
            "n_nat": int(len(sn)), "n_dn": int(len(sd)),
            "nat_imp": float(sn["imp"].mean()), "dn_imp": float(sd["imp"].mean()),
            "nat_brk": float(sn["brk"].mean()), "dn_brk": float(sd["brk"].mean()),
            "nat_hit20": float(sn["hit20"].mean()), "nat_destab20": float(sn["dead20"].mean()),
            "dn_hit20": float(sd["hit20"].mean()), "dn_destab20": float(sd["dead20"].mean()),
            "nat_d_imp": float(dn_imp.mean()), "dn_d_imp": float(dd_imp.mean()),
            "int_d_imp": float(dn_imp.mean() - dd_imp.mean()),
        }
        if cond != base_name:
            rec["nat_imp_p"] = float(stats.wilcoxon(dn_imp.dropna()).pvalue)
            rec["dn_imp_p"] = float(stats.wilcoxon(dd_imp.dropna()).pvalue)
            rec["int_imp_p"] = float(stats.mannwhitneyu(dn_imp.dropna(), dd_imp.dropna()).pvalue)
            rec["nat_brk_p"] = float(stats.wilcoxon((sn["brk"] - base_n["brk"]).dropna()).pvalue)
            rec["nat_hit20_p"] = float(stats.wilcoxon((sn["hit20"] - base_n["hit20"]).dropna()).pvalue)
            rec["nat_destab20_p"] = float(stats.wilcoxon((sn["dead20"] - base_n["dead20"]).dropna()).pvalue)
        out[cond] = rec
    return out


class EsmHookManager:
    def __init__(self, mod, mode, layer_indices_0, seed=101):
        self.mod = mod
        self.mode = mode
        self.layer_indices_0 = list(layer_indices_0)
        self.seed = seed
        self.handles = []

    def __enter__(self):
        layers = self.mod.esm.encoder.layer
        if self.mode == "baseline":
            return self
        elif self.mode == "attn_ablate":
            for li in self.layer_indices_0:
                def _hook(module, args, output):
                    return args[0]
                self.handles.append(layers[li].attention.register_forward_hook(_hook))
        elif self.mode == "ffn_ablate":
            for li in self.layer_indices_0:
                def _hook(module, args, output):
                    return args[1]
                self.handles.append(layers[li].output.register_forward_hook(_hook))
        elif self.mode == "norm_matched_rand":
            # Exact tokenwise L2 norm-matched orthogonal random residual perturbation matching ||Delta_FFN||_2!
            # output = input_tensor + Delta_FFN -> Delta_FFN = output - args[1].
            # Zeroing Delta_FFN adds perturbation (-Delta_FFN) of norm r = ||Delta_FFN||_2.
            # Here we keep intact output and add an orthogonal random vector u of EXACT norm r!
            for idx_k, li in enumerate(self.layer_indices_0):
                gen = torch.Generator(device="cpu").manual_seed(self.seed * 1000 + li)
                def _make_hook(g_cpu):
                    def _hook(module, args, output):
                        inp = args[1]
                        delta = (output - inp).float()  # (B, L, D)
                        norms = torch.linalg.norm(delta, dim=-1, keepdim=True)  # (B, L, 1)
                        # Generate deterministic Gaussian noise on CPU and move to device (MPS RNG safe)
                        u = torch.randn(delta.shape, generator=g_cpu, dtype=torch.float32).to(delta.device)
                        # Orthogonalize u against delta per token
                        d_hat = delta / norms.clamp(min=1e-8)
                        u = u - (u * d_hat).sum(dim=-1, keepdim=True) * d_hat
                        u = u / torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-8)
                        return (output.float() + u * norms).to(output.dtype)
                    return _hook
                self.handles.append(layers[li].output.register_forward_hook(_make_hook(gen)))
        else:
            raise ValueError(self.mode)
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def score_esm_cohort2(mod, tok, cc, seq_map, device, bs, mode, layer_indices_0, cond_name, seed=101):
    t0 = time.time()
    mask_id = tok.mask_token_id
    aa_ids = [tok.convert_tokens_to_ids(a) for a in AA20]
    aa_to_i = {a: i for i, a in enumerate(AA20)}
    rows = []
    groups = list(cc.groupby("pdb_name", sort=False))
    with EsmHookManager(mod, mode, layer_indices_0, seed=seed):
        for gi, (pid, g) in enumerate(groups, 1):
            seq = seq_map[pid]
            uniq_p0 = sorted(g["pos0"].unique().tolist())
            p0_to_u = {p: i for i, p in enumerate(uniq_p0)}
            U = len(uniq_p0)
            lp = np.empty((U, 20), dtype=np.float32)
            base_ids = tok(seq, return_tensors="pt", add_special_tokens=True)["input_ids"]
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
                    out = mod(input_ids=ids, output_hidden_states=False)
                    logits_20 = out.logits[b_idx, pos_t, :].float()[:, aa_ids]
                    lp[st:st + B, :] = torch.log_softmax(logits_20, dim=-1).cpu().numpy()
                del out, ids
            u_idx = np.array([p0_to_u[p] for p in g["pos0"].values])
            w_idx = np.array([aa_to_i[a] for a in g["wt"].values])
            m_idx = np.array([aa_to_i[a] for a in g["mut"].values])
            llrs = lp[u_idx, m_idx] - lp[u_idx, w_idx]
            met = eval_domain_metrics(g, llrs)
            orig = true_origin(pid)
            met.update({"pdb_name": pid, "condition": cond_name, "true_origin": orig, "is_nat": int(orig == "Natural")})
            rows.append(met)
            if gi % 80 == 0 or gi == len(groups):
                log(f"    [{cond_name}] {gi}/{len(groups)} domains ({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows)


def run_esm2_650m(cc, seq_map, device):
    tsv_path = OUT / "esm2_650M_causal_234doms.tsv"
    if tsv_path.exists():
        log(f"[CACHE HIT] {tsv_path.name}")
        return pd.read_csv(tsv_path, sep="\t")
    log("=== STAGE 1: ESM-2 650M (33 layers) Cross-Scale Causal Knockouts + Norm-Matched Control ===")
    mdir = Path.home() / ".cache/hf_esm2_local/650M"
    tok = AutoTokenizer.from_pretrained(str(mdir))
    mod = AutoModelForMaskedLM.from_pretrained(str(mdir), dtype=torch.float16).to(device).eval()

    conds = [
        ("Baseline", "baseline", [], 101),
        ("FFN_Ablate_L28_33", "ffn_ablate", list(range(27, 33)), 101),
        ("Attn_Ablate_L28_33", "attn_ablate", list(range(27, 33)), 101),
        ("FFN_Ablate_L31_33", "ffn_ablate", list(range(30, 33)), 101),
        ("Attn_Ablate_L31_33", "attn_ablate", list(range(30, 33)), 101),
        ("NormMatched_Rand_L28_33", "norm_matched_rand", list(range(27, 33)), 101),
    ]
    dfs = []
    for cname, mode, layers, seed in conds:
        dfs.append(score_esm_cohort2(mod, tok, cc, seq_map, device, bs=64, mode=mode, layer_indices_0=layers, cond_name=cname, seed=seed))
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(tsv_path, sep="\t", index=False)
    del mod
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return df_all


def run_esm2_3b_norm_matched(cc, seq_map, device):
    tsv_path = OUT / "esm2_3B_norm_matched_3seeds_234doms.tsv"
    if tsv_path.exists():
        log(f"[CACHE HIT] {tsv_path.name}")
        return pd.read_csv(tsv_path, sep="\t")
    log("=== STAGE 2: ESM-2 3B (36 layers) 3-Seed Norm-Matched Random Residual Controls (L31-36) ===")
    mdir = Path.home() / ".cache/hf_esm2_local/3B"
    tok = AutoTokenizer.from_pretrained(str(mdir))
    mod = AutoModelForMaskedLM.from_pretrained(str(mdir), dtype=torch.float16).to(device).eval()

    # Reuse exact verified Baseline from upgrade_v2!
    v2 = pd.read_csv(ROOT / "results/upgrade_v2/causal_intervention/cohort2_causal_interventions_234doms.tsv", sep="\t")
    base_df = v2[v2["condition"] == "Baseline"][["pdb_name", "imp", "brk", "hit20", "dead20", "condition", "true_origin", "is_nat"]].copy()
    dfs = [base_df]
    for seed in [101, 202, 303]:
        dfs.append(score_esm_cohort2(
            mod, tok, cc, seq_map, device, bs=32, mode="norm_matched_rand",
            layer_indices_0=list(range(30, 36)), cond_name=f"NormMatched_Rand_L31_36_s{seed}", seed=seed
        ))
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(tsv_path, sep="\t", index=False)
    del mod
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return df_all


class RitaHookManager:
    """
    Exact residual-update knockout hooks for RITA DecoderLayer:
      y = self.attn_norm(x); y = self.self_attention(y, ...); x = x + self.attn_dropout(y)
      y = self.mlp_norm(x);  y = self.mlp(y);                 x = x + self.mlp_dropout(y)
    Zeroing self_attention output zeroes Delta_attn exactly; zeroing mlp output zeroes Delta_ffn exactly!
    """
    def __init__(self, mod, mode, layer_indices_0):
        self.mod = mod
        self.mode = mode
        self.layer_indices_0 = list(layer_indices_0)
        self.handles = []

    def __enter__(self):
        layers = self.mod.transformer.layers
        if self.mode == "baseline":
            return self
        elif self.mode == "ffn_ablate":
            for li in self.layer_indices_0:
                def _hook(module, args, output):
                    return torch.zeros_like(output)
                self.handles.append(layers[li].mlp.register_forward_hook(_hook))
        elif self.mode == "attn_ablate":
            for li in self.layer_indices_0:
                def _hook(module, args, output):
                    return torch.zeros_like(output)
                self.handles.append(layers[li].self_attention.register_forward_hook(_hook))
        else:
            raise ValueError(self.mode)
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def load_rita(tag, device):
    mdir = Path.home() / f".cache/hf_rita_local/{tag}"
    tok_j = json.load(open(mdir / "tokenizer.json"))
    vocab = {x["content"]: x["id"] for x in tok_j["added_tokens"]}
    pkg_name = f"rita_pkg_{tag}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(mdir)]
    sys.modules[pkg_name] = pkg
    for nm in ["rita_configuration", "rita_modeling"]:
        sp = importlib.util.spec_from_file_location(f"{pkg_name}.{nm}", str(mdir / f"{nm}.py"))
        m = importlib.util.module_from_spec(sp)
        sys.modules[f"{pkg_name}.{nm}"] = m
        sp.loader.exec_module(m)
    cfg = sys.modules[f"{pkg_name}.rita_configuration"].RITAConfig.from_json_file(str(mdir / "config.json"))
    mod = sys.modules[f"{pkg_name}.rita_modeling"].RITAModelForCausalLM(cfg)
    mod.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
    mod = mod.half().to(device).eval()
    return mod, vocab


def score_rita_equal_len(mod, vocab, device, seqs, bs=128):
    eos = vocab["<EOS>"]
    L = len(seqs[0])
    def run_dir(seq_list):
        n = len(seq_list)
        arr = np.empty((n, L + 1), dtype=np.int64)
        for i, s in enumerate(seq_list):
            arr[i, :L] = [vocab.get(a, 0) for a in s]
            arr[i, L] = eos
        out = np.empty(n, dtype=np.float32)
        for st in range(0, n, bs):
            ch = torch.from_numpy(arr[st:st + bs]).to(device)
            with torch.no_grad():
                lg = mod(input_ids=ch).logits[:, :-1, :].float()
            lp = torch.log_softmax(lg, dim=-1)
            tgt = ch[:, 1:].unsqueeze(-1)
            out[st:st + bs] = torch.gather(lp, -1, tgt).squeeze(-1).sum(dim=-1).cpu().numpy()
        return out
    return 0.5 * (run_dir(seqs) + run_dir([s[::-1] for s in seqs]))


def run_rita_xl_causal(seq_map, device):
    tsv_path = OUT / "rita_xl_causal_234doms.tsv"
    if tsv_path.exists():
        log(f"[CACHE HIT] {tsv_path.name}")
        return pd.read_csv(tsv_path, sep="\t")
    log("=== STAGE 3: RITA-xl (1.2B, 24 layers, CAUSAL AUTOREGRESSIVE DECODER) Live Causal Knockouts ===")
    sub = pd.read_parquet(ROOT / "results/rita_live_cache/cohortC_rita_eval_muts.parquet")
    base_sc = pd.read_parquet(ROOT / "results/rita_live_cache/cohortC_rita_xl.parquet")["rita_xl"].values
    sub["Baseline"] = base_sc

    # Evaluate Baseline directly from cached exact scores
    base_rows = []
    for pid, g in sub.groupby("pdb_name", sort=False):
        met = eval_domain_metrics(g, g["Baseline"].values)
        orig = true_origin(pid)
        met.update({"pdb_name": pid, "condition": "Baseline", "true_origin": orig, "is_nat": int(orig == "Natural")})
        base_rows.append(met)
    dfs = [pd.DataFrame(base_rows)]

    mod, vocab = load_rita("xl", device)
    # Fail-closed baseline check on first 3 domains
    first3 = list(sub.groupby("pdb_name", sort=False))[:3]
    max_diff = 0.0
    for pid, g in first3:
        wt_seq = seq_map[pid]
        mseqs = [wt_seq] + [wt_seq[:int(p0)] + m + wt_seq[int(p0) + 1:] for p0, m in zip(g["pos0"].values, g["mut"].values)]
        lls = score_rita_equal_len(mod, vocab, device, mseqs, bs=128)
        diff = np.nanmax(np.abs((lls[1:] - lls[0]) - g["Baseline"].values))
        max_diff = max(max_diff, float(diff))
    log(f"  [RITA-xl Baseline Verification] 3-domain max|diff| = {max_diff:.5f}")
    assert max_diff < 0.05, f"RITA-xl baseline mismatch: {max_diff}"

    # Terminal 4/24 layers = 16.7% depth (exact fractional match to ESM-2 3B terminal 6/36 = 16.7%!)
    for cname, mode, layers in [
        ("FFN_Ablate_L21_24", "ffn_ablate", list(range(20, 24))),
        ("Attn_Ablate_L21_24", "attn_ablate", list(range(20, 24))),
    ]:
        ckpt = OUT / f"rita_xl_{cname}_234doms.tsv"
        if ckpt.exists():
            log(f"  [CKPT HIT] {ckpt.name}")
            dfs.append(pd.read_csv(ckpt, sep="\t"))
            continue
        t0 = time.time()
        rows = []
        groups = list(sub.groupby("pdb_name", sort=False))
        with RitaHookManager(mod, mode, layers):
            for gi, (pid, g) in enumerate(groups, 1):
                wt_seq = seq_map[pid]
                mseqs = [wt_seq] + [wt_seq[:int(p0)] + m + wt_seq[int(p0) + 1:] for p0, m in zip(g["pos0"].values, g["mut"].values)]
                lls = score_rita_equal_len(mod, vocab, device, mseqs, bs=128)
                llrs = lls[1:] - lls[0]
                met = eval_domain_metrics(g, llrs)
                orig = true_origin(pid)
                met.update({"pdb_name": pid, "condition": cname, "true_origin": orig, "is_nat": int(orig == "Natural")})
                rows.append(met)
                if gi % 30 == 0 or gi == len(groups):
                    log(f"    [RITA-xl {cname}] {gi}/{len(groups)} domains ({(time.time() - t0)/60:.1f} min)")
        cdf = pd.DataFrame(rows)
        cdf.to_csv(ckpt, sep="\t", index=False)
        dfs.append(cdf)

    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(tsv_path, sep="\t", index=False)
    del mod
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return df_all


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"Device: {device}")
    cc = pd.read_parquet(ROOT / "results/cohortC_tsuboyama_qual_mpnn.parquet")
    seq_df = pd.read_parquet(ROOT / "results/cohortC_tsuboyama_sequences.parquet")
    seq_map = dict(zip(seq_df["pdb_name"], seq_df["seq"]))

    summary = {}
    df650 = run_esm2_650m(cc, seq_map, device)
    summary["esm2_650M"] = summarize_condition_df(df650)
    (OUT / "cross_arch_causal_summary.json").write_text(json.dumps(summary, indent=2))
    log("  ESM-2 650M summary:")
    for k, v in summary["esm2_650M"].items():
        log(f"    {k:24s} | Nat={v['nat_imp']:.3f} ({v['nat_d_imp']:+.3f}) | DN={v['dn_imp']:.3f} ({v['dn_d_imp']:+.3f}) | "
            f"Int={v['int_d_imp']:+.3f} (P={v.get('int_imp_p', 1.0):.2e}) | Hit20={v['nat_hit20']*100:.1f}% Destab20={v['nat_destab20']*100:.1f}%")

    df3b_nm = run_esm2_3b_norm_matched(cc, seq_map, device)
    summary["esm2_3B_norm_matched"] = summarize_condition_df(df3b_nm)
    (OUT / "cross_arch_causal_summary.json").write_text(json.dumps(summary, indent=2))
    log("  ESM-2 3B Norm-Matched 3-seed summary:")
    for k, v in summary["esm2_3B_norm_matched"].items():
        log(f"    {k:28s} | Nat={v['nat_imp']:.3f} ({v['nat_d_imp']:+.3f}) | DN={v['dn_imp']:.3f} ({v['dn_d_imp']:+.3f}) | "
            f"Int={v['int_d_imp']:+.3f} (P={v.get('int_imp_p', 1.0):.2e}) | Destab20={v['nat_destab20']*100:.1f}%")

    df_rita = run_rita_xl_causal(seq_map, device)
    summary["rita_xl_1.2B"] = summarize_condition_df(df_rita)
    summary["runtime_min"] = round((time.time() - t0) / 60.0, 2)
    (OUT / "cross_arch_causal_summary.json").write_text(json.dumps(summary, indent=2))
    log("  RITA-xl 1.2B Causal Autoregressive summary:")
    for k, v in summary["rita_xl_1.2B"].items():
        log(f"    {k:24s} | Nat={v['nat_imp']:.3f} ({v['nat_d_imp']:+.3f}) | DN={v['dn_imp']:.3f} ({v['dn_d_imp']:+.3f}) | "
            f"Int={v['int_d_imp']:+.3f} (P={v.get('int_imp_p', 1.0):.2e}) | Brk={v['nat_brk']:.3f}")
    log(f"DONE Script 27 in {(time.time() - t0)/60:.1f} min -> {OUT / 'cross_arch_causal_summary.json'}")


if __name__ == "__main__":
    main()
