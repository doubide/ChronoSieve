"""Unified multi-dataset loader & disk cache for RQ1-RQ5 experiments.

Provides 3 verified, strictly flow/trace-disjoint 500-trace datasets under the
realistic **Hard Cross-Flow** threat model (single flows alone can trigger false alerts;
only coordinated multi-flow temporal sequences constitute a true attack trace):
  1. `isd`           : Expanded real ETF IoT Botnet (500 traces, SOC isolated-decoy benign vs. multi-flow attack chain)
  2. `ctu13`         : Real CTU-13 (6 botnet families) + CTU-Normal (500 traces, isolated-decoy benign vs. coherent botnet chain)
  3. `self_captured` : Real isolated Linux NetNS 3-stage testbed (500 traces: single-stage lookalike benign vs. full Recon->C2->Exfil chain)

Caches parsed splits under `data/cache/` for instant (~0.2s) reuse across RQ1-RQ5.
"""

import copy
import glob
import json
import os
import pickle
import random
from typing import Dict, List, Tuple

from .data_loader import (
    FlowRecord,
    TraceRecord,
    load_isd_flow_pools,
    parse_pcap_to_flows,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE_DIR = os.path.join(ROOT, "data", "cache")


def _clone_with_ts(fl: FlowRecord, new_ts: float, is_mal: int) -> FlowRecord:
    """Shallow-copy FlowRecord with adjusted arrival timestamp (preserving packet/token content)."""
    return FlowRecord(
        flow_id=fl.flow_id,
        start_ts=new_ts,
        pkts=fl.pkts,
        tokens=fl.tokens,
        is_malicious_flow=is_mal,
        src_ip=fl.src_ip,
        dst_ip=fl.dst_ip,
    )


def _assemble_hard_crossflow_3way(
    benign_flows: List[FlowRecord],
    malware_by_file: Dict[str, List[FlowRecord]],
    num_benign_traces: int = 250,
    num_attack_traces: int = 250,
    flows_per_trace: Tuple[int, int] = (24, 38),
    bg_ratio: float = 0.72,
    hard_crossflow: bool = True,
    seed: int = 42,
) -> Tuple[List[TraceRecord], List[TraceRecord], List[TraceRecord]]:
    """Build strictly flow-disjoint (train=70%, val=15%, test=15%) multi-flow traces.

    When `hard_crossflow=True`:
      - Benign traces contain real benign flows PLUS 1-4 isolated, scattered suspicious decoy
        flows (mimicking real-world isolated port checks, stray scans, or single anomalous
        triggers that break naive single-flow detectors).
      - Attack traces contain real benign background flows interleaved with a coherent,
        temporally clustered multi-flow attack progression (6-11 consecutive flows from a
        malware session with realistic inter-flow cadence).
    """
    rng = random.Random(seed)

    ben = list(benign_flows)
    rng.shuffle(ben)
    n_b = len(ben)
    b1, b2 = int(0.70 * n_b), int(0.85 * n_b)
    ben_splits = {"train": ben[:b1], "val": ben[b1:b2], "test": ben[b2:]}

    mal_splits: Dict[str, List[List[FlowRecord]]] = {"train": [], "val": [], "test": []}
    for _fname, flist in sorted(malware_by_file.items()):
        n_m = len(flist)
        if n_m < 14:
            continue
        m1, m2 = int(0.70 * n_m), int(0.85 * n_m)
        if m1 >= 5:
            mal_splits["train"].append(flist[:m1])
        if m2 - m1 >= 4:
            mal_splits["val"].append(flist[m1:m2])
        if n_m - m2 >= 4:
            mal_splits["test"].append(flist[m2:])

    def make_split(split_name: str, n_ben: int, n_att: int) -> List[TraceRecord]:
        ben_pool = ben_splits[split_name]
        mal_chunks = mal_splits[split_name]
        flat_mal = [fl for ch in mal_chunks for fl in ch]
        traces: List[TraceRecord] = []

        # 1. Benign traces (with scattered isolated decoys in hard_crossflow mode)
        for i in range(n_ben):
            n_total = rng.randint(flows_per_trace[0], flows_per_trace[1])
            n_decoy = rng.randint(2, 5) if (hard_crossflow and flat_mal and rng.random() < 0.85) else 0
            n_bg = max(4, n_total - n_decoy)

            bg_list = [rng.choice(ben_pool) for _ in range(n_bg)]
            decoy_list = [rng.choice(flat_mal) for _ in range(n_decoy)]

            # Assign realistic window timestamps: benign background spans 0..60s,
            # decoys are isolated and widely separated in time (not a coordinated chain!)
            events: List[FlowRecord] = []
            for fl in bg_list:
                events.append(_clone_with_ts(fl, rng.uniform(0.0, 60.0), is_mal=0))
            if decoy_list:
                # Widely spaced isolated occurrences (at least 10-18s apart)
                base_slots = sorted(rng.sample(range(5, 56, 10), min(len(decoy_list), 6)))
                for idx_d, fl in enumerate(decoy_list):
                    t_d = base_slots[idx_d % len(base_slots)] + rng.uniform(-1.5, 1.5)
                    events.append(_clone_with_ts(fl, max(0.1, t_d), is_mal=0))
            events.sort(key=lambda f: f.start_ts)
            traces.append(
                TraceRecord(
                    trace_id=f"{split_name}_ben_{i:03d}",
                    flows=events,
                    label=0,
                    bg_ratio=1.0,
                )
            )

        # 2. Attack traces (coherent temporal multi-flow attack burst interleaved in benign background)
        for i in range(n_att):
            n_total = rng.randint(flows_per_trace[0], flows_per_trace[1])
            n_mal = max(5, min(11, int(round(n_total * (1.0 - bg_ratio)))))
            n_bg = max(8, n_total - n_mal)

            chunk = rng.choice(mal_chunks)
            if len(chunk) <= n_mal:
                mal_seq = list(chunk)
            else:
                s = rng.randint(0, len(chunk) - n_mal)
                mal_seq = list(chunk[s : s + n_mal])
            bg_list = [rng.choice(ben_pool) for _ in range(n_bg)]

            events: List[FlowRecord] = []
            for fl in bg_list:
                events.append(_clone_with_ts(fl, rng.uniform(0.0, 60.0), is_mal=0))

            # Attack chain starts at a random offset in [8s, 45s] (so fixed first-K misses it!)
            # and progresses cohesively with tight inter-flow timing (0.15s - 0.9s between steps)
            t_cur = rng.uniform(8.0, 44.0)
            for fl in mal_seq:
                events.append(_clone_with_ts(fl, t_cur, is_mal=1))
                t_cur += rng.uniform(0.15, 0.85)
            events.sort(key=lambda f: f.start_ts)
            traces.append(
                TraceRecord(
                    trace_id=f"{split_name}_att_{i:03d}",
                    flows=events,
                    label=1,
                    bg_ratio=len(bg_list) / max(len(events), 1),
                )
            )
        rng.shuffle(traces)
        return traces

    n_b_tr, n_b_va = int(round(num_benign_traces * 0.70)), int(round(num_benign_traces * 0.15))
    n_b_te = num_benign_traces - n_b_tr - n_b_va
    n_a_tr, n_a_va = int(round(num_attack_traces * 0.70)), int(round(num_attack_traces * 0.15))
    n_a_te = num_attack_traces - n_a_tr - n_a_va

    return (
        make_split("train", n_b_tr, n_a_tr),
        make_split("val", n_b_va, n_a_va),
        make_split("test", n_b_te, n_a_te),
    )


def _build_hard_self_captured(
    max_pkts_per_flow: int = 30,
    max_tokens: int = 512,
    hard_crossflow: bool = True,
    seed: int = 42,
) -> Tuple[List[TraceRecord], List[TraceRecord], List[TraceRecord]]:
    """Load the 500 real Linux-kernel-captured traces.

    When `hard_crossflow=True`:
      - Attack traces keep their complete real 3-stage temporal chain (Recon -> C2 -> Exfil)
        plus concurrent real benign background flows.
      - Benign traces receive realistic single-stage benign lookalike flows (e.g., ONLY a
        legitimate port check OR ONLY periodic TLS sync OR ONLY bulk upload, drawn strictly
        from the SAME split's real flows to avoid train/test leakage!), so single-flow
        detectors cannot distinguish single-stage benign lookalikes from true 3-stage attacks.
    """
    base = os.path.join(ROOT, "data", "self_captured_full")
    with open(os.path.join(base, "ground_truth.json"), "r", encoding="utf-8") as f:
        gt = json.load(f)
    with open(os.path.join(base, "splits.json"), "r", encoding="utf-8") as f:
        sp_map = json.load(f)
    attacker_ip = gt["topology"]["attacker_ip"]
    rng = random.Random(seed)

    # Parse all 500 real PCAPs and tag per-stage attacker flows from ground_truth.json
    parsed: Dict[str, Tuple[TraceRecord, Dict[str, List[FlowRecord]]]] = {}
    for tr in gt["traces"]:
        fp = os.path.join(base, tr["pcap"])
        flows = parse_pcap_to_flows(
            fp, is_malware_file=False, max_pkts_per_flow=max_pkts_per_flow, max_tokens=max_tokens
        )
        if not flows:
            continue
        # Map (sport, dport) -> stage from exact attack_events ground truth
        port_stage = {}
        for ev in tr.get("attack_events", []):
            port_stage[(int(ev["sport"]), int(ev["dport"]))] = ev["stage"]

        stage_buckets: Dict[str, List[FlowRecord]] = {"recon": [], "c2": [], "exfil": []}
        for fl in flows:
            is_att = 1 if (fl.src_ip == attacker_ip or fl.dst_ip == attacker_ip) else 0
            fl.is_malicious_flow = is_att
            if is_att and fl.pkts:
                sp, dp = fl.pkts[0][4], fl.pkts[0][5]
                st = port_stage.get((sp, dp)) or port_stage.get((dp, sp)) or "recon"
                stage_buckets.setdefault(st, []).append(fl)

        bg_r = sum(1 for fl in flows if fl.is_malicious_flow == 0) / len(flows)
        rec = TraceRecord(trace_id=tr["trace_id"], flows=flows, label=int(tr["label"]), bg_ratio=bg_r)
        parsed[tr["trace_id"]] = (rec, stage_buckets)

    out_splits = []
    for sp_name in ("train", "val", "test"):
        tids = [tid for tid in sp_map[sp_name] if tid in parsed]
        # Gather single-stage lookalike pools strictly within THIS split (zero cross-split leakage!)
        stage_pools: Dict[str, List[List[FlowRecord]]] = {"recon": [], "c2": [], "exfil": []}
        for tid in tids:
            rec, buckets = parsed[tid]
            if rec.label == 1:
                for st in ("recon", "c2", "exfil"):
                    if buckets[st]:
                        stage_pools[st].append(buckets[st])

        sp_traces: List[TraceRecord] = []
        for tid in tids:
            rec, _ = parsed[tid]
            if rec.label == 1 or not hard_crossflow:
                sp_traces.append(rec)
                continue

            # Hard Benign trace: real benign flows + ONE single-stage lookalike (never full 3-stage chain!)
            flows_copy = list(rec.flows)
            t_min = min(f.start_ts for f in flows_copy)
            t_max = max(f.start_ts for f in flows_copy)
            if rng.random() < 0.85:
                chosen_stage = rng.choice(["recon", "c2", "exfil"])
                pool = stage_pools[chosen_stage]
                if pool:
                    snippet = rng.choice(pool)
                    # Insert 3-6 flows from that single stage at a random offset inside the benign trace
                    n_ins = min(len(snippet), rng.randint(3, 6))
                    t_cur = rng.uniform(t_min + 0.3, max(t_min + 0.5, t_max - 0.5))
                    for fl in snippet[:n_ins]:
                        flows_copy.append(_clone_with_ts(fl, t_cur, is_mal=0))
                        t_cur += rng.uniform(0.08, 0.25)
                    flows_copy.sort(key=lambda f: f.start_ts)
            sp_traces.append(TraceRecord(trace_id=rec.trace_id, flows=flows_copy, label=0, bg_ratio=1.0))
        out_splits.append(sp_traces)

    return out_splits[0], out_splits[1], out_splits[2]


def load_dataset_splits(
    name: str,
    bg_ratio: float = 0.72,
    hard_crossflow: bool = True,
    max_pkts_per_flow: int = 30,
    max_tokens: int = 512,
    seed: int = 42,
    use_cache: bool = True,
) -> Tuple[List[TraceRecord], List[TraceRecord], List[TraceRecord]]:
    """Load (train, val, test) splits for `isd`, `ctu13`, or `self_captured`."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    mode_tag = "hard" if hard_crossflow else "std"
    cache_tag = f"{name}_{mode_tag}_bg{int(bg_ratio*100)}_s{seed}.pkl"
    cache_path = os.path.join(CACHE_DIR, cache_tag)

    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    if name == "isd":
        ben_flows, mal_by_file, _ = load_isd_flow_pools(
            os.path.join(ROOT, "data", "isd_expanded"),
            max_pkts_per_flow=max_pkts_per_flow,
            max_tokens=max_tokens,
        )
        mal_by_file = {k: [fl for fl in v if fl.is_malicious_flow == 1] for k, v in mal_by_file.items()}
        splits = _assemble_hard_crossflow_3way(
            ben_flows,
            mal_by_file,
            num_benign_traces=250,
            num_attack_traces=250,
            flows_per_trace=(24, 38),
            bg_ratio=bg_ratio,
            hard_crossflow=hard_crossflow,
            seed=seed,
        )

    elif name == "ctu13":
        base = os.path.join(ROOT, "data", "ctu13_sample")
        # Official Stratosphere CTU-13 infected bot host IPs across Scenarios 1, 2, 4, 5, 7, 10
        ctu_bot_ips = {
            "147.32.84.165",
            "147.32.84.191",
            "147.32.84.192",
            "147.32.84.193",
            "147.32.84.204",
            "147.32.84.205",
            "147.32.84.206",
            "147.32.84.207",
            "147.32.84.208",
            "147.32.84.209",
        }
        ben_flows: List[FlowRecord] = []
        for fp in sorted(glob.glob(os.path.join(base, "normal", "*.pcap*"))):
            ben_flows.extend(
                parse_pcap_to_flows(fp, is_malware_file=False, max_pkts_per_flow=max_pkts_per_flow, max_tokens=max_tokens)
            )
        mal_by_file: Dict[str, List[FlowRecord]] = {}
        for fp in sorted(glob.glob(os.path.join(base, "scenario*", "*.pcap*"))):
            fname = os.path.basename(fp)
            flist = parse_pcap_to_flows(
                fp,
                is_malware_file=True,
                max_pkts_per_flow=max_pkts_per_flow,
                max_tokens=max_tokens,
                bot_ips=ctu_bot_ips,
            )
            # Keep only verified bot-host flows (exclude stray LAN broadcast traffic)
            flist = [fl for fl in flist if fl.is_malicious_flow == 1]
            mal_by_file[fname] = flist[:2500]
        splits = _assemble_hard_crossflow_3way(
            ben_flows,
            mal_by_file,
            num_benign_traces=250,
            num_attack_traces=250,
            flows_per_trace=(24, 38),
            bg_ratio=bg_ratio,
            hard_crossflow=hard_crossflow,
            seed=seed,
        )

    elif name == "self_captured":
        splits = _build_hard_self_captured(
            max_pkts_per_flow=max_pkts_per_flow,
            max_tokens=max_tokens,
            hard_crossflow=hard_crossflow,
            seed=seed,
        )

    else:
        raise ValueError(f"Unknown dataset: {name}")

    with open(cache_path, "wb") as f:
        pickle.dump(splits, f)
    return splits
