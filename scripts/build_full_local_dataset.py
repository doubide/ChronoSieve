"""One-shot launcher to capture a full-scale local real dataset for RQ1-RQ5 experiments.

Presets:
  - quick    :  20 traces ( 10 benign +  10 attack, ~1.5 min) - quick sanity test
  - standard : 120 traces ( 60 benign +  60 attack, ~9 min)   - recommended course-paper scale (~4,500+ flows)
  - large    : 200 traces (100 benign + 100 attack, ~15 min)  - large research scale (~7,500+ flows)

Features:
  - Supports --resume to continue an interrupted capture cleanly without re-capturing finished PCAPs
  - Automatically validates every captured PCAP with Scapy (packet counts, total flows, attacker vs benign flows)
  - Generates stratified 70/15/15 train/val/test split manifest (`splits.json`) & summary (`dataset_stats.json`)
"""

import argparse
import json
import os
import random
import subprocess
import sys

from scapy.all import IP, TCP, UDP, PcapReader

PRESETS = {
    "quick": {"num_benign": 10, "num_attack": 10, "duration": 3.0},
    "standard": {"num_benign": 60, "num_attack": 60, "duration": 3.2},
    "large": {"num_benign": 100, "num_attack": 100, "duration": 3.0},
    "paper500": {"num_benign": 250, "num_attack": 250, "duration": 2.8},
}


def win_to_wsl_path(win_path: str) -> str:
    p = os.path.abspath(win_path).replace("\\", "/")
    drive = p[0].lower()
    return f"/mnt/{drive}{p[2:]}"


def validate_and_split(out_dir: str, seed: int = 42):
    gt_path = os.path.join(out_dir, "ground_truth.json")
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    attacker_ip = gt["topology"]["attacker_ip"]
    traces = gt["traces"]
    print(f"\n=== Validating Captured Dataset ({len(traces)} traces) ===", flush=True)

    stats_rows = []
    bad_files = []
    for tr in traces:
        fp = os.path.join(out_dir, tr["pcap"])
        pkts = 0
        flows = set()
        att_flows = set()
        try:
            with PcapReader(fp) as r:
                for p in r:
                    pkts += 1
                    if IP not in p:
                        continue
                    ip = p[IP]
                    if ip.proto == 6 and TCP in p:
                        ep = tuple(sorted([(ip.src, int(p[TCP].sport)), (ip.dst, int(p[TCP].dport))])) + (6,)
                    elif ip.proto == 17 and UDP in p:
                        ep = tuple(sorted([(ip.src, int(p[UDP].sport)), (ip.dst, int(p[UDP].dport))])) + (17,)
                    else:
                        continue
                    flows.add(ep)
                    if ip.src == attacker_ip or ip.dst == attacker_ip:
                        att_flows.add(ep)
        except Exception as e:
            bad_files.append((tr["trace_id"], str(e)))
            continue

        ben_cnt = len(flows) - len(att_flows)
        bg_ratio = ben_cnt / max(len(flows), 1)
        stats_rows.append(
            {
                "trace_id": tr["trace_id"],
                "pcap": tr["pcap"],
                "label": tr["label"],
                "profile": tr.get("profile", ""),
                "packets": pkts,
                "total_flows": len(flows),
                "attacker_flows": len(att_flows),
                "benign_flows": ben_cnt,
                "bg_ratio": round(bg_ratio, 4),
            }
        )

    ben_rows = [r for r in stats_rows if r["label"] == 0]
    att_rows = [r for r in stats_rows if r["label"] == 1]

    # Stratified 70 / 15 / 15 split by (label, profile)
    rng = random.Random(seed)
    groups = {}
    for r in stats_rows:
        key = (r["label"], r["profile"])
        groups.setdefault(key, []).append(r["trace_id"])

    splits = {"train": [], "val": [], "test": []}
    for _key, tids in sorted(groups.items()):
        rng.shuffle(tids)
        n = len(tids)
        n_tr = max(1, int(round(n * 0.70)))
        n_va = max(1, int(round(n * 0.15))) if n >= 3 else 0
        if n_tr + n_va >= n and n >= 2:
            n_tr = max(1, n - 2) if n >= 3 else 1
            n_va = 1 if n >= 3 else 0
        splits["train"].extend(tids[:n_tr])
        splits["val"].extend(tids[n_tr : n_tr + n_va])
        splits["test"].extend(tids[n_tr + n_va :])

    summary = {
        "total_traces": len(stats_rows),
        "benign_traces": len(ben_rows),
        "attack_traces": len(att_rows),
        "total_packets": sum(r["packets"] for r in stats_rows),
        "total_flows": sum(r["total_flows"] for r in stats_rows),
        "avg_flows_benign": round(sum(r["total_flows"] for r in ben_rows) / max(len(ben_rows), 1), 2),
        "avg_flows_attack": round(sum(r["total_flows"] for r in att_rows) / max(len(att_rows), 1), 2),
        "avg_attacker_flows_in_attack": round(sum(r["attacker_flows"] for r in att_rows) / max(len(att_rows), 1), 2),
        "avg_bg_ratio_in_attack": round(sum(r["bg_ratio"] for r in att_rows) / max(len(att_rows), 1), 4),
        "bad_files": bad_files,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "traces": stats_rows,
    }

    with open(os.path.join(out_dir, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    with open(os.path.join(out_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Total valid traces  : {summary['total_traces']} (benign={summary['benign_traces']}, attack={summary['attack_traces']})")
    print(f"Total packets/flows : {summary['total_packets']:,} pkts | {summary['total_flows']:,} flows")
    print(f"Avg flows/trace     : benign={summary['avg_flows_benign']} | attack={summary['avg_flows_attack']} (attacker={summary['avg_attacker_flows_in_attack']}, bg_ratio={summary['avg_bg_ratio_in_attack']*100:.1f}%)")
    print(f"Stratified splits   : train={summary['split_counts']['train']}, val={summary['split_counts']['val']}, test={summary['split_counts']['test']}")
    if bad_files:
        print(f"WARNING: {len(bad_files)} unreadable captures: {bad_files}")
    print(f"Saved stats & splits to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="One-shot full-scale local real dataset capture script")
    parser.add_argument("--preset", choices=["quick", "standard", "large", "paper500"], default="paper500")
    parser.add_argument("--num-benign", type=int, default=None, help="Override preset benign trace count")
    parser.add_argument("--num-attack", type=int, default=None, help="Override preset attack trace count")
    parser.add_argument("--duration", type=float, default=None, help="Override per-trace capture duration (seconds)")
    parser.add_argument("--out-dir", type=str, default="data/self_captured_full")
    parser.add_argument("--resume", action="store_true", help="Resume and keep existing valid PCAPs")
    args = parser.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.num_benign is not None:
        cfg["num_benign"] = args.num_benign
    if args.num_attack is not None:
        cfg["num_attack"] = args.num_attack
    if args.duration is not None:
        cfg["duration"] = args.duration

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    script_wsl = win_to_wsl_path(os.path.join(root, "testbed", "run_capture_testbed.py"))
    out_abs = os.path.abspath(os.path.join(root, args.out_dir))
    os.makedirs(out_abs, exist_ok=True)
    out_wsl = win_to_wsl_path(out_abs)

    cmd = [
        "wsl",
        "-d",
        "Ubuntu",
        "--",
        "python3",
        script_wsl,
        "--out-dir",
        out_wsl,
        "--num-benign",
        str(cfg["num_benign"]),
        "--num-attack",
        str(cfg["num_attack"]),
        "--duration",
        str(cfg["duration"]),
    ]
    if args.resume:
        cmd.append("--resume")

    est_min = (cfg["num_benign"] * (cfg["duration"] + 0.5) + cfg["num_attack"] * (cfg["duration"] + 2.0)) / 60.0
    print(
        f"=== Starting Local Real Dataset Capture (preset={args.preset}: "
        f"{cfg['num_benign']} benign + {cfg['num_attack']} attack, est ~{est_min:.1f} min) ===",
        flush=True,
    )
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        sys.exit(proc.returncode)

    validate_and_split(out_abs)


if __name__ == "__main__":
    main()
