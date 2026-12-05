"""Windows launcher for the WSL2 isolated real-traffic capture platform.

Invokes testbed/run_capture_testbed.py inside WSL2 Ubuntu, captures real kernel TCP/UDP/TLS
multi-flow traces into data/self_captured/, and validates every captured PCAP with Scapy.
"""

import argparse
import json
import os
import subprocess
import sys

from scapy.all import IP, TCP, UDP, PcapReader


def win_to_wsl_path(win_path: str) -> str:
    p = os.path.abspath(win_path).replace("\\", "/")
    drive = p[0].lower()
    return f"/mnt/{drive}{p[2:]}"


def verify_captured_dataset(out_dir: str):
    gt_path = os.path.join(out_dir, "ground_truth.json")
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    attacker_ip = gt["topology"]["attacker_ip"]
    print(f"\n=== Verifying Captured Real Dataset ({len(gt['traces'])} traces) ===")
    for tr in gt["traces"]:
        fp = os.path.join(out_dir, tr["pcap"])
        pkts = 0
        flows = set()
        att_flows = set()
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
        print(
            f"  {tr['trace_id']:12s} | label={tr['label']} | pkts={pkts:4d} | "
            f"total_flows={len(flows):3d} | attacker_flows={len(att_flows):2d} | benign_flows={len(flows)-len(att_flows):3d}"
        )


def main():
    parser = argparse.ArgumentParser(description="Capture controlled real multi-flow traces via WSL2 testbed")
    parser.add_argument("--out-dir", type=str, default="data/self_captured")
    parser.add_argument("--num-benign", type=int, default=6)
    parser.add_argument("--num-attack", type=int, default=6)
    parser.add_argument("--duration", type=float, default=4.5)
    args = parser.parse_args()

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
        str(args.num_benign),
        "--num-attack",
        str(args.num_attack),
        "--duration",
        str(args.duration),
    ]
    print("Running WSL2 isolated testbed:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        sys.exit(proc.returncode)

    verify_captured_dataset(out_abs)


if __name__ == "__main__":
    main()
