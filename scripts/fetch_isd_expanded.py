"""Fetch a full research-scale real ISD (ETF IoT Botnet) subset via HTTP Range requests.

Pulls:
  - Benign: 30 MB compressed prefix from each of the 2 benign archives (~65-75 MB valid PCAPNG)
  - Malware: up to 25 diverse complete malware captures covering both Attack=Y and Attack=N
    sessions across Mirai, Gafgyt/Bashlite, etc.
"""

import os
import sys
import zipfile
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from fetch_isd_sample import (
    ISD_ARCHIVES,
    TailRangeFile,
    extract_zip_entry,
    truncate_pcapng_to_complete_blocks,
)


def fetch_expanded(out_root: str = "data/isd_expanded"):
    os.makedirs(out_root, exist_ok=True)
    meta_src = os.path.join("data", "isd_sample", "malware_description.csv")
    meta_dst = os.path.join(out_root, "malware_description.csv")
    attack_yes_names = set()
    if os.path.exists(meta_src):
        with open(meta_src, "rb") as s, open(meta_dst, "wb") as d:
            d.write(s.read())
    if os.path.exists(meta_dst):
        df = pd.read_csv(meta_dst)
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            if str(row.get("Attack(Y/N)", "")).strip().upper() == "Y":
                attack_yes_names.add(str(row["File Name"]).strip())

    # 1. Benign prefixes: 30 MB compressed each -> ~70 MB total real benign pcapng
    ben_dir = os.path.join(out_root, "benign")
    os.makedirs(ben_dir, exist_ok=True)
    cfg = ISD_ARCHIVES["benign"]
    print("=== Fetching full-scale ISD benign prefixes (30 MB comp each) ===", flush=True)
    remote = TailRangeFile(cfg["url"], cfg["size"])
    with zipfile.ZipFile(remote, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith((".pcap", ".pcapng")):
                continue
            base = os.path.basename(info.filename)
            dst = os.path.join(ben_dir, base)
            if os.path.exists(dst) and os.path.getsize(dst) >= 30_000_000:
                print(f"  [skip] {base} ({os.path.getsize(dst)/1e6:.2f} MB)", flush=True)
                continue
            print(f"  -> fetching 30.0 MB compressed prefix of {base}...", flush=True)
            raw = extract_zip_entry(cfg["url"], info, max_compressed_bytes=30_000_000)
            raw = truncate_pcapng_to_complete_blocks(raw)
            with open(dst, "wb") as f:
                f.write(raw)
            print(f"     saved {len(raw)/1e6:.2f} MB valid PCAPNG", flush=True)

    # 2. Malware: up to 25 complete captures (prioritizing Attack=Y + diverse Attack=N <= 8 MB comp)
    mal_dir = os.path.join(out_root, "malware")
    os.makedirs(mal_dir, exist_ok=True)
    cfg = ISD_ARCHIVES["malware"]
    print("\n=== Fetching full-scale ISD malware captures (up to 25 files) ===", flush=True)
    remote = TailRangeFile(cfg["url"], cfg["size"])
    with zipfile.ZipFile(remote, "r") as zf:
        infos = [
            i for i in zf.infolist()
            if not i.is_dir() and i.filename.lower().endswith((".pcap", ".pcapng"))
        ]
        att_y = sorted(
            [i for i in infos if os.path.basename(i.filename) in attack_yes_names and 20_000 <= i.compress_size <= 8_000_000],
            key=lambda i: i.compress_size,
        )
        att_n = sorted(
            [i for i in infos if os.path.basename(i.filename) not in attack_yes_names and 20_000 <= i.compress_size <= 6_000_000],
            key=lambda i: i.compress_size,
        )
        chosen = att_y[:10] + att_n[:15]
        print(f"Selected {len(chosen)} malware captures ({min(len(att_y),10)} Attack=Y, {min(len(att_n),15)} Attack=N)", flush=True)
        for info in chosen:
            base = os.path.basename(info.filename)
            dst = os.path.join(mal_dir, base)
            if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
                print(f"  [skip] {base} ({info.file_size/1024:.1f} KB)", flush=True)
                continue
            tag = "Attack=Y" if base in attack_yes_names else "Attack=N"
            print(f"  -> fetching {base} [{tag}] ({info.compress_size/1024:.1f} KB comp)...", flush=True)
            raw = extract_zip_entry(cfg["url"], info)
            with open(dst, "wb") as f:
                f.write(raw)
            print(f"     saved {len(raw)/1024:.1f} KB", flush=True)
    print("\n=== Full-scale ISD fetch complete ===", flush=True)


if __name__ == "__main__":
    fetch_expanded()
