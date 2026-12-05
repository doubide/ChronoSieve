"""Fetch a full research-scale subset of CTU-13 botnet scenarios & CTU-Normal captures.

Downloads:
  - 6 diverse CTU-13 botnet scenarios (Neris, Rbot, Virut, Sogou): up to 16 MB PCAP prefix + binetflow
  - 4 CTU-Normal benign captures: up to 16 MB PCAP prefix each
Cleanly truncates BOTH classic libpcap and PCAPNG block boundaries to avoid any parse warnings.
"""

import os
import re
import ssl
import struct
import urllib.request

# Stratosphere MCFP uses Czech CESNET academic CA absent from default Windows Python store
CTX = ssl._create_unverified_context()

CTU_BOTNET_DIRS = [
    ("scenario1_neris", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-42/"),
    ("scenario2_neris", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-43/"),
    ("scenario4_rbot", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-45/"),
    ("scenario5_virut", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-46/"),
    ("scenario7_sogou", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-48/"),
    ("scenario10_rbot", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-51/"),
    ("scenario13_virut", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-54/"),
]

CTU_NORMAL_DIRS = [
    ("normal20", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Normal-20/"),
    ("normal21", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Normal-21/"),
    ("normal22", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Normal-22/"),
    ("normal23", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Normal-23/"),
    ("normal24", "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Normal-24/"),
]


def list_dir(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=25, context=CTX).read().decode("utf-8", errors="ignore")
    entries = []
    for m in re.finditer(r'href="([^"]+)"[^>]*>([^<]+)</a>', html):
        href = m.group(1)
        if href.startswith("?") or href.startswith("/") or href == "../":
            continue
        entries.append(href)
    return entries


def head_size(url: str) -> tuple[int, bool]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25, context=CTX) as resp:
        cl = int(resp.headers.get("Content-Length", "0") or 0)
        ar = "bytes" in (resp.headers.get("Accept-Ranges", "") or "").lower()
        return cl, ar


def truncate_capture_cleanly(data: bytes) -> bytes:
    """Keep only complete packets/blocks for both classic libpcap and PCAPNG formats."""
    if len(data) < 24:
        return data
    magic = data[:4]
    if magic == b"\x0a\x0d\x0d\x0a":
        # PCAPNG format
        pos = 0
        n = len(data)
        while pos + 8 <= n:
            _btype, blen = struct.unpack("<II", data[pos : pos + 8])
            if blen < 12 or pos + blen > n:
                break
            pos += blen
        return data[:pos]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4"):
        endian = "<" if magic == b"\xd4\xc3\xb2\xa1" else ">"
        pos = 24
        n = len(data)
        while pos + 16 <= n:
            _ts_sec, _ts_usec, incl_len, _orig_len = struct.unpack(endian + "IIII", data[pos : pos + 16])
            if incl_len > 262144 or pos + 16 + incl_len > n:
                break
            pos += 16 + incl_len
        return data[:pos]
    return data


def download_file(url: str, dst: str, max_bytes: int | None = None):
    headers = {"User-Agent": "Mozilla/5.0"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120, context=CTX) as resp:
        data = resp.read()
    if max_bytes is not None and dst.lower().endswith((".pcap", ".pcapng")):
        data = truncate_capture_cleanly(data)
    with open(dst, "wb") as f:
        f.write(data)
    return len(data)


def main(out_root: str = "data/ctu13_sample", pcap_cap_mb: int = 16):
    os.makedirs(out_root, exist_ok=True)
    cap_bytes = pcap_cap_mb * 1_000_000

    # 1. Botnet scenarios (target 6 diverse scenarios)
    fetched_bot = 0
    for name, url in CTU_BOTNET_DIRS:
        if fetched_bot >= 6:
            break
        print(f"\n=== Checking CTU-13 {name}: {url} ===", flush=True)
        try:
            entries = list_dir(url)
        except Exception as e:
            print(f"  [err] {e}", flush=True)
            continue
        pcaps = [e for e in entries if e.lower().endswith((".pcap", ".pcapng"))]
        label_dirs = [e for e in entries if "detailed-bidirectional" in e.lower()]
        if not pcaps:
            continue
        scen_dir = os.path.join(out_root, name)
        os.makedirs(scen_dir, exist_ok=True)

        pcap_url = url + pcaps[0]
        size, supports_range = head_size(pcap_url)
        dst_pcap = os.path.join(scen_dir, os.path.basename(pcaps[0]))
        if os.path.exists(dst_pcap) and os.path.getsize(dst_pcap) >= min(size, cap_bytes) * 0.95:
            print(f"  [skip] {pcaps[0]} ({os.path.getsize(dst_pcap)/1e6:.2f} MB)", flush=True)
        else:
            cap = None if size <= cap_bytes else (cap_bytes if supports_range else None)
            if cap is None and size > 35_000_000:
                print(f"  [skip] {pcaps[0]} is {size/1e6:.1f} MB without Range support", flush=True)
                continue
            tag = f"full {size/1e6:.2f} MB" if cap is None else f"{pcap_cap_mb} MB prefix of {size/1e6:.1f} MB"
            print(f"  -> downloading {pcaps[0]} ({tag})...", flush=True)
            nbytes = download_file(pcap_url, dst_pcap, max_bytes=cap)
            print(f"     saved {nbytes/1e6:.2f} MB", flush=True)

        if label_dirs:
            sub_url = url + label_dirs[0]
            try:
                sub_entries = list_dir(sub_url)
                binets = [e for e in sub_entries if e.lower().endswith(".binetflow")]
                if binets:
                    bf_url = sub_url + binets[0]
                    bf_size, bf_range = head_size(bf_url)
                    dst_bf = os.path.join(scen_dir, os.path.basename(binets[0]))
                    if not (os.path.exists(dst_bf) and os.path.getsize(dst_bf) >= min(bf_size, 4_000_000) * 0.95):
                        bf_cap = None if bf_size <= 8_000_000 else (4_000_000 if bf_range else None)
                        print(f"  -> downloading {binets[0]} ({bf_size/1e6:.2f} MB)...", flush=True)
                        bf_bytes = download_file(bf_url, dst_bf, max_bytes=bf_cap)
                        print(f"     saved {bf_bytes/1e6:.2f} MB", flush=True)
            except Exception as e:
                print(f"  [warn] binetflow fetch failed: {e}", flush=True)
        fetched_bot += 1

    # 2. CTU-Normal captures (target 4 captures, 16 MB prefix each)
    norm_root = os.path.join(out_root, "normal")
    os.makedirs(norm_root, exist_ok=True)
    fetched_norm = 0
    for name, url in CTU_NORMAL_DIRS:
        if fetched_norm >= 4:
            break
        print(f"\n=== Checking {name}: {url} ===", flush=True)
        try:
            entries = list_dir(url)
        except Exception as e:
            print(f"  [err] {e}", flush=True)
            continue
        pcaps = [e for e in entries if e.lower().endswith((".pcap", ".pcapng"))]
        if not pcaps:
            continue
        pcap_url = url + pcaps[0]
        size, supports_range = head_size(pcap_url)
        dst_pcap = os.path.join(norm_root, f"{name}_{os.path.basename(pcaps[0])}")
        if os.path.exists(dst_pcap) and os.path.getsize(dst_pcap) >= min(size, cap_bytes) * 0.95:
            print(f"  [skip] {os.path.basename(dst_pcap)} ({os.path.getsize(dst_pcap)/1e6:.2f} MB)", flush=True)
            fetched_norm += 1
            continue
        cap = None if size <= cap_bytes else (cap_bytes if supports_range else None)
        if cap is None and size > 35_000_000:
            continue
        tag = f"full {size/1e6:.2f} MB" if cap is None else f"{pcap_cap_mb} MB prefix of {size/1e6:.1f} MB"
        print(f"  -> downloading {pcaps[0]} ({tag})...", flush=True)
        nbytes = download_file(pcap_url, dst_pcap, max_bytes=cap)
        print(f"     saved {nbytes/1e6:.2f} MB", flush=True)
        fetched_norm += 1

    print("\n=== Full-scale CTU-13 + CTU-Normal fetch complete ===", flush=True)


if __name__ == "__main__":
    main()
