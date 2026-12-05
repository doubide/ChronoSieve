"""Data loading, M0 tokenization, and trace construction (standard & mixed-background)."""

from dataclasses import dataclass
import glob
import os
import random
import struct
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scapy.layers.l2
import scapy.layers.inet
import scapy.layers.inet6
from scapy.all import Ether, IP, TCP, UDP, PcapReader


def pcaplinktype_encoder(pkt) -> int:
    """Encode Scapy link-layer type to integer token (Tracegram M0 protocol)."""
    t = type(pkt)
    mapping = {
        scapy.layers.l2.Loopback: 1,
        scapy.layers.l2.Dot3: 2,
        scapy.layers.l2.Ether: 3,
        scapy.layers.l2.CookedLinux: 9,
        scapy.layers.l2.CookedLinuxV2: 20,
        scapy.layers.inet.IP: 21,
        scapy.layers.inet6.IPv6: 6,
    }
    return mapping.get(t, 3)


def zero_out_packet(packet):
    """Mask L2/L3/L4 addressing shortcuts (MAC/IP/Port) and zero derived IP/TCP/UDP checksums."""
    if IP in packet:
        packet[IP].src = "0.0.0.0"
        packet[IP].dst = "0.0.0.0"
        packet[IP].chksum = 0
    if TCP in packet:
        packet[TCP].sport = 0
        packet[TCP].dport = 0
        packet[TCP].chksum = 0
    if UDP in packet:
        packet[UDP].sport = 0
        packet[UDP].dport = 0
        packet[UDP].chksum = 0
    if Ether in packet:
        packet[Ether].src = "00:00:00:00:00:00"
        packet[Ether].dst = "00:00:00:00:00:00"
    return packet


@dataclass
class FlowRecord:
    """Represents a single 5-tuple network flow with both packet metadata and M0 tokens."""
    flow_id: str
    start_ts: float
    # Each packet tuple: (ts, pkt_len, is_src, proto, sport, dport, ttl, winsize, tcp_flags)
    pkts: List[Tuple[float, int, int, int, int, int, int, int, int]]
    tokens: List[int]  # Tracegram M0 lossless byte+timestamp token sequence
    is_malicious_flow: int  # 1 if from malware session / matches CnC/attack, 0 if benign background
    src_ip: str = ""
    dst_ip: str = ""


@dataclass
class TraceRecord:
    """Represents a multi-flow trace (MIL bag) ordered by flow arrival timestamp."""
    trace_id: str
    flows: List[FlowRecord]
    label: int  # 0 = benign trace, 1 = attack trace
    bg_ratio: float = 0.0  # fraction of benign background flows in this trace


def tokenize_packets_m0(pkts_scapy, max_tokens: int = 512) -> List[int]:
    """Tracegram M0 packet tokenization: [CLS]=259, per-packet [HEAD]=256 + linktype + 8B delta-t + bytes, [END]=257."""
    tokens = [259]
    last_time = None
    for pkt in pkts_scapy:
        ts = float(pkt.time)
        pkt_clean = zero_out_packet(pkt.copy())
        data = bytes(pkt_clean)
        d_time = 0.0 if last_time is None else (ts - last_time)
        last_time = ts
        time_encoded = struct.pack(">d", d_time)
        link_tok = pcaplinktype_encoder(pkt_clean)
        if link_tok is None:
            link_tok = 3  # Ether fallback
        vec = [256, int(link_tok)] + list(time_encoded + data)
        tokens.extend(vec)
        if len(tokens) >= max_tokens:
            break
    tokens = tokens[: max_tokens - 1]
    tokens.append(257)
    return tokens


def load_malware_metadata(csv_path: str) -> Dict[str, dict]:
    """Load ISD malware_description.csv for ground-truth Bot/CnC/Attack IP attribution."""
    meta = {}
    if not os.path.exists(csv_path):
        return meta
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for _, row in df.iterrows():
        fname = str(row["File Name"]).strip()
        meta[fname] = {
            "bot_ip": str(row.get("Bot Address", "")).strip(),
            "cnc_ip": str(row.get("CnC Address", "")).strip(),
            "attack_flag": str(row.get("Attack(Y/N)", "")).strip(),
            "attacked_ip": str(row.get("Attacked Address", "")).strip(),
            "tags": str(row.get("URLHaus Tags", "")).strip(),
        }
    return meta


def parse_pcap_to_flows(
    fp: str,
    is_malware_file: bool,
    max_pkts_per_flow: int = 50,
    max_tokens: int = 512,
    malware_meta: Optional[dict] = None,
    bot_ips: Optional[set] = None,
) -> List[FlowRecord]:
    """Parse a pcap/pcapng file into time-ordered FlowRecord objects.

    When `malware_meta` (ISD Bot/CnC/Attacked IPs) or `bot_ips` (CTU-13 infected bot hosts)
    is provided, only flows touching documented malicious/bot endpoints are labeled malicious.
    """
    raw_flows = {}
    fname = os.path.basename(fp)
    with PcapReader(fp) as reader:
        for pkt in reader:
            if IP not in pkt:
                continue
            ip = pkt[IP]
            proto = int(ip.proto)
            if proto == 6 and TCP in pkt:
                sport, dport = int(pkt[TCP].sport), int(pkt[TCP].dport)
                winsize = int(pkt[TCP].window)
                flags = int(pkt[TCP].flags)
            elif proto == 17 and UDP in pkt:
                sport, dport = int(pkt[UDP].sport), int(pkt[UDP].dport)
                winsize = 0
                flags = 0
            else:
                continue

            ep_a = (ip.src, sport)
            ep_b = (ip.dst, dport)
            key = (proto, ep_a, ep_b) if ep_a <= ep_b else (proto, ep_b, ep_a)
            if key not in raw_flows:
                raw_flows[key] = {
                    "init_ep": ep_a,
                    "start_ts": float(pkt.time),
                    "src_ip": ip.src,
                    "dst_ip": ip.dst,
                    "meta_pkts": [],
                    "scapy_pkts": [],
                }
            entry = raw_flows[key]
            if len(entry["meta_pkts"]) < max_pkts_per_flow:
                is_src = 1 if ep_a == entry["init_ep"] else 0
                entry["meta_pkts"].append(
                    (
                        float(pkt.time),
                        int(len(pkt)),
                        is_src,
                        proto,
                        sport,
                        dport,
                        int(ip.ttl),
                        winsize,
                        flags,
                    )
                )
            # Keep enough raw packets to fill max_tokens
            if len(entry["scapy_pkts"]) < 16:
                entry["scapy_pkts"].append(pkt)

    # Build documented malicious IP set if metadata is supplied
    doc_ips = set()
    if malware_meta:
        for k in ("bot_ip", "cnc_ip", "attacked_ip"):
            v = str(malware_meta.get(k, "")).strip()
            if v and v not in ("-", "nan", "None", "NULL"):
                doc_ips.add(v)
    if bot_ips:
        doc_ips.update(bot_ips)

    # Convert to FlowRecord sorted by start timestamp
    flow_records: List[FlowRecord] = []
    sorted_items = sorted(raw_flows.items(), key=lambda kv: kv[1]["start_ts"])
    for idx, (_key, entry) in enumerate(sorted_items):
        tokens = tokenize_packets_m0(entry["scapy_pkts"], max_tokens=max_tokens)
        if not is_malware_file:
            is_mal = 0
        elif doc_ips:
            is_mal = 1 if (entry["src_ip"] in doc_ips or entry["dst_ip"] in doc_ips) else 0
        else:
            is_mal = 1
        flow_records.append(
            FlowRecord(
                flow_id=f"{fname}#f{idx}",
                start_ts=entry["start_ts"],
                pkts=entry["meta_pkts"],
                tokens=tokens,
                is_malicious_flow=is_mal,
                src_ip=entry["src_ip"],
                dst_ip=entry["dst_ip"],
            )
        )
    return flow_records


def load_isd_flow_pools(
    data_root: str,
    max_pkts_per_flow: int = 50,
    max_tokens: int = 512,
) -> Tuple[List[FlowRecord], Dict[str, List[FlowRecord]], Dict[str, dict]]:
    """Load benign flow pool and per-file malware flow sequences from ISD sample directory."""
    meta = load_malware_metadata(os.path.join(data_root, "malware_description.csv"))

    benign_flows: List[FlowRecord] = []
    for fp in sorted(glob.glob(os.path.join(data_root, "benign", "*.pcap*"))):
        benign_flows.extend(
            parse_pcap_to_flows(fp, is_malware_file=False, max_pkts_per_flow=max_pkts_per_flow, max_tokens=max_tokens)
        )

    malware_by_file: Dict[str, List[FlowRecord]] = {}
    for fp in sorted(glob.glob(os.path.join(data_root, "malware", "*.pcap*"))):
        fname = os.path.basename(fp)
        malware_by_file[fname] = parse_pcap_to_flows(
            fp,
            is_malware_file=True,
            max_pkts_per_flow=max_pkts_per_flow,
            max_tokens=max_tokens,
            malware_meta=meta.get(fname),
        )

    return benign_flows, malware_by_file, meta


def build_mixed_background_traces(
    benign_flows: List[FlowRecord],
    malware_by_file: Dict[str, List[FlowRecord]],
    num_benign_traces: int = 40,
    num_attack_traces: int = 40,
    flows_per_trace: Tuple[int, int] = (18, 32),
    bg_ratio: float = 0.70,
    seed: int = 42,
) -> Tuple[List[TraceRecord], List[TraceRecord]]:
    """Construct train/test split of realistic multi-flow traces with strict flow-level disjointness.

    Benign flows and malware files are partitioned BEFORE trace assembly so no flow leaks
    between training and test sets.
    In attack traces, a contiguous temporal sequence of malware flows (preserving multi-stage
    ordering) is interleaved with benign background flows according to `bg_ratio`.
    """
    rng = random.Random(seed)

    # Split benign flow pool 70/30 by time/index to avoid leakage
    ben_shuffled = list(benign_flows)
    rng.shuffle(ben_shuffled)
    ben_split = int(0.7 * len(ben_shuffled))
    ben_train, ben_test = ben_shuffled[:ben_split], ben_shuffled[ben_split:]

    # Split each malware file's ordered flow sequence 70/30 temporally (first 70% train, last 30% test)
    mal_train_chunks: List[List[FlowRecord]] = []
    mal_test_chunks: List[List[FlowRecord]] = []
    for fname, flist in sorted(malware_by_file.items()):
        cut = int(0.7 * len(flist))
        if cut >= 4:
            mal_train_chunks.append(flist[:cut])
        if len(flist) - cut >= 4:
            mal_test_chunks.append(flist[cut:])

    def make_split(ben_pool, mal_chunks, n_ben, n_att, prefix):
        traces: List[TraceRecord] = []
        # 1. Benign traces
        for i in range(n_ben):
            n_total = rng.randint(flows_per_trace[0], flows_per_trace[1])
            chosen = [rng.choice(ben_pool) for _ in range(n_total)]
            # Assign realistic monotonic arrival timestamps for this trace window
            ordered = sorted(chosen, key=lambda f: f.start_ts)
            traces.append(TraceRecord(trace_id=f"{prefix}_ben_{i}", flows=ordered, label=0, bg_ratio=1.0))

        # 2. Attack traces: contiguous malware sub-sequence interleaved with benign background
        for i in range(n_att):
            n_total = rng.randint(flows_per_trace[0], flows_per_trace[1])
            n_mal = max(2, int(round(n_total * (1.0 - bg_ratio))))
            n_bg = max(0, n_total - n_mal)

            chunk = rng.choice(mal_chunks)
            if len(chunk) <= n_mal:
                mal_seq = list(chunk)
            else:
                start_idx = rng.randint(0, len(chunk) - n_mal)
                mal_seq = list(chunk[start_idx : start_idx + n_mal])

            bg_seq = [rng.choice(ben_pool) for _ in range(n_bg)]

            # Interleave malware sequence (preserving its internal temporal order) into random slots
            total_slots = len(mal_seq) + len(bg_seq)
            mal_positions = sorted(rng.sample(range(total_slots), len(mal_seq)))
            mal_pos_set = set(mal_positions)
            combined: List[FlowRecord] = []
            m_ptr, b_ptr = 0, 0
            for slot in range(total_slots):
                if slot in mal_pos_set:
                    combined.append(mal_seq[m_ptr])
                    m_ptr += 1
                else:
                    combined.append(bg_seq[b_ptr])
                    b_ptr += 1
            actual_bg_ratio = len(bg_seq) / max(len(combined), 1)
            traces.append(
                TraceRecord(
                    trace_id=f"{prefix}_att_{i}",
                    flows=combined,
                    label=1,
                    bg_ratio=actual_bg_ratio,
                )
            )
        rng.shuffle(traces)
        return traces

    n_ben_tr = int(round(num_benign_traces * 0.7))
    n_ben_te = num_benign_traces - n_ben_tr
    n_att_tr = int(round(num_attack_traces * 0.7))
    n_att_te = num_attack_traces - n_att_tr

    train_traces = make_split(ben_train, mal_train_chunks, n_ben_tr, n_att_tr, "tr")
    test_traces = make_split(ben_test, mal_test_chunks, n_ben_te, n_att_te, "te")
    return train_traces, test_traces
