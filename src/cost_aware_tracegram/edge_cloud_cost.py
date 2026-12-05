"""Edge-Cloud Collaborative Selective Traffic Mirroring Analytical Cost Model for ChronoSieve.

Models estimated telemetry mirroring volume and link-constrained edge-to-cloud
serialization latency when an edge gateway selectively mirrors Top-K truncated flows
(with piggybacked compact edge metadata) to a cloud deep analytics node:

  1. Nominal mirrored payload bytes (1-byte-per-token assumption):
     min(len(flow.tokens), L_deep) bytes. Note: offline token sequences contain
     special markers (256/257/259) alongside raw bytes 0..255 without an implemented
     binary wire codec, so this is a nominal 1 B/token payload estimate.
  2. Per-flow encapsulation framing header: H_hdr = 16 bytes
     (flow index, arrival timestamp, truncated length, telemetry flags).
  3. Piggybacked edge telemetry metadata (when context feedback is enabled):
     4 * (6 + |F_fast|) bytes per kept flow (float32).
  4. Analytical serialization latency model at assumed link rate R_link (Mbps):
     t_net(x; R_link) = 8 * B_tx(x) / (R_link * 1e3)  [ms].
     (Analytical model estimate excluding propagation RTT and queuing; not measured
     over a physical rate-limited tunnel.)
  5. Five-stage Edge-Cloud hybrid estimated latency (measured compute + modeled tx):
     cost_EC(x; R_link) = (t_ext + t_score) + t_net(x; R_link) + (t_enc + t_agg).
"""

from typing import Dict, Sequence, Tuple

from .data_loader import FlowRecord, TraceRecord

FLOW_RECORD_HDR_BYTES: int = 16
CONTEXT_FLOAT_BYTES: int = 4
DEFAULT_UPLINK_MBPS: float = 10.0


def compute_raw_full_mirroring_bytes(trace: TraceRecord) -> int:
    """Sum of raw packet lengths across retained packets in `trace` (<=30 pkts/flow, without ERSPAN outer headers)."""
    return int(sum(sum(int(p[1]) for p in fl.pkts) for fl in trace.flows))


def compute_mirroring_bytes(
    kept_flows: Sequence[FlowRecord],
    l_deep: int,
    num_context_dims: int = 0,
    header_bytes: int = FLOW_RECORD_HDR_BYTES,
) -> Tuple[int, int, int, int]:
    """Estimate mirrored bytes under the 1-byte-per-token nominal payload assumption.

    Returns:
        (total_bytes, payload_bytes, framing_bytes, metadata_bytes)
    """
    k_eff = len(kept_flows)
    if k_eff == 0 or l_deep <= 0:
        return 0, 0, 0, 0

    payload_bytes = int(sum(min(len(fl.tokens), int(l_deep)) for fl in kept_flows))
    framing_bytes = int(k_eff * header_bytes)
    metadata_bytes = int(k_eff * max(int(num_context_dims), 0) * CONTEXT_FLOAT_BYTES)
    total_bytes = payload_bytes + framing_bytes + metadata_bytes
    return total_bytes, payload_bytes, framing_bytes, metadata_bytes


def compute_uplink_tx_ms(total_bytes: float, uplink_mbps: float = DEFAULT_UPLINK_MBPS) -> float:
    """Serialization / transmission latency (ms) over a mirroring link of capacity `uplink_mbps`."""
    if total_bytes <= 0.0:
        return 0.0
    if uplink_mbps <= 0.0:
        raise ValueError("uplink_mbps must be positive")
    # bits = total_bytes * 8; Mbps = 1e6 bits/s = 1e3 bits/ms
    return float((8.0 * float(total_bytes)) / (float(uplink_mbps) * 1e3))


def compute_edge_cloud_metrics(
    t_ext_ms: float,
    t_score_ms: float,
    t_enc_ms: float,
    t_agg_ms: float,
    kept_flows: Sequence[FlowRecord],
    l_deep: int,
    num_context_dims: int = 0,
    uplink_mbps: float = DEFAULT_UPLINK_MBPS,
) -> Dict[str, float]:
    """Compute full 5-stage Edge-Cloud latency and mirroring bandwidth breakdown for one trace."""
    total_b, payload_b, hdr_b, meta_b = compute_mirroring_bytes(
        kept_flows, l_deep=l_deep, num_context_dims=num_context_dims
    )
    net_tx_ms = compute_uplink_tx_ms(total_b, uplink_mbps=uplink_mbps)
    edge_ms = float(t_ext_ms + t_score_ms)
    cloud_ms = float(t_enc_ms + t_agg_ms)
    ec_cost_ms = edge_ms + net_tx_ms + cloud_ms
    return {
        "tx_bytes": float(total_b),
        "tx_kb": float(total_b / 1024.0),
        "payload_kb": float(payload_b / 1024.0),
        "hdr_bytes": float(hdr_b),
        "meta_bytes": float(meta_b),
        "meta_ratio_pct": float(100.0 * meta_b / max(total_b, 1)),
        "edge_ms": edge_ms,
        "net_tx_ms": net_tx_ms,
        "cloud_ms": cloud_ms,
        "compute_ms": edge_ms + cloud_ms,
        "ec_cost_ms": ec_cost_ms,
    }
