"""Stage 2: Tracegram Flow Encoder (M1) + Temporally-Aware Aggregation & Attribution (M2+M3).

Reuses Tracegram_repo's AutoregressiveWrapper + LinearAttentionTransformerLM (M1)
and BiLSTM + Query-Attention + Conv1d + MLP architecture (M2+M3), adding:
  - Configurable deep truncation length L_deep
  - Clean ablation toggles (use_bilstm, use_attention) for RQ3
  - Accurate GPU/CPU timing and Attribution Recall@alpha for RQ5
"""

from functools import partial
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from linear_attention_transformer import LinearAttentionTransformerLM
from linear_attention_transformer.autopadder import Autopadder

from .data_loader import FlowRecord, TraceRecord


def _pad_to_multiple(x: torch.Tensor, fill_value: int, target_length: int = 256) -> torch.Tensor:
    bsz, cur_len = x.size()
    rem = cur_len % target_length
    pad_len = (target_length - rem) if rem != 0 else 0
    if pad_len == 0:
        return x
    out = torch.full((bsz, cur_len + pad_len), fill_value, dtype=x.dtype, device=x.device)
    out[:, :cur_len] = x
    return out


class AutoregressiveWrapper(nn.Module):
    """Self-contained autoregressive & classification/feature wrapper for M1 Linear-Attention LM.

    Follows the Tracegram M1 wrapper design (autoregressive Stage-0 pretraining + single-query
    TransformerDecoderLayer flow-embedding extraction) with identical parameter naming for
    checkpoint compatibility.
    """

    def __init__(self, net: LinearAttentionTransformerLM, ignore_index: int = 258, pad_value: int = 258):
        super().__init__()
        self.pad_value = pad_value
        self.ignore_index = ignore_index
        self.net = Autopadder(net)
        self.max_seq_len = net.max_seq_len

    def forward(self, x, return_loss: bool = True, **kwargs):
        pad = partial(pad_sequence, batch_first=True, padding_value=self.pad_value)
        if not return_loss:
            if not isinstance(x, torch.Tensor):
                x = pad(x)
            return self.net(x, **kwargs)
        if isinstance(x, torch.Tensor):
            xi, xo = x[:, :-1], x[:, 1:]
        else:
            xi = pad([t[:-1] for t in x])
            xo = pad([t[1:] for t in x])
        out = self.net(xi, **kwargs)
        return F.cross_entropy(out.transpose(1, 2), xo, ignore_index=self.ignore_index, reduction="none")

    def init_cls(self, class_num: int, feature_size: int = 256):
        self.decoder_layer = nn.TransformerDecoderLayer(d_model=feature_size, nhead=4, batch_first=True)
        self.cls_embedding = nn.Embedding(1, feature_size)
        self.out = nn.Linear(feature_size, class_num)

    def _encode_sequence(self, x, **kwargs) -> torch.Tensor:
        pad = partial(pad_sequence, batch_first=True, padding_value=self.pad_value)
        if not isinstance(x, torch.Tensor):
            x = pad(x)
        x = _pad_to_multiple(x, self.pad_value, target_length=256)
        x = self.net.net.token_emb(x)
        x = x + self.net.net.pos_emb(x).type(x.type())
        layer_pos_emb = self.net.net.layer_pos_emb(x)
        x = self.net.net.transformer(x, pos_emb=layer_pos_emb, **kwargs)
        x = self.net.net.norm(x)
        tgt_idx = torch.zeros((x.shape[0], 1), dtype=torch.long, device=x.device)
        embedded_tgt = self.cls_embedding(tgt_idx)
        return self.decoder_layer(embedded_tgt, x)

    def forward_cls(self, x, **kwargs) -> torch.Tensor:
        h = F.leaky_relu(self._encode_sequence(x, **kwargs))
        return self.out(h)[:, 0, :]

    def forward_feature(self, x, **kwargs) -> torch.Tensor:
        return self._encode_sequence(x, **kwargs)[:, 0, :]


def build_m1_flow_encoder(
    vocab_size: int = 260,
    max_seq_len: int = 512,
    depth: int = 2,
    dim: int = 256,
    heads: int = 4,
    num_classes: int = 2,
) -> AutoregressiveWrapper:
    """Controlled small-scale Tracegram M1 Linear-Attention Flow Encoder."""
    lm = LinearAttentionTransformerLM(
        num_tokens=vocab_size,
        dim=dim,
        heads=heads,
        depth=depth,
        max_seq_len=max_seq_len,
        causal=True,
        ff_dropout=0.1,
        attn_layer_dropout=0.1,
        attn_dropout=0.1,
        emb_dim=256,
        dim_head=64,
        blindspot_size=64,
        n_local_attn_heads=max(1, heads // 2),
        local_attn_window_size=256,
        reversible=True,
        ff_chunks=2,
        ff_glu=True,
        attend_axially=False,
        shift_tokens=True,
    )
    wrapper = AutoregressiveWrapper(lm)
    wrapper.init_cls(class_num=num_classes)
    return wrapper


def truncate_tokens(tokens: List[int], max_len: int) -> List[int]:
    """Truncate a Tracegram M0 token sequence to length `max_len`, preserving trailing [END]=257."""
    if len(tokens) <= max_len:
        return tokens
    return tokens[: max_len - 1] + [257]


def pretrain_m1_autoregressive(
    encoder: AutoregressiveWrapper,
    train_traces: List[TraceRecord],
    device: torch.device,
    max_len: int = 512,
    steps: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
) -> float:
    """Unsupervised autoregressive next-token pretraining of M1 (Tracegram Stage-0)."""
    rng = random.Random(seed)
    all_flows = [fl.tokens for tr in train_traces for fl in tr.flows]
    rng.shuffle(all_flows)
    encoder = encoder.to(device)
    encoder.train()
    optimizer = optim.AdamW(encoder.parameters(), lr=lr)
    last_loss = 0.0
    n = max(len(all_flows), 1)
    for step in range(steps):
        batch = [all_flows[(step * batch_size + j) % n] for j in range(batch_size)]
        bx = [torch.tensor(truncate_tokens(toks, max_len), dtype=torch.long, device=device) for toks in batch]
        optimizer.zero_grad()
        loss = encoder(bx, return_loss=True).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.item())
    return last_loss


def fine_tune_m1_encoder(
    encoder: AutoregressiveWrapper,
    train_traces: List[TraceRecord],
    device: torch.device,
    max_len: int = 512,
    steps: int = 120,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    flow_filter=None,
    filter_top_k: int = 8,
) -> float:
    """Task-specific M1 fine-tuning under Tracegram's weakly supervised MIL bag labels.

    When `flow_filter` is provided (optional Stage-1 warm-start), only Stage-1 top-K
    candidate flows from each attack trace are used to reduce weak-label background noise.
    """
    rng = random.Random(seed)
    ben_samples, att_samples = [], []
    for tr in train_traces:
        if tr.label == 0:
            for fl in tr.flows:
                ben_samples.append((fl.tokens, 0))
        else:
            if flow_filter is not None:
                kept, _, _, _, _, _ = flow_filter.filter_trace(tr, k_keep=filter_top_k, preserve_order=True)
            else:
                kept = tr.flows
            for fl in kept:
                att_samples.append((fl.tokens, 1))
    rng.shuffle(ben_samples)
    rng.shuffle(att_samples)

    encoder = encoder.to(device)
    encoder.train()
    optimizer = optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    last_loss = 0.0
    half = max(1, batch_size // 2)
    for step in range(steps):
        b0 = [ben_samples[(step * half + j) % len(ben_samples)] for j in range(half)]
        b1 = [att_samples[(step * half + j) % len(att_samples)] for j in range(half)]
        batch = b0 + b1
        rng.shuffle(batch)
        bx = [torch.tensor(truncate_tokens(toks, max_len), dtype=torch.long, device=device) for toks, _ in batch]
        by = torch.tensor([y for _, y in batch], dtype=torch.long, device=device)
        optimizer.zero_grad()
        logits = encoder.forward_cls(bx)
        loss = F.cross_entropy(logits, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_loss = float(loss.item())
    return last_loss


@torch.no_grad()
def encode_flows_m1(
    encoder: AutoregressiveWrapper,
    flows: List[FlowRecord],
    device: torch.device,
    l_deep: int = 512,
) -> Tuple[torch.Tensor, float]:
    """Encode a list of flows into [num_flows, 256] embeddings and measure exact M1 time (ms)."""
    encoder.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    bx = [torch.tensor(truncate_tokens(fl.tokens, l_deep), dtype=torch.long, device=device) for fl in flows]
    embs = encoder.forward_feature(bx)  # [num_flows, 256]
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return embs.detach(), elapsed_ms


class TracegramM2M3Net(nn.Module):
    """Tracegram M2 (BiLSTM + Query-Attention) + M3 (Conv1d + MLP) with RQ3 ablation toggles."""

    def __init__(
        self,
        num_classes: int = 2,
        emb_num: int = 50,
        feature_size: int = 256,
        context_dim: int = 0,
        use_bilstm: bool = True,
        use_attention: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.emb_num = emb_num
        self.feature_size = feature_size
        self.context_dim = context_dim
        self.use_bilstm = use_bilstm
        self.use_attention = use_attention

        if context_dim > 0:
            self.emb_ln = nn.LayerNorm(feature_size)
            self.ctx_proj = nn.Sequential(
                nn.Linear(feature_size + context_dim, feature_size),
                nn.LayerNorm(feature_size),
                nn.LeakyReLU(),
            )
        else:
            self.emb_ln = None
            self.ctx_proj = None

        self.emb2 = nn.Embedding(emb_num, feature_size)
        self.ss_wk_linear1 = nn.Linear(feature_size, feature_size)
        self.ss_wv_linear1 = nn.Linear(feature_size, feature_size)
        self.t_lstm = nn.LSTM(feature_size, feature_size, 1, bidirectional=True)

        self.c_conv1 = nn.Conv1d(in_channels=emb_num, out_channels=emb_num, kernel_size=1)
        self.c_conv2 = nn.Conv1d(in_channels=emb_num, out_channels=1, kernel_size=1)
        self.c_linear1 = nn.Linear(feature_size, 100)
        self.c_linear2 = nn.Linear(100, 100)
        self.c_linear3 = nn.Linear(100, 50)
        self.c_linear4 = nn.Linear(50, num_classes)

        self.c_bn1 = nn.LayerNorm([emb_num, feature_size])
        self.c_bn2 = nn.LayerNorm([emb_num, feature_size])
        self.c_bn3 = nn.LayerNorm(100)
        self.c_bn4 = nn.LayerNorm(100)

    def aggregate_trace(
        self, flow_embs: torch.Tensor, flow_ctx: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate [num_flows, D] (+ optional Stage-1/temporal context) into trace fingerprint + attribution."""
        x = flow_embs
        if self.ctx_proj is not None and flow_ctx is not None:
            x = self.ctx_proj(torch.cat([self.emb_ln(x), flow_ctx], dim=-1))
        if self.use_bilstm:
            h = x.view(x.shape[0], 1, self.feature_size)
            h, _ = self.t_lstm(h)
            h = h.view(x.shape[0], self.feature_size, 2)
            x = h[:, :, 0] + h[:, :, 1]

        if self.use_attention:
            query = self.emb2(torch.arange(0, self.emb_num, device=x.device).long())
            key = self.ss_wk_linear1(x).t()
            value = self.ss_wv_linear1(x)
            attn_a = query.mm(key) / (self.feature_size ** 0.5)
            attn_soft = F.softmax(attn_a, dim=1)  # [emb_num, num_flows]
            attn_x = F.leaky_relu(attn_soft.mm(value)).view(1, self.emb_num, self.feature_size)
            flow_scores = attn_soft.mean(dim=0)  # [num_flows]
            return attn_x, flow_scores
        else:
            # Mean-pooling ablation (no attention)
            pooled = x.mean(dim=0, keepdim=True).unsqueeze(1).expand(1, self.emb_num, self.feature_size)
            uniform_scores = torch.full((x.shape[0],), 1.0 / max(x.shape[0], 1), device=x.device)
            return pooled.contiguous(), uniform_scores

    def aggregate_batch(
        self,
        flow_embs_batch: torch.Tensor,
        flow_ctx_batch: Optional[torch.Tensor],
        lengths: List[int],
    ) -> torch.Tensor:
        """Exact batched equivalent of `aggregate_trace` for fast GPU training/validation.

        Args:
            flow_embs_batch: [B, K_max, D]
            flow_ctx_batch : [B, K_max, C] or None
            lengths        : list of valid sequence lengths per item in batch
        Returns:
            attn_x: [B, emb_num, D]
        """
        bsz, k_max, _ = flow_embs_batch.shape
        x = flow_embs_batch
        if self.ctx_proj is not None and flow_ctx_batch is not None:
            x = self.ctx_proj(torch.cat([self.emb_ln(x), flow_ctx_batch], dim=-1))

        all_equal = all(l == k_max for l in lengths)
        if self.use_bilstm:
            if all_equal:
                h, _ = self.t_lstm(x.transpose(0, 1))  # [K, B, 2*D]
                h = h.view(k_max, bsz, self.feature_size, 2)
                x = (h[:, :, :, 0] + h[:, :, :, 1]).transpose(0, 1)  # [B, K, D]
            else:
                packed = nn.utils.rnn.pack_padded_sequence(
                    x, lengths, batch_first=True, enforce_sorted=False
                )
                h_packed, _ = self.t_lstm(packed)
                h, _ = nn.utils.rnn.pad_packed_sequence(
                    h_packed, batch_first=True, total_length=k_max
                )  # [B, K, 2*D]
                h = h.view(bsz, k_max, self.feature_size, 2)
                x = h[:, :, :, 0] + h[:, :, :, 1]

        if not all_equal:
            valid_mask = (
                torch.arange(k_max, device=x.device).unsqueeze(0)
                < torch.tensor(lengths, device=x.device).unsqueeze(1)
            )  # [B, K]
        else:
            valid_mask = None

        if self.use_attention:
            query = self.emb2(torch.arange(0, self.emb_num, device=x.device).long())  # [M, D]
            key = self.ss_wk_linear1(x)    # [B, K, D]
            value = self.ss_wv_linear1(x)  # [B, K, D]
            attn_a = torch.einsum("md,bkd->bmk", query, key) / (self.feature_size ** 0.5)
            if valid_mask is not None:
                attn_a = attn_a.masked_fill(~valid_mask.unsqueeze(1), -1e9)
            attn_soft = F.softmax(attn_a, dim=-1)  # [B, M, K]
            attn_x = F.leaky_relu(torch.bmm(attn_soft, value))  # [B, M, D]
            return attn_x
        else:
            if valid_mask is not None:
                mf = valid_mask.unsqueeze(-1).float()
                pooled = (x * mf).sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp(min=1.0)
            else:
                pooled = x.mean(dim=1, keepdim=True)  # [B, 1, D]
            return pooled.expand(bsz, self.emb_num, self.feature_size).contiguous()

    def classify_batch(self, x_in: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.c_conv1(self.c_bn1(x_in)))
        h = F.leaky_relu(self.c_conv2(self.c_bn2(h)))
        h = h.view(-1, self.feature_size)
        h = F.leaky_relu(self.c_bn3(self.c_linear1(h)))
        h = F.leaky_relu(self.c_bn4(self.c_linear2(h)))
        h = F.leaky_relu(self.c_linear3(h))
        return self.c_linear4(h)


def train_m2m3_aggregator(
    train_emb_traces: List[tuple],
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 1e-3,
    context_dim: int = 0,
    use_bilstm: bool = True,
    use_attention: bool = True,
    val_emb_traces: Optional[List[tuple]] = None,
    seed: int = 42,
) -> TracegramM2M3Net:
    """Train Tracegram M2+M3 aggregator with optional validation-best F1 checkpointing."""
    import copy as _copy
    from sklearn.metrics import f1_score as _f1

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TracegramM2M3Net(
        num_classes=2,
        emb_num=50,
        feature_size=256,
        context_dim=context_dim,
        use_bilstm=use_bilstm,
        use_attention=use_attention,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    def _collate_batch(batch_items: List[tuple]):
        lengths = [int(it[0].shape[0]) for it in batch_items]
        k_max = max(lengths)
        has_ctx = (len(batch_items[0]) == 3)
        bsz = len(batch_items)
        d_emb = batch_items[0][0].shape[1]
        if all(l == k_max for l in lengths):
            x_pad = torch.stack([it[0] for it in batch_items], dim=0)
            c_pad = torch.stack([it[1] for it in batch_items], dim=0) if has_ctx else None
        else:
            x_pad = torch.zeros((bsz, k_max, d_emb), dtype=batch_items[0][0].dtype, device=device)
            c_pad = (
                torch.zeros((bsz, k_max, batch_items[0][1].shape[1]), dtype=batch_items[0][1].dtype, device=device)
                if has_ctx
                else None
            )
            for bi, it in enumerate(batch_items):
                lk = lengths[bi]
                x_pad[bi, :lk] = it[0]
                if has_ctx:
                    c_pad[bi, :lk] = it[1]
        ys = torch.tensor([it[-1] for it in batch_items], dtype=torch.long, device=device)
        return x_pad, c_pad, lengths, ys

    best_state = None
    best_val_f1 = -1.0
    data = list(train_emb_traces)
    val_collated = _collate_batch(val_emb_traces) if (val_emb_traces is not None and len(val_emb_traces) > 0) else None
    n_train = len(data)

    for _ in range(epochs):
        model.train()
        rng.shuffle(data)
        for start in range(0, n_train, batch_size):
            chunk = data[start : start + batch_size]
            if len(chunk) < 2:
                continue
            x_pad, c_pad, lengths, y_t = _collate_batch(chunk)
            optimizer.zero_grad()
            mids = model.aggregate_batch(x_pad, c_pad, lengths)
            logits = model.classify_batch(mids)
            loss = F.cross_entropy(logits, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if val_collated is not None:
            model.eval()
            with torch.no_grad():
                vx_pad, vc_pad, vlen, vy_t = val_collated
                vmids = model.aggregate_batch(vx_pad, vc_pad, vlen)
                vpreds = model.classify_batch(vmids).argmax(dim=1).cpu().numpy()
                vy_np = vy_t.cpu().numpy()
            vf1 = float(_f1(vy_np, vpreds, average="binary", zero_division=0))
            if vf1 >= best_val_f1:
                best_val_f1 = vf1
                best_state = _copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def infer_m2m3_single(
    model: TracegramM2M3Net,
    flow_embs: torch.Tensor,
    device: torch.device,
    flow_ctx: Optional[torch.Tensor] = None,
) -> Tuple[int, np.ndarray, float]:
    """Run M2+M3 inference on a single trace and return (pred_label, flow_attention_scores, latency_ms)."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    mid, scores = model.aggregate_trace(flow_embs, flow_ctx)
    logits = model.classify_batch(mid)
    pred = int(logits.argmax(dim=1).item())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return pred, scores.cpu().numpy(), elapsed_ms


def compute_attribution_recall(
    kept_flows: List[FlowRecord],
    attn_scores: np.ndarray,
    total_malicious_in_trace: int,
    top_frac: float = 0.30,
) -> float:
    """Compute fraction of ground-truth malicious flows covered by the top-alpha% attended flows."""
    if total_malicious_in_trace <= 0 or len(kept_flows) == 0:
        return float("nan")
    k_top = max(1, int(np.ceil(len(kept_flows) * top_frac)))
    top_idx = np.argsort(-attn_scores)[:k_top]
    found_mal = sum(kept_flows[i].is_malicious_flow for i in top_idx)
    return found_mal / total_malicious_in_trace
