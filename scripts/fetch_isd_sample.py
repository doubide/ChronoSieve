"""Fetch a small subset of real ISD (ETF IoT Botnet) pcapng files from Mendeley via HTTP Range requests.

Uses single-request range fetches for compressed entries (and prefix streaming for huge benign files),
keeping total download size to only a few megabytes instead of 2.87 GB.
"""

import io
import os
import struct
import urllib.request
import zipfile
import zlib

ISD_ARCHIVES = {
    "benign": {
        "url": "https://data.mendeley.com/public-files/datasets/nbs66kvx6n/files/1dc18c4e-0daf-41ae-97b0-07efca186995/file_downloaded",
        "size": 2372084608,
    },
    "malware": {
        "url": "https://data.mendeley.com/public-files/datasets/nbs66kvx6n/files/cf1847cb-35f6-46d2-92ec-5855c060ced1/file_downloaded",
        "size": 496556332,
    },
}


def http_range_get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


class TailRangeFile(io.RawIOBase):
    """Caches the tail of a remote ZIP so zipfile reads the Central Directory in 1-2 requests."""

    def __init__(self, url: str, size: int, tail_bytes: int = 262144):
        self.url = url
        self.size = size
        self.pos = 0
        self.tail_start = max(0, size - tail_bytes)
        self.tail_data = http_range_get(url, self.tail_start, size - 1)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = self.size if (n is None or n < 0) else min(self.pos + n, self.size)
        if self.pos >= self.tail_start:
            s = self.pos - self.tail_start
            e = end - self.tail_start
            self.pos = end
            return self.tail_data[s:e]
        data = http_range_get(self.url, self.pos, end - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def extract_zip_entry(url: str, info: zipfile.ZipInfo, max_compressed_bytes: int | None = None) -> bytes:
    """Fetch a single ZIP entry's local header + compressed payload in 1 HTTP Range request."""
    comp_len = info.compress_size
    if max_compressed_bytes is not None:
        comp_len = min(comp_len, max_compressed_bytes)
    # Local file header is 30 bytes + filename + extra (generous 2048-byte margin)
    fetch_len = 2048 + comp_len
    raw = http_range_get(url, info.header_offset, info.header_offset + fetch_len - 1)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid local header signature for {info.filename}")
    fname_len, extra_len = struct.unpack("<HH", raw[26:30])
    data_start = 30 + fname_len + extra_len
    payload = raw[data_start : data_start + comp_len]
    if info.compress_type == zipfile.ZIP_STORED:
        return payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        decomp = zlib.decompressobj(-zlib.MAX_WBITS)
        return decomp.decompress(payload)
    else:
        raise ValueError(f"Unsupported compress_type={info.compress_type}")


def truncate_pcapng_to_complete_blocks(data: bytes) -> bytes:
    """Keep only complete PCAPNG blocks so Scapy reads the prefix cleanly without errors."""
    pos = 0
    n = len(data)
    while pos + 8 <= n:
        _block_type, block_len = struct.unpack("<II", data[pos : pos + 8])
        if block_len < 12 or pos + block_len > n:
            break
        pos += block_len
    return data[:pos]


def fetch_subset(out_root: str = "data/isd_sample"):
    for label, cfg in ISD_ARCHIVES.items():
        out_dir = os.path.join(out_root, label)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== Inspecting remote {label}.zip ({cfg['size'] / 1e6:.1f} MB) ===", flush=True)
        remote = TailRangeFile(cfg["url"], cfg["size"])
        with zipfile.ZipFile(remote, "r") as zf:
            infos = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and info.filename.lower().endswith((".pcap", ".pcapng"))
            ]
            infos.sort(key=lambda i: i.compress_size)
            print(f"Total capture files: {len(infos)}", flush=True)
            for info in infos[:10]:
                print(
                    f"  candidate: {info.filename} "
                    f"(comp={info.compress_size/1024:.1f} KB, uncomp={info.file_size/1024:.1f} KB)",
                    flush=True,
                )

            if label == "malware":
                # Pick 6 diverse small-to-medium complete malware captures (50 KB .. 2 MB)
                chosen = [i for i in infos if 50_000 <= i.compress_size <= 2_000_000][:6]
                if not chosen:
                    chosen = infos[:6]
                for info in chosen:
                    dst = os.path.join(out_dir, os.path.basename(info.filename))
                    print(f"  -> downloading full {os.path.basename(info.filename)} ({info.compress_size/1024:.1f} KB)...", flush=True)
                    raw = extract_zip_entry(cfg["url"], info)
                    with open(dst, "wb") as f:
                        f.write(raw)
                    print(f"     saved {len(raw)/1024:.1f} KB", flush=True)
            else:
                # Benign files may be large; grab up to 3 files, capping each download at 2 MB compressed
                chosen = infos[:3]
                for info in chosen:
                    base = os.path.basename(info.filename)
                    dst = os.path.join(out_dir, base)
                    cap = None if info.compress_size <= 3_000_000 else 1_500_000
                    tag = "full" if cap is None else "prefix 1.5MB comp"
                    print(f"  -> downloading {base} ({tag})...", flush=True)
                    raw = extract_zip_entry(cfg["url"], info, max_compressed_bytes=cap)
                    if cap is not None and base.lower().endswith(".pcapng"):
                        raw = truncate_pcapng_to_complete_blocks(raw)
                    with open(dst, "wb") as f:
                        f.write(raw)
                    print(f"     saved {len(raw)/1024:.1f} KB (valid pcapng blocks)", flush=True)


if __name__ == "__main__":
    fetch_subset()
