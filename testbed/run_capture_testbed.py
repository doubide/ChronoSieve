#!/usr/bin/env python3
"""Isolated Real-Traffic Capture & Multi-Profile 3-Stage Attack Testbed (WSL2 Linux NetNS).

Upgraded research-grade testbed featuring:
  - 100% air-gapped Linux Network Namespaces + virtual Ethernet bridge (zero external traffic)
  - 4 realistic benign traffic profiles (web_browse, api_sync, file_upload, mixed_office),
    including legitimate HTTPS bursts and legitimate POST uploads on shared ports (8080/8443)
    so single-flow port/size shortcuts cannot trivially cheat.
  - 3 realistic 3-stage cross-flow attack profiles (apt_stealth, botnet_beacon, exfil_burst),
    each executing Reconnaissance -> Encrypted/TCP C2 Beaconing -> Bulk Exfiltration while
    concurrent benign background traffic runs simultaneously (~65%-85% background noise).
  - Incremental resume support (skips already-captured valid traces when --resume is set).
  - Automatic per-trace, per-stage, and per-flow ground truth in `ground_truth.json`.
"""

import argparse
import http.server
import json
import os
import random
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request


VICTIM_IP = "10.99.0.10"
BENIGN_IP = "10.99.0.20"
ATTACKER_IP = "10.99.0.30"
BRIDGE = "br_tg99"
CAPTURE_IFACE = "veth_tg_v_br"
NAMESPACES = ("ns_tg_victim", "ns_tg_benign", "ns_tg_attacker")

BENIGN_PROFILES = ("web_browse", "api_sync", "file_upload", "mixed_office")
ATTACK_PROFILES = ("apt_stealth", "botnet_beacon", "exfil_burst")


def sh(cmd: str, check: bool = True):
    return subprocess.run(cmd, shell=True, check=check, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def cleanup_netns():
    for ns in NAMESPACES:
        sh(f"ip netns del {ns}", check=False)
    for veth in ("veth_tg_v_br", "veth_tg_b_br", "veth_tg_a_br"):
        sh(f"ip link del {veth}", check=False)
    sh(f"ip link set {BRIDGE} down", check=False)
    sh(f"ip link del {BRIDGE}", check=False)


def setup_netns():
    cleanup_netns()
    sh(f"ip link add name {BRIDGE} type bridge")
    sh(f"ip link set {BRIDGE} up")

    configs = [
        ("ns_tg_victim", "veth_tg_v", "veth_tg_v_br", f"{VICTIM_IP}/24"),
        ("ns_tg_benign", "veth_tg_b", "veth_tg_b_br", f"{BENIGN_IP}/24"),
        ("ns_tg_attacker", "veth_tg_a", "veth_tg_a_br", f"{ATTACKER_IP}/24"),
    ]
    for ns, v_in, v_br, cidr in configs:
        sh(f"ip netns add {ns}")
        sh(f"ip link add {v_in} type veth peer name {v_br}")
        sh(f"ip link set {v_in} netns {ns}")
        sh(f"ip link set {v_br} master {BRIDGE}")
        sh(f"ip link set {v_br} up")
        sh(f"ip link set {v_br} promisc on")
        sh(f"ip netns exec {ns} ip link set lo up")
        sh(f"ip netns exec {ns} ip addr add {cidr} dev {v_in}")
        sh(f"ip netns exec {ns} ip link set {v_in} up")


def generate_self_signed_cert(cert_dir: str):
    cert_file = os.path.join(cert_dir, "server.crt")
    key_file = os.path.join(cert_dir, "server.key")
    sh(
        f'openssl req -x509 -newkey rsa:2048 -keyout "{key_file}" -out "{cert_file}" '
        f'-days 1 -nodes -subj "/CN=victim.testbed.local"'
    )
    return cert_file, key_file


class RawPcapCapturer:
    """Zero-dependency AF_PACKET raw Ethernet sniffer writing standard libpcap files."""

    def __init__(self, iface: str, out_pcap: str):
        self.iface = iface
        self.out_pcap = out_pcap
        self._stop = threading.Event()
        self._thread = None
        self.pkt_count = 0

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        time.sleep(0.12)

    def _run(self):
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
        sock.bind((self.iface, 0))
        sock.settimeout(0.15)
        with open(self.out_pcap, "wb") as f:
            f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
            while not self._stop.is_set():
                try:
                    raw = sock.recv(65535)
                except socket.timeout:
                    continue
                except OSError:
                    break
                now = time.time()
                sec = int(now)
                usec = int((now - sec) * 1_000_000)
                length = len(raw)
                f.write(struct.pack("<IIII", sec, usec, length, length))
                f.write(raw)
                self.pkt_count += 1
        sock.close()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        return self.pkt_count


# ---------------------------------------------------------------------------
# Namespace service & workload roles
# ---------------------------------------------------------------------------

def run_victim_services(cert_file: str, key_file: str):
    """Victim runs HTTP (8080), HTTPS/TLS (8443), TCP banner (2222), alt-TCP (9090), UDP (5353)."""

    class QuietHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path.startswith("/beacon") or self.path.startswith("/sync"):
                body = b'{"status":"ok","interval":1,"nonce":' + str(random.randint(1000, 9999)).encode() + b"}"
            elif self.path.startswith("/download") or self.path.startswith("/exfil"):
                body = os.urandom(random.randint(8192, 24576))
            elif self.path.startswith("/asset"):
                body = b"A" * random.randint(2048, 12288)
            else:
                body = b"<html><body>Portal page " + (b"x" * random.randint(128, 1024)) + b"</body></html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            cl = int(self.headers.get("Content-Length", "0") or 0)
            if cl > 0:
                _ = self.rfile.read(cl)
            resp = b'{"ok":true,"bytes":' + str(cl).encode() + b"}"
            self.send_response(200)
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    http_srv = http.server.ThreadingHTTPServer((VICTIM_IP, 8080), QuietHandler)
    https_srv = http.server.ThreadingHTTPServer((VICTIM_IP, 8443), QuietHandler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=cert_file, keyfile=key_file)
    https_srv.socket = ctx.wrap_socket(https_srv.socket, server_side=True)

    def tcp_service_loop(port: int, banner: bytes):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((VICTIM_IP, port))
        s.listen(64)
        while True:
            try:
                conn, _ = s.accept()
                conn.sendall(banner)
                conn.settimeout(0.15)
                try:
                    data = conn.recv(4096)
                    if data:
                        conn.sendall(b"ACK:" + str(len(data)).encode() + b"\n")
                except Exception:
                    pass
                conn.close()
            except Exception:
                break

    def udp_query_loop():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind((VICTIM_IP, 5353))
        while True:
            try:
                data, addr = s.recvfrom(4096)
                s.sendto(b"DNS_OK:" + data[:48], addr)
            except Exception:
                break

    threading.Thread(target=http_srv.serve_forever, daemon=True).start()
    threading.Thread(target=https_srv.serve_forever, daemon=True).start()
    threading.Thread(target=tcp_service_loop, args=(2222, b"SSH-2.0-OpenSSH_8.9p1 Testbed\r\n"), daemon=True).start()
    threading.Thread(target=tcp_service_loop, args=(9090, b"APP-PROTO-1.0 READY\r\n"), daemon=True).start()
    threading.Thread(target=udp_query_loop, daemon=True).start()

    while True:
        time.sleep(1.0)


def run_benign_workload(duration: float, seed: int, profile: str):
    """Generates realistic multi-protocol benign traffic with diverse profiles."""
    rng = random.Random(seed)
    ssl_ctx = ssl._create_unverified_context()
    t_end = time.time() + duration

    weights_map = {
        "web_browse": ["http_page", "http_asset", "https_get", "udp_dns", "http_page", "https_get"],
        "api_sync": ["https_sync", "http_post_small", "https_get", "udp_dns", "tcp_app"],
        "file_upload": ["http_post_large", "https_get", "http_download", "udp_dns", "http_page"],
        "mixed_office": ["http_page", "http_asset", "https_get", "https_sync", "http_post_small", "http_post_large", "udp_dns", "tcp_ssh_ok", "closed_retry"],
    }
    choices = weights_map.get(profile, weights_map["mixed_office"])

    while time.time() < t_end:
        action = rng.choice(choices)
        try:
            if action == "http_page":
                with urllib.request.urlopen(f"http://{VICTIM_IP}:8080/page?id={rng.randint(1,999)}", timeout=1.5) as r:
                    _ = r.read()
            elif action == "http_asset":
                with urllib.request.urlopen(f"http://{VICTIM_IP}:8080/asset/{rng.randint(1,99)}.js", timeout=1.5) as r:
                    _ = r.read()
            elif action == "http_download":
                with urllib.request.urlopen(f"http://{VICTIM_IP}:8080/download?f={rng.randint(1,20)}", timeout=1.5) as r:
                    _ = r.read()
            elif action == "https_get":
                with urllib.request.urlopen(f"https://{VICTIM_IP}:8443/home?r={rng.randint(1,999)}", context=ssl_ctx, timeout=1.5) as r:
                    _ = r.read()
            elif action == "https_sync":
                with urllib.request.urlopen(f"https://{VICTIM_IP}:8443/sync?t={rng.randint(1,999)}", context=ssl_ctx, timeout=1.5) as r:
                    _ = r.read()
            elif action == "http_post_small":
                payload = ("k=v&msg=" + "a" * rng.randint(64, 1024)).encode()
                req = urllib.request.Request(f"http://{VICTIM_IP}:8080/api/update", data=payload, method="POST")
                with urllib.request.urlopen(req, timeout=1.5) as r:
                    _ = r.read()
            elif action == "http_post_large":
                # Legitimate larger upload so size alone cannot trivially distinguish exfil
                payload = ("upload=" + "u" * rng.randint(4096, 14000)).encode()
                req = urllib.request.Request(f"http://{VICTIM_IP}:8080/api/upload", data=payload, method="POST")
                with urllib.request.urlopen(req, timeout=1.5) as r:
                    _ = r.read()
            elif action == "udp_dns":
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.settimeout(0.5)
                s.sendto(f"Q:host{rng.randint(1,80)}.corp.local".encode(), (VICTIM_IP, 5353))
                try:
                    _ = s.recvfrom(1024)
                except Exception:
                    pass
                s.close()
            elif action == "tcp_app":
                s = socket.create_connection((VICTIM_IP, 9090), timeout=1.0)
                _ = s.recv(128)
                s.sendall(b"PING status\n")
                _ = s.recv(128)
                s.close()
            elif action == "tcp_ssh_ok":
                s = socket.create_connection((VICTIM_IP, 2222), timeout=1.0)
                _ = s.recv(128)
                s.sendall(b"SSH-2.0-Client\r\n")
                s.close()
            elif action == "closed_retry":
                # Occasional legitimate connection refused so single RST is not a trivial shortcut
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.15)
                try:
                    s.connect((VICTIM_IP, rng.choice([8081, 8888])))
                except Exception:
                    pass
                finally:
                    s.close()
        except Exception:
            pass
        time.sleep(rng.uniform(0.05, 0.22))


def run_attack_workload(seed: int, profile: str, log_file: str):
    """Executes one of 3 diverse 3-stage cross-flow attack chains (recon -> c2 -> exfil)."""
    rng = random.Random(seed)
    ssl_ctx = ssl._create_unverified_context()
    events = []

    # Random start offset so attack does not always start at t=0 (challenges fixed truncation!)
    time.sleep(rng.uniform(0.5, 1.8))

    # --- Stage 1: Reconnaissance ---
    t_recon_start = time.time()
    if profile == "apt_stealth":
        ports = rng.sample([22, 80, 443, 2222, 3306, 8080, 8443, 9090], 5)
        gap = (0.06, 0.14)
    elif profile == "botnet_beacon":
        ports = rng.sample([21, 22, 23, 80, 443, 2222, 3306, 5432, 6379, 8080, 8443, 9090], 8)
        gap = (0.02, 0.05)
    else:  # exfil_burst
        ports = rng.sample([22, 2222, 3306, 8080, 8443, 9090, 9200], 5)
        gap = (0.03, 0.08)

    for port in ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.12)
        try:
            s.connect((VICTIM_IP, port))
            sport = s.getsockname()[1]
            try:
                _ = s.recv(128)
            except Exception:
                pass
            events.append({"stage": "recon", "proto": 6, "sport": sport, "dport": port, "ts": time.time()})
        except Exception:
            try:
                sport = s.getsockname()[1]
                events.append({"stage": "recon", "proto": 6, "sport": sport, "dport": port, "ts": time.time()})
            except Exception:
                pass
        finally:
            s.close()
        time.sleep(rng.uniform(*gap))
    t_recon_end = time.time()

    time.sleep(rng.uniform(0.25, 0.55))

    # --- Stage 2: Command & Control (Beaconing) ---
    t_c2_start = time.time()
    n_beacons = 4 if profile == "apt_stealth" else (6 if profile == "botnet_beacon" else 3)
    for i in range(n_beacons):
        try:
            if profile == "botnet_beacon" and i % 2 == 1:
                raw_sock = socket.create_connection((VICTIM_IP, 9090), timeout=1.5)
                sport = raw_sock.getsockname()[1]
                _ = raw_sock.recv(128)
                raw_sock.sendall(f"C2_HEARTBEAT bot={seed} seq={i}\n".encode())
                _ = raw_sock.recv(128)
                raw_sock.close()
                events.append({"stage": "c2", "proto": 6, "sport": sport, "dport": 9090, "ts": time.time()})
            else:
                raw_sock = socket.create_connection((VICTIM_IP, 8443), timeout=1.5)
                sport = raw_sock.getsockname()[1]
                with ssl_ctx.wrap_socket(raw_sock, server_hostname="victim.testbed.local") as tls:
                    req = f"GET /beacon?id={i}&s={seed} HTTP/1.1\r\nHost: victim\r\nConnection: close\r\n\r\n"
                    tls.sendall(req.encode())
                    _ = tls.recv(1024)
                events.append({"stage": "c2", "proto": 6, "sport": sport, "dport": 8443, "ts": time.time()})
        except Exception:
            pass
        time.sleep(rng.uniform(0.18, 0.36))
    t_c2_end = time.time()

    time.sleep(rng.uniform(0.20, 0.45))

    # --- Stage 3: Data Exfiltration ---
    t_exfil_start = time.time()
    n_exfil = 2 if profile == "apt_stealth" else (3 if profile == "botnet_beacon" else 5)
    for i in range(n_exfil):
        try:
            use_tls = (profile == "apt_stealth") or (i % 2 == 1)
            port = 8443 if use_tls else 8080
            raw_sock = socket.create_connection((VICTIM_IP, port), timeout=2.0)
            sport = raw_sock.getsockname()[1]
            blob = ("EXFIL_" + "Z" * rng.randint(14000, 32000)).encode()
            hdr = (
                f"POST /exfil?part={i} HTTP/1.1\r\nHost: victim\r\n"
                f"Content-Length: {len(blob)}\r\nConnection: close\r\n\r\n"
            ).encode()
            if use_tls:
                with ssl_ctx.wrap_socket(raw_sock, server_hostname="victim.testbed.local") as tls:
                    tls.sendall(hdr + blob)
                    _ = tls.recv(512)
            else:
                raw_sock.sendall(hdr + blob)
                _ = raw_sock.recv(512)
                raw_sock.close()
            events.append({"stage": "exfil", "proto": 6, "sport": sport, "dport": port, "ts": time.time()})
        except Exception:
            pass
        time.sleep(rng.uniform(0.08, 0.20))
    t_exfil_end = time.time()

    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "attack_profile": profile,
                "stages": {
                    "recon": [t_recon_start, t_recon_end],
                    "c2": [t_c2_start, t_c2_end],
                    "exfil": [t_exfil_start, t_exfil_end],
                },
                "events": events,
            },
            f,
            indent=2,
        )


def orchestrate_capture(out_dir: str, num_benign: int, num_attack: int, trace_duration: float, resume: bool):
    os.makedirs(os.path.join(out_dir, "benign"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "attack"), exist_ok=True)
    gt_path = os.path.join(out_dir, "ground_truth.json")

    existing_map = {}
    if resume and os.path.exists(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            old_gt = json.load(f)
        for tr in old_gt.get("traces", []):
            pcap_full = os.path.join(out_dir, tr["pcap"])
            if os.path.exists(pcap_full) and os.path.getsize(pcap_full) > 512:
                existing_map[tr["trace_id"]] = tr
        print(f"[testbed] Resume enabled: found {len(existing_map)} existing valid traces.", flush=True)

    cert_dir = tempfile.mkdtemp(prefix="tg_cert_")
    victim_proc = None
    traces_out = []

    def save_gt():
        gt = {
            "topology": {
                "victim_ip": VICTIM_IP,
                "benign_ip": BENIGN_IP,
                "attacker_ip": ATTACKER_IP,
                "bridge": BRIDGE,
                "capture_iface": CAPTURE_IFACE,
            },
            "traces": traces_out,
        }
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=2)

    total_target = num_benign + num_attack
    t_all0 = time.time()
    done_count = 0

    try:
        print("[testbed] Setting up isolated Linux network namespaces & bridge...", flush=True)
        setup_netns()
        cert_file, key_file = generate_self_signed_cert(cert_dir)

        script_path = os.path.abspath(__file__)
        victim_proc = subprocess.Popen(
            ["ip", "netns", "exec", "ns_tg_victim", sys.executable, script_path, "--role", "victim", "--cert", cert_file, "--key", key_file],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.8)
        print("[testbed] Victim services active (HTTP/8080, HTTPS/8443, TCP/2222, TCP/9090, UDP/5353).", flush=True)

        # 1. Benign traces
        for i in range(num_benign):
            tid = f"benign_{i:03d}"
            profile = BENIGN_PROFILES[i % len(BENIGN_PROFILES)]
            if tid in existing_map:
                traces_out.append(existing_map[tid])
                done_count += 1
                continue
            pcap_rel = f"benign/{tid}.pcap"
            pcap_abs = os.path.join(out_dir, pcap_rel)
            cap = RawPcapCapturer(CAPTURE_IFACE, pcap_abs)
            cap.start()
            t0 = time.time()
            p_ben = subprocess.Popen(
                [
                    "ip", "netns", "exec", "ns_tg_benign", sys.executable, script_path,
                    "--role", "benign", "--duration", str(trace_duration), "--seed", str(10000 + i), "--profile", profile,
                ]
            )
            p_ben.wait()
            time.sleep(0.12)
            pkts = cap.stop()
            t1 = time.time()
            traces_out.append(
                {
                    "trace_id": tid,
                    "pcap": pcap_rel,
                    "label": 0,
                    "profile": profile,
                    "packets": pkts,
                    "duration_s": round(t1 - t0, 2),
                }
            )
            done_count += 1
            if done_count % 5 == 0 or done_count == total_target:
                save_gt()
            elapsed = time.time() - t_all0
            eta = (elapsed / max(done_count, 1)) * (total_target - done_count)
            print(
                f"  [{done_count:3d}/{total_target}] {tid} ({profile:12s}) | pkts={pkts:4d} | {t1-t0:.1f}s | ETA ~{eta/60:.1f} min",
                flush=True,
            )

        # 2. Mixed 3-stage attack traces
        for i in range(num_attack):
            tid = f"attack_{i:03d}"
            att_profile = ATTACK_PROFILES[i % len(ATTACK_PROFILES)]
            ben_profile = BENIGN_PROFILES[i % len(BENIGN_PROFILES)]
            if tid in existing_map:
                traces_out.append(existing_map[tid])
                done_count += 1
                continue
            pcap_rel = f"attack/{tid}.pcap"
            pcap_abs = os.path.join(out_dir, pcap_rel)
            ev_log = os.path.join(cert_dir, f"{tid}.json")
            cap = RawPcapCapturer(CAPTURE_IFACE, pcap_abs)
            cap.start()
            t0 = time.time()
            p_ben = subprocess.Popen(
                [
                    "ip", "netns", "exec", "ns_tg_benign", sys.executable, script_path,
                    "--role", "benign", "--duration", str(trace_duration + 1.2), "--seed", str(20000 + i), "--profile", ben_profile,
                ]
            )
            p_att = subprocess.Popen(
                [
                    "ip", "netns", "exec", "ns_tg_attacker", sys.executable, script_path,
                    "--role", "attacker", "--seed", str(30000 + i), "--profile", att_profile, "--event-log", ev_log,
                ]
            )
            p_att.wait()
            p_ben.wait()
            time.sleep(0.12)
            pkts = cap.stop()
            t1 = time.time()

            att_meta = {}
            if os.path.exists(ev_log):
                with open(ev_log, "r", encoding="utf-8") as f:
                    att_meta = json.load(f)
            traces_out.append(
                {
                    "trace_id": tid,
                    "pcap": pcap_rel,
                    "label": 1,
                    "profile": att_profile,
                    "bg_profile": ben_profile,
                    "packets": pkts,
                    "duration_s": round(t1 - t0, 2),
                    "attack_stages": att_meta.get("stages", {}),
                    "attack_events": att_meta.get("events", []),
                }
            )
            done_count += 1
            if done_count % 5 == 0 or done_count == total_target:
                save_gt()
            elapsed = time.time() - t_all0
            eta = (elapsed / max(done_count, 1)) * (total_target - done_count)
            print(
                f"  [{done_count:3d}/{total_target}] {tid} ({att_profile:13s} + {ben_profile:12s}) | "
                f"pkts={pkts:4d} | att_flows={len(att_meta.get('events', [])):2d} | {t1-t0:.1f}s | ETA ~{eta/60:.1f} min",
                flush=True,
            )

        save_gt()
        print(f"[testbed] Capture complete! Total {len(traces_out)} traces saved to {out_dir}", flush=True)
    finally:
        if victim_proc is not None:
            victim_proc.terminate()
            try:
                victim_proc.wait(timeout=2)
            except Exception:
                victim_proc.kill()
        cleanup_netns()
        shutil.rmtree(cert_dir, ignore_errors=True)
        print("[testbed] Cleaned up all isolated network namespaces & bridge.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Isolated Linux NetNS Real-Traffic Capture Platform")
    parser.add_argument("--role", choices=["orchestrator", "victim", "benign", "attacker"], default="orchestrator")
    parser.add_argument("--out-dir", type=str, default="data/self_captured_full")
    parser.add_argument("--num-benign", type=int, default=60)
    parser.add_argument("--num-attack", type=int, default=60)
    parser.add_argument("--duration", type=float, default=3.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default="mixed_office")
    parser.add_argument("--cert", type=str, default="")
    parser.add_argument("--key", type=str, default="")
    parser.add_argument("--event-log", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.role == "victim":
        run_victim_services(args.cert, args.key)
    elif args.role == "benign":
        run_benign_workload(args.duration, args.seed, args.profile)
    elif args.role == "attacker":
        run_attack_workload(args.seed, args.profile, args.event_log)
    else:
        orchestrate_capture(args.out_dir, args.num_benign, args.num_attack, args.duration, args.resume)


if __name__ == "__main__":
    main()
