"""Low-latency UDP motor command sender and ESP32-CAM auto-discovery."""

from __future__ import annotations

import socket
import time
from typing import Optional, Tuple
from urllib.parse import urlparse


def get_local_lan_ip() -> str:
    """Return this machine's primary LAN IP (best-effort) so teammates can open the web HUD."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.168.4.1", 80))
        return sock.getsockname()[0]
    except OSError:
        try:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"
    finally:
        sock.close()


def extract_host_from_source(source: str) -> Optional[str]:
    """If source is an HTTP/RTSP URL, return its hostname/IP; otherwise None."""
    s = (source or "").strip()
    if s.startswith(("http://", "https://", "rtsp://")):
        parsed = urlparse(s)
        return parsed.hostname
    return None


def discover_esp32_robot(udp_port: int = 4210, timeout_s: float = 1.2) -> Optional[Tuple[str, int, int]]:
    """Auto-discover an ESP32-CAM robot on Hotspot (192.168.4.1), LAN broadcast, or mDNS.

    Returns (ip, stream_port, udp_port) if a robot responds, otherwise None.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.25)
        sock.bind(("", 0))

        probe = b"DISCOVER_ESP32_ROBOT"
        targets = [("255.255.255.255", udp_port), ("192.168.4.1", udp_port)]
        try:
            mdns_ip = socket.gethostbyname("esp32-robot.local")
            if mdns_ip:
                targets.append((mdns_ip, udp_port))
        except OSError:
            pass

        for target in targets:
            try:
                sock.sendto(probe, target)
            except OSError:
                pass

        deadline = time.perf_counter() + max(0.3, timeout_s)
        while time.perf_counter() < deadline:
            try:
                data, addr = sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                break

            text = data.decode("ascii", errors="ignore").strip()
            if text.startswith("ESP32_ROBOT:"):
                parts = text.split(":")
                ip = parts[1] if len(parts) > 1 and parts[1] else addr[0]
                stream_port = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 81
                motor_port = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else udp_port
                return ip, stream_port, motor_port
        return None
    finally:
        sock.close()


class UdpMotorClient:
    """Sends compact ASCII packets '<ACTION>:<left_pwm>,<right_pwm>\n' over UDP."""

    def __init__(self, esp_ip: str = "192.168.4.1", port: int = 4210, dry_run: bool = False) -> None:
        self.esp_ip = esp_ip
        self.port = int(port)
        self.dry_run = bool(dry_run)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.last_sent: tuple[int, int] = (0, 0)
        self.last_action: str = "STOP"
        self.last_payload: str = ""
        self.packets_sent: int = 0
        self.last_error: Optional[str] = None

    def set_target(self, esp_ip: str, port: Optional[int] = None) -> None:
        self.esp_ip = esp_ip.strip()
        if port is not None:
            self.port = int(port)

    def send(self, left_pwm: int, right_pwm: int, action: str = "") -> None:
        l_clamped = max(-255, min(255, int(left_pwm)))
        r_clamped = max(-255, min(255, int(right_pwm)))
        clean_action = (action or "").strip().upper().replace(":", "_")[:20]
        self.last_sent = (l_clamped, r_clamped)
        self.last_action = clean_action or ("STOP" if (l_clamped == 0 and r_clamped == 0) else "DRIVE")

        if clean_action:
            text = f"{clean_action}:{l_clamped},{r_clamped}"
        else:
            text = f"{l_clamped},{r_clamped}"
        self.last_payload = text

        if self.dry_run:
            return

        payload = (text + "\n").encode("ascii", errors="ignore")
        try:
            self._sock.sendto(payload, (self.esp_ip, self.port))
            self.packets_sent += 1
            self.last_error = None
        except OSError as exc:
            self.last_error = str(exc)

    def stop(self) -> None:
        self.send(0, 0, action="STOP")

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._sock.close()
