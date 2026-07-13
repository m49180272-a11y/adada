from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

# =========================
# CONFIG
# =========================

ADB_EXEC = "adb"
ADB_SERIAL: Optional[str] = None

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".adb_screenrecord")
CACHE_FILE = os.path.join(CACHE_DIR, "last_wifi_target.json")

PREFERRED_WIFI_IP = "192.168.100.6"
PREFERRED_WIFI_PREFIX = "192.168.100."
WIRELESS_SCAN_PORT_START = 37000
WIRELESS_SCAN_PORT_END = 65535
WIRELESS_SCAN_WORKERS = 256
WIRELESS_SCAN_TIMEOUT = 0.05

# Fast loop
SWIPE_DURATION_MS = 2000
SWIPE_MIN_START_INTERVAL_SEC = 0.50
MIN_LOOP_DELAY_SEC = 0.0
NO_PLAYER_DELAY_SEC = 0.03

JOYSTICK_CENTER = (240, 761)
SWIPE_DISTANCE_PX = 140
PLAYER_MIN_CONF = 0.18
BUSH_HOLD_RADIUS_PX = 92.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMGSZ = 768
CONF = 0.25
IOU_NMS = 0.50
SMOKE_OVERLAP = 0.12
HEURISTIC_BOOST = 0.04
USE_HEURISTIC_PRIOR = True

DETECTOR_WEIGHTS = [
    r"D:\yolov5\save\lesson1_obstacle\weights\best.pt",
    r"D:\yolov5\save\lesson2_mixed\weights\best.pt",
    r"D:\yolov5\save\lesson3_seg\weights\best.pt",
    r"D:\yolov5\save\lesson4_cans\weights\best.pt",
    r"D:\yolov5\save\lesson5_agents\weights\best.pt",
]

BEHAVIOR_CKPTS = [
    Path(r"D:\yolov5\lessson3\behavior_train_v9\final_all.pt"),
    Path(r"D:\yolov5\lessson3\behavior_train_v9\best_split.pt"),
    Path(r"D:\yolov5\lessson4\behavior_train_v10\final_all.pt"),
    Path(r"D:\yolov5\lessson4\behavior_train_v10\best_split.pt"),
]

ROOTS = [
    "self_player",
    "enemy_player",
    "smoke",
    "bush",
    "water",
    "obstacle",
    "breakable_obstacle",
    "breakable_can",
    "unbreakable_can",
    "map_edge",
    "obstacle_in_smoke",
    "bush_in_smoke",
    "water_in_smoke",
    "uncollected_can",
    "collected_can",
    "far_impassable",
]

CANONICAL_ACTIONS = [
    "up",
    "up_right",
    "right",
    "down_right",
    "down",
    "down_left",
    "left",
    "up_left",
    "hold_position",
]

DEFAULT_BEHAVIOR_LABELS_9 = [
    "up",
    "up_right",
    "right",
    "down_right",
    "down",
    "down_left",
    "left",
    "up_left",
    "hold_position",
]

DEFAULT_BEHAVIOR_LABELS_10 = [
    "down",
    "down_left",
    "down_right",
    "hold_position",
    "left",
    "none",
    "right",
    "up",
    "up_left",
    "up_right",
]

IMPASSABLE_CLASSES = {"obstacle", "breakable_obstacle", "obstacle_in_smoke", "water", "water_in_smoke"}
BUSH_CLASSES = {"bush", "bush_in_smoke"}

LABEL_ALIASES = {
    "player": "self_player",
    "self player": "self_player",
    "my_player": "self_player",
    "main_player": "self_player",
    "enemy": "enemy_player",
    "opponent": "enemy_player",
    "enemy player": "enemy_player",
    "enemies": "enemy_player",
    "bushes": "bush",
    "map edge": "map_edge",
    "map_edge": "map_edge",
    "water in smoke": "water_in_smoke",
    "bush in smoke": "bush_in_smoke",
    "obstacle in smoke": "obstacle_in_smoke",
    "breakable obstacle": "breakable_obstacle",
    "breakable can": "breakable_can",
    "unbreakable can": "unbreakable_can",
    "hold": "hold_position",
    "idle": "hold_position",
    "stay": "hold_position",
    "none": "hold_position",
}

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-я0-9_]+", re.UNICODE)
PNG_SIG = b"\x89PNG\r\n\x1a\n"

ACTION_VECTORS = {
    "up": np.array([0.0, -1.0], dtype=np.float32),
    "up_right": np.array([1.0, -1.0], dtype=np.float32),
    "right": np.array([1.0, 0.0], dtype=np.float32),
    "down_right": np.array([1.0, 1.0], dtype=np.float32),
    "down": np.array([0.0, 1.0], dtype=np.float32),
    "down_left": np.array([-1.0, 1.0], dtype=np.float32),
    "left": np.array([-1.0, 0.0], dtype=np.float32),
    "up_left": np.array([-1.0, -1.0], dtype=np.float32),
    "hold_position": np.array([0.0, 0.0], dtype=np.float32),
}

SIDE_ESCAPE_ACTION = {
    "left": "right",
    "right": "left",
    "top": "down",
    "bottom": "up",
    "top_left": "down_right",
    "top_right": "down_left",
    "bottom_left": "up_right",
    "bottom_right": "up_left",
    "center": "hold_position",
}

SIDE_ESCAPE_ACTIONS = {
    "left": ["right", "up_right", "down_right"],
    "right": ["left", "up_left", "down_left"],
    "top": ["down", "down_left", "down_right"],
    "bottom": ["up", "up_left", "up_right"],
    "top_left": ["down_right", "down", "right"],
    "top_right": ["down_left", "down", "left"],
    "bottom_left": ["up_right", "up", "right"],
    "bottom_right": ["up_left", "up", "left"],
    "center": ["hold_position"],
}

LAST_SWIPE_START_TS = 0.0

# =========================
# BASIC UTILS
# =========================

def tok(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def stable_hash_int(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def json_load(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_json_if_exists(path: Path) -> Optional[dict]:
    return json_load(path) if path.exists() else None


def canonical_label(label: Any) -> str:
    s = str(label or "").strip().lower().replace("-", "_").replace(" ", "_")
    s = LABEL_ALIASES.get(s, s)
    s = re.sub(r"[_\-\s]*\d+$", "", s)
    return s


def normalize_label(raw_name: Any) -> Optional[str]:
    s = canonical_label(raw_name)
    return s if s else None


def normalize_action_name(raw_name: Any) -> str:
    return canonical_label(raw_name) or "hold_position"


def box_center(box: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def bbox_iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


def greedy_nms(dets: List[dict], iou_thresh: float = 0.5) -> List[dict]:
    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
    keep: List[dict] = []
    for det in dets:
        same_cls = [k for k in keep if k["cls"] == det["cls"]]
        if all(bbox_iou(det["box"], k["box"]) < iou_thresh for k in same_cls):
            keep.append(det)
    return keep


def normalize_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return np.array([0.0, 0.0], dtype=np.float32)
    return v / n


def point_in_box(px: float, py: float, box: List[float], pad: float = 0.0) -> bool:
    x1, y1, x2, y2 = box
    return (x1 - pad) <= px <= (x2 + pad) and (y1 - pad) <= py <= (y2 + pad)


def has_enemy_or_smoke(scene: Dict[str, Any]) -> bool:
    return bool(scene.get("nearest_enemy")) or bool(scene.get("nearest_smoke"))


def player_in_bush(scene: Dict[str, Any], player_xy: Tuple[float, float]) -> bool:
    px, py = player_xy
    for bush in scene.get("bushes", []):
        box = bush.get("box")
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            if point_in_box(px, py, [float(v) for v in box[:4]], pad=22.0):
                return True

    nearest_bush = scene.get("nearest_bush", [])
    if nearest_bush:
        d = min(float(b.get("distance", 9999.0)) for b in nearest_bush)
        if d <= BUSH_HOLD_RADIUS_PX:
            return True
    return False


def nearest_point_from_items(items: List[dict]) -> Optional[Tuple[float, float]]:
    if not items:
        return None
    best = min(items, key=lambda x: float(x.get("distance", 9999.0)))
    c = best.get("center")
    if isinstance(c, (list, tuple)) and len(c) >= 2:
        return safe_float(c[0]), safe_float(c[1])
    b = best.get("box")
    if isinstance(b, (list, tuple)) and len(b) >= 4:
        return box_center([safe_float(v) for v in b[:4]])
    return None


def side_from_xy(px: float, py: float, ox: float, oy: float) -> str:
    dx, dy = ox - px, oy - py
    h = "left" if dx < -20 else "right" if dx > 20 else ""
    v = "top" if dy < -20 else "bottom" if dy > 20 else ""
    return f"{v}_{h}" if (v and h) else (h or v or "center")


def side_from_player(player_xy: Tuple[float, float], obj_xy_: Tuple[float, float]) -> str:
    return side_from_xy(player_xy[0], player_xy[1], obj_xy_[0], obj_xy_[1])

# =========================
# ADB + WIFI CONNECT
# =========================

def ensure_cache_dir() -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
    except Exception:
        pass


def save_json(path: str, data: Dict[str, Any]) -> None:
    ensure_cache_dir()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_last_wifi_target() -> Optional[str]:
    data = load_json_if_exists(Path(CACHE_FILE))
    if not isinstance(data, dict):
        return None
    serial = data.get("serial")
    if isinstance(serial, str) and serial.strip():
        return serial.strip()
    return None


def save_last_wifi_target(serial: str, note: str = "") -> None:
    try:
        save_json(
            CACHE_FILE,
            {
                "serial": serial,
                "note": note,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
    except Exception:
        pass


def find_adb(explicit: Optional[str]) -> Optional[str]:
    cand: List[str] = []
    if explicit:
        cand.append(explicit)
    which = shutil.which("adb")
    if which:
        cand.append(which)
    cand += [
        os.path.join(os.getcwd(), "adb.exe"),
        r"C:\platform-tools\platform-tools\adb.exe",
        r"C:\platform-tools\adb.exe",
        r"C:\Program Files\Android\platform-tools\adb.exe",
        os.path.join(os.environ.get("USERPROFILE", ""), r"AppData\Local\Android\Sdk\platform-tools\adb.exe"),
    ]
    seen = set()
    for c in cand:
        if not c:
            continue
        cn = os.path.normpath(c)
        if cn in seen:
            continue
        seen.add(cn)
        if os.path.isfile(cn):
            return cn
    return None


def run_cmd_text(cmd, timeout: Optional[float] = None) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        return p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        return None, None, None
    except FileNotFoundError:
        return None, f"FileNotFoundError: {cmd[0]}", None
    except PermissionError:
        return None, f"PermissionError: {cmd[0]}", None


def run_cmd_bytes(cmd, timeout: Optional[float] = None) -> Tuple[Optional[bytes], Optional[bytes], Optional[int]]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        return None, None, None
    except FileNotFoundError:
        return None, f"FileNotFoundError: {cmd[0]}".encode(), None
    except PermissionError:
        return None, f"PermissionError: {cmd[0]}".encode(), None


def adb_run_text(adb_path: str, args, timeout: Optional[float] = None):
    return run_cmd_text([adb_path] + list(args), timeout=timeout)


def adb_run_bytes(adb_path: str, args, timeout: Optional[float] = None):
    return run_cmd_bytes([adb_path] + list(args), timeout=timeout)


def test_adb(adb_path: str, debug: bool = False) -> bool:
    out, err, rc = run_cmd_text([adb_path, "version"], timeout=5.0)
    if debug:
        print("DEBUG: adb version stdout:", out)
        if err:
            print("DEBUG: adb version stderr:", err)
        print("DEBUG: adb version rc:", rc)
    return rc == 0 and bool(out)


def refresh_adb(adb_path: str) -> None:
    try:
        adb_run_text(adb_path, ["start-server"], timeout=5.0)
    except Exception:
        pass
    try:
        adb_run_text(adb_path, ["reconnect"], timeout=5.0)
    except Exception:
        pass


def list_devices(adb_path: str, debug: bool = False):
    out, err, rc = adb_run_text(adb_path, ["devices", "-l"], timeout=5.0)
    if debug:
        print("DEBUG: adb devices -l stdout:\n", out)
        if err:
            print("DEBUG: adb devices -l stderr:\n", err)
    if not out:
        return []
    lines = [l.strip() for l in out.splitlines() if l.strip() and not l.startswith("List of devices")]
    res = []
    for l in lines:
        parts = l.split()
        if len(parts) >= 2:
            serial = parts[0]
            state = parts[1]
            res.append((serial, state, l))
        else:
            res.append((l, "unknown", l))
    return res


def try_adb_connect(adb_path: str, addr: str, timeout: float = 8.0) -> bool:
    out, err, rc = adb_run_text(adb_path, ["connect", addr], timeout=timeout)
    text = " ".join([out or "", err or ""]).lower()
    if out:
        print("adb connect:", out.strip())
    if err and err.strip():
        print("adb connect stderr:", err.strip())
    return ("connected to" in text) or ("already connected to" in text) or ("successfully connected" in text)


def resolve_hostname_to_ip(host: str) -> Optional[str]:
    try:
        return socket.gethostbyname(host)
    except Exception:
        return None


def probe_tcp_port(host: str, port: int, timeout: float = WIRELESS_SCAN_TIMEOUT) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    except Exception:
        return False
    finally:
        try:
            s.close()
        except Exception:
            pass


def scan_host_for_open_ports(host: str, ports: Iterable[int], timeout: float = WIRELESS_SCAN_TIMEOUT, workers: int = WIRELESS_SCAN_WORKERS) -> List[int]:
    open_ports: List[int] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(probe_tcp_port, host, p, timeout): p for p in ports}
        for fut in as_completed(fut_map):
            p = fut_map[fut]
            try:
                if fut.result():
                    open_ports.append(p)
            except Exception:
                pass
    open_ports.sort()
    return open_ports


def discover_adb_mdns_targets(adb_path: str, debug: bool = False) -> List[str]:
    out, err, rc = adb_run_text(adb_path, ["mdns", "services"], timeout=12.0)
    if debug:
        print("DEBUG: adb mdns services stdout:\n", out)
        if err:
            print("DEBUG: adb mdns services stderr:\n", err)
    if not out:
        return []

    targets: List[str] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.search(r"((?:\d{1,3}\.){3}\d{1,3}):(\d{2,5})", line)
        if m:
            addr = f"{m.group(1)}:{int(m.group(2))}"
            if addr not in targets:
                targets.append(addr)
            continue
        m = re.search(r"([A-Za-z0-9_.\-]+)\s+(\d{2,5})$", line)
        if m:
            host, port = m.group(1), int(m.group(2))
            addr = f"{host}:{port}"
            if addr not in targets:
                targets.append(addr)

    def _sort_key(addr: str):
        host = addr.split(":", 1)[0]
        return (
            0 if host == PREFERRED_WIFI_IP else 1,
            0 if host.startswith(PREFERRED_WIFI_PREFIX) else 1,
            addr,
        )

    targets.sort(key=_sort_key)
    return targets


def get_device_ip_from_usb(adb_path: str, serial: str) -> Optional[str]:
    cmds = [
        ["-s", serial, "shell", "ip", "route"],
        ["-s", serial, "shell", "ip", "addr", "show", "wlan0"],
        ["-s", serial, "shell", "ifconfig", "wlan0"],
    ]
    for cmd in cmds:
        out, _, _ = adb_run_text(adb_path, cmd, timeout=4.0)
        if not out:
            continue
        m = re.search(r"src\s+((?:\d{1,3}\.){3}\d{1,3})", out)
        if m:
            return m.group(1)
        m = re.search(r"inet\s+((?:\d{1,3}\.){3}\d{1,3})", out)
        if m and m.group(1) != "127.0.0.1":
            return m.group(1)
        m = re.search(r"((?:\d{1,3}\.){3}\d{1,3})", out)
        if m:
            ip = m.group(1)
            if not ip.startswith("127."):
                return ip
    return None


def enable_legacy_tcpip(adb_path: str, usb_serial: str, debug: bool = False) -> Optional[str]:
    print("Пробую legacy adb tcpip 5555 через USB...")
    out, err, rc = adb_run_text(adb_path, ["-s", usb_serial, "tcpip", "5555"], timeout=10.0)
    if debug:
        if out:
            print("DEBUG tcpip stdout:", out.strip())
        if err:
            print("DEBUG tcpip stderr:", err.strip())
        print("DEBUG tcpip rc:", rc)
    if rc not in (0, None):
        return None

    ip = get_device_ip_from_usb(adb_path, usb_serial)
    if not ip:
        print("Не смог определить IP телефона после adb tcpip 5555.")
        return None

    addr = f"{ip}:5555"
    print("Определён IP телефона:", ip)
    print("Пробую adb connect:", addr)
    if try_adb_connect(adb_path, addr):
        save_last_wifi_target(addr, note="legacy tcpip 5555")
        return addr
    return None


def scan_preferred_ip_for_adb_ports(adb_path: str, preferred_ip: str = PREFERRED_WIFI_IP, debug: bool = False) -> Optional[str]:
    print(f"Пробую найти Wi-Fi ADB на {preferred_ip}...")

    if probe_tcp_port(preferred_ip, 5555, timeout=0.15):
        addr = f"{preferred_ip}:5555"
        print("Порт 5555 открыт, пробую подключиться:", addr)
        if try_adb_connect(adb_path, addr):
            save_last_wifi_target(addr, note="preferred ip :5555")
            return addr

    print(f"Сканирую {preferred_ip} по портам {WIRELESS_SCAN_PORT_START}-{WIRELESS_SCAN_PORT_END}...")
    ports = range(WIRELESS_SCAN_PORT_START, WIRELESS_SCAN_PORT_END + 1)
    open_ports = scan_host_for_open_ports(preferred_ip, ports, timeout=WIRELESS_SCAN_TIMEOUT, workers=WIRELESS_SCAN_WORKERS)
    if debug:
        print("DEBUG: открытые порты:", open_ports)
    if not open_ports:
        print("Открытых портов не найдено.")
        return None

    for port in open_ports:
        addr = f"{preferred_ip}:{port}"
        print("Пробую adb connect:", addr)
        if try_adb_connect(adb_path, addr):
            save_last_wifi_target(addr, note="preferred ip scan")
            return addr
    return None


def get_local_ip() -> Optional[str]:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return None
    finally:
        try:
            s.close()
        except Exception:
            pass


def try_wireless_connect_auto(adb_path: str, debug: bool = False) -> Optional[str]:
    print("\n--- Попытка автоматического подключения по Wi-Fi ---")
    devs = list_devices(adb_path, debug=debug)

    for s, state, _ in devs:
        if ":" in s and state == "device":
            print("Найдено уже подключенное по TCP устройство:", s)
            save_last_wifi_target(s, note="already connected")
            return s

    remembered = load_last_wifi_target()
    if remembered:
        print("Пробую сохранённый адрес:", remembered)
        if try_adb_connect(adb_path, remembered):
            time.sleep(0.8)
            devs2 = list_devices(adb_path, debug=debug)
            for s2, st2, _ in devs2:
                if s2 == remembered and st2 == "device":
                    print("Успешно подключено к сохранённому адресу:", s2)
                    return s2
            return remembered

    mdns_targets = discover_adb_mdns_targets(adb_path, debug=debug)
    if mdns_targets:
        for target in mdns_targets:
            host, port_s = target.rsplit(":", 1)
            port = int(port_s)
            resolved_ip = resolve_hostname_to_ip(host)
            candidates = []
            if resolved_ip:
                candidates.append(f"{resolved_ip}:{port}")
            candidates.append(target)
            candidates = sorted(
                list(dict.fromkeys(candidates)),
                key=lambda x: (
                    0 if x.split(":", 1)[0] == PREFERRED_WIFI_IP else 1,
                    0 if x.split(":", 1)[0].startswith(PREFERRED_WIFI_PREFIX) else 1,
                    x,
                ),
            )
            for addr in candidates:
                print("Пробую подключиться к:", addr)
                if try_adb_connect(adb_path, addr):
                    save_last_wifi_target(addr, note="mdns")
                    return addr

    usb_devs = [d for d in devs if d[1] == "device" and ":" not in d[0]]
    if usb_devs:
        found = enable_legacy_tcpip(adb_path, usb_devs[0][0], debug=debug)
        if found:
            return found

    found = scan_preferred_ip_for_adb_ports(adb_path, preferred_ip=PREFERRED_WIFI_IP, debug=debug)
    if found:
        return found

    local_ip = get_local_ip()
    if local_ip:
        print("Локальный IP хоста:", local_ip)

    print("\nНе удалось подключиться автоматически.\n")
    return None


def resolve_adb_serial(adb_path: str, debug: bool = False) -> Optional[str]:
    if ADB_SERIAL:
        out, _, rc = adb_run_text(adb_path, ["-s", ADB_SERIAL, "get-state"], timeout=4.0)
        if rc == 0 and out and "device" in out.lower():
            return ADB_SERIAL
    serial = try_wireless_connect_auto(adb_path, debug=debug)
    if serial:
        return serial
    devs = list_devices(adb_path, debug=debug)
    for s, state, _ in devs:
        if state == "device":
            return s
    return None


def device_alive(adb_path: str, serial: Optional[str]) -> bool:
    if not serial:
        return False
    out, _, rc = adb_run_text(adb_path, ["-s", serial, "get-state"], timeout=4.0)
    return rc == 0 and bool(out) and "device" in out.lower()

# =========================
# SCREEN CAPTURE / SWIPE
# =========================

def decode_png_bytes(data: bytes) -> Optional[np.ndarray]:
    if not data:
        return None
    idx = data.find(PNG_SIG)
    if idx >= 0:
        data = data[idx:]
    if not data.startswith(PNG_SIG):
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def capture_phone_screen(adb_path: str, serial: str) -> np.ndarray:
    out, _, _ = adb_run_bytes(adb_path, ["-s", serial, "exec-out", "screencap", "-p"], timeout=10.0)
    if out:
        img = decode_png_bytes(out)
        if img is not None:
            return img

    remote_tmp = "/sdcard/__tmp_screen_capture.png"
    try:
        adb_run_text(adb_path, ["-s", serial, "shell", "screencap", "-p", remote_tmp], timeout=10.0)
        out2, _, _ = adb_run_bytes(adb_path, ["-s", serial, "exec-out", "cat", remote_tmp], timeout=10.0)
        if out2:
            img2 = decode_png_bytes(out2)
            if img2 is not None:
                return img2
    finally:
        try:
            adb_run_text(adb_path, ["-s", serial, "shell", "rm", "-f", remote_tmp], timeout=5.0)
        except Exception:
            pass

    raise RuntimeError("Не удалось получить скриншот с телефона.")


def perform_swipe(adb_path: str, serial: str, action: str) -> bool:
    global LAST_SWIPE_START_TS

    if action == "hold_position":
        return False

    now = time.perf_counter()
    if now - LAST_SWIPE_START_TS < SWIPE_MIN_START_INTERVAL_SEC:
        return False

    cx, cy = JOYSTICK_CENTER
    step = float(SWIPE_DISTANCE_PX)
    diag = step / math.sqrt(2.0)

    offsets = {
        "up": (0.0, -step),
        "down": (0.0, step),
        "left": (-step, 0.0),
        "right": (step, 0.0),
        "up_left": (-diag, -diag),
        "up_right": (diag, -diag),
        "down_left": (-diag, diag),
        "down_right": (diag, diag),
    }

    dx, dy = offsets.get(action, (0.0, 0.0))
    x2 = int(round(cx + dx))
    y2 = int(round(cy + dy))

    cmd = [
        adb_path,
        "-s",
        serial,
        "shell",
        "input",
        "swipe",
        str(cx),
        str(cy),
        str(x2),
        str(y2),
        str(SWIPE_DURATION_MS),
    ]

    kwargs = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    subprocess.Popen(cmd, **kwargs)
    LAST_SWIPE_START_TS = now
    return True

# =========================
# DETECTION
# =========================

def load_detector(weight_path: Path) -> YOLO:
    return YOLO(str(weight_path))


def poly_to_mask(poly: np.ndarray, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if poly is None or len(poly) < 3:
        return mask
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    return mask


def extract_detections(model: YOLO, weight_path: str, img: np.ndarray) -> List[dict]:
    results = model.predict(source=img, conf=CONF, imgsz=IMGSZ, device=DEVICE, verbose=False)
    if not results:
        return []
    res = results[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    h, w = res.orig_img.shape[:2]
    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()
    boxes = res.boxes.xyxy.cpu().numpy()
    masks_xy = res.masks.xy if res.masks is not None else None

    dets: List[dict] = []
    for i in range(len(cls_ids)):
        cls_id = int(cls_ids[i])
        raw_name = res.names.get(cls_id, str(cls_id)) if hasattr(res.names, "get") else res.names[cls_id]
        cls_name = normalize_label(raw_name)
        if cls_name is None:
            continue
        box = boxes[i].tolist()
        conf = float(confs[i])
        if masks_xy is not None and i < len(masks_xy):
            poly = np.array(masks_xy[i], dtype=np.int32)
        else:
            x1, y1, x2, y2 = box
            poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        dets.append(
            {
                "cls": cls_name,
                "conf": conf,
                "box": box,
                "poly": poly,
                "mask": poly_to_mask(poly, h, w),
                "source_model": weight_path,
            }
        )
    return dets


def relabel_objects_in_smoke(dets: List[dict]) -> List[dict]:
    if not dets:
        return dets
    h, w = dets[0]["mask"].shape[:2]
    smoke_union = np.zeros((h, w), dtype=np.uint8)
    for d in dets:
        if d["cls"] == "smoke":
            smoke_union = np.maximum(smoke_union, d["mask"])
    if smoke_union.sum() == 0:
        return dets

    out = []
    for d in dets:
        cls = d["cls"]
        if cls in {"obstacle", "breakable_obstacle", "bush", "water"}:
            overlap = float(np.logical_and(d["mask"] > 0, smoke_union > 0).sum()) / (float(d["mask"].sum()) + 1e-9)
            if overlap >= SMOKE_OVERLAP:
                dd = dict(d)
                if cls in {"obstacle", "breakable_obstacle"}:
                    dd["cls"] = "obstacle_in_smoke"
                elif cls == "bush":
                    dd["cls"] = "bush_in_smoke"
                elif cls == "water":
                    dd["cls"] = "water_in_smoke"
                out.append(dd)
                continue
        out.append(d)
    return out


def detections_to_frame_blob(dets: List[dict]) -> Dict[str, Any]:
    shapes = []
    for d in dets:
        cx, cy = box_center(d["box"])
        shapes.append(
            {
                "label": d["cls"],
                "bbox": [float(v) for v in d["box"]],
                "center": [float(cx), float(cy)],
                "x": float(cx),
                "y": float(cy),
            }
        )
    return {"shapes": shapes}


def obj_xy(obj: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if "x" in obj and "y" in obj:
        return safe_float(obj["x"]), safe_float(obj["y"])
    if "cx" in obj and "cy" in obj:
        return safe_float(obj["cx"]), safe_float(obj["cy"])
    if "center" in obj and isinstance(obj["center"], (list, tuple)) and len(obj["center"]) >= 2:
        return safe_float(obj["center"][0]), safe_float(obj["center"][1])
    if "bbox" in obj and isinstance(obj["bbox"], (list, tuple)) and len(obj["bbox"]) >= 4:
        x1, y1, x2, y2 = map(safe_float, obj["bbox"][:4])
        return (x1 + x2) / 2, (y1 + y2) / 2
    return None


def top_nearest_items(dets: List[dict], player_xy: Tuple[float, float], wanted_classes: set[str], k: int = 3) -> List[dict]:
    items = []
    for d in dets:
        if d["cls"] not in wanted_classes:
            continue
        center = box_center(d["box"])
        items.append(
            {
                "cls": d["cls"],
                "conf": d["conf"],
                "model": Path(d["source_model"]).name,
                "distance": distance(player_xy, center),
                "side": side_from_player(player_xy, center),
                "center": [float(center[0]), float(center[1])],
                "box": [float(v) for v in d["box"]],
            }
        )
    items.sort(key=lambda x: x["distance"])
    return items[:k]


def make_scene_summary(dets: List[dict], player_xy: Optional[Tuple[float, float]], img_w: int, img_h: int, frame_blob: Optional[dict] = None) -> Dict[str, Any]:
    counts = Counter(d["cls"] for d in dets)
    scene: Dict[str, Any] = {
        "self_player": {"x": float(player_xy[0]), "y": float(player_xy[1])} if player_xy is not None else None,
        "counts": dict(counts),
        "image": {"width": img_w, "height": img_h},
        "raw_total": len(dets),
        "enemy_players": [],
        "smoke": [],
        "obstacles": [],
        "far_impassables": [],
        "bushes": [],
        "water": [],
        "uncollected_can": [],
        "collected_can": [],
        "map_edge": [],
        "breakable_can": [],
        "unbreakable_can": [],
        "objects": [],
    }

    for d in dets:
        c = box_center(d["box"])
        item = {
            "side": side_from_player(player_xy, c) if player_xy is not None else "center",
            "conf": float(d["conf"]),
            "cls": d["cls"],
            "center": [float(c[0]), float(c[1])],
            "box": [float(v) for v in d["box"]],
            "source_model": Path(d["source_model"]).name,
            "distance": float(distance(player_xy, c)) if player_xy is not None else 9999.0,
        }
        scene["objects"].append(item)

        if d["cls"] == "enemy_player":
            scene["enemy_players"].append(item)
        elif d["cls"] == "smoke":
            scene["smoke"].append(item)
        elif d["cls"] in {"obstacle", "breakable_obstacle"}:
            scene["obstacles"].append(item)
        elif d["cls"] == "far_impassable":
            scene["far_impassables"].append(item)
        elif d["cls"] in {"bush", "bush_in_smoke"}:
            scene["bushes"].append(item)
        elif d["cls"] in {"water", "water_in_smoke"}:
            scene["water"].append(item)
        elif d["cls"] == "uncollected_can":
            scene["uncollected_can"].append(item)
        elif d["cls"] == "collected_can":
            scene["collected_can"].append(item)
        elif d["cls"] == "map_edge":
            scene["map_edge"].append(item)
        elif d["cls"] == "breakable_can":
            scene["breakable_can"].append(item)
        elif d["cls"] == "unbreakable_can":
            scene["unbreakable_can"].append(item)

    if player_xy is not None:
        scene["nearest_impassable"] = top_nearest_items(dets, player_xy, IMPASSABLE_CLASSES, k=3)
        scene["nearest_bush"] = top_nearest_items(dets, player_xy, BUSH_CLASSES, k=3)
        scene["nearest_enemy"] = top_nearest_items(dets, player_xy, {"enemy_player"}, k=3)
        scene["nearest_smoke"] = top_nearest_items(dets, player_xy, {"smoke"}, k=3)
        scene["nearest_water"] = top_nearest_items(dets, player_xy, {"water", "water_in_smoke"}, k=3)
        scene["nearest_obstacle"] = top_nearest_items(dets, player_xy, {"obstacle", "breakable_obstacle", "obstacle_in_smoke"}, k=3)
    else:
        scene["nearest_impassable"] = []
        scene["nearest_bush"] = []
        scene["nearest_enemy"] = []
        scene["nearest_smoke"] = []
        scene["nearest_water"] = []
        scene["nearest_obstacle"] = []

    if frame_blob is not None:
        frame_text, frame_feats, root_counts = frame_blob_features(frame_blob, player_xy)
        scene["framejson"] = {"tokens": frame_text, "root_counts": dict(root_counts), "features": [float(x) for x in frame_feats]}
    else:
        scene["framejson"] = {"tokens": "", "root_counts": {}, "features": []}
    return scene

# =========================
# TEXT / FEATURES
# =========================

def flatten(node: Any, prefix: str = "", out: Optional[List[str]] = None) -> List[str]:
    if out is None:
        out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k in {"mask", "poly"}:
                continue
            newp = f"{prefix}.{k}" if prefix else str(k)
            flatten(v, newp, out)
    elif isinstance(node, list):
        if not node:
            out.append(f"{prefix}=none")
        else:
            for item in node:
                flatten(item, prefix, out)
    else:
        if node is None:
            out.append(f"{prefix}=none")
        elif isinstance(node, float):
            out.append(f"{prefix}={node:.3f}")
        else:
            out.append(f"{prefix}={str(node)}")
    return out


def scene_to_text(scene: Dict[str, Any]) -> str:
    return " ".join(flatten(scene))


def hash_bow(text: str, dim: int) -> torch.Tensor:
    v = torch.zeros(max(1, dim), dtype=torch.float32)
    words = tok(text)
    if not words:
        return v
    cnt = Counter(words)
    denom = max(1.0, float(len(words)))
    for w, n in cnt.items():
        idx = stable_hash_int(w) % v.numel()
        v[idx] += float(n) / denom
    return v


def _fit_to_dim_1d(x: torch.Tensor, target_dim: int) -> torch.Tensor:
    if x.numel() < target_dim:
        x = torch.cat([x, torch.zeros(target_dim - x.numel(), dtype=x.dtype)], dim=0)
    return x[:target_dim]

# =========================
# BEHAVIOR MODEL LOADING
# =========================

class Vocab:
    def __init__(self, min_freq: int = 1, max_size: int = 50000):
        self.min_freq = min_freq
        self.max_size = max_size
        self.token_to_id: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
        self.id_to_token: List[str] = ["<pad>", "<unk>"]

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode_bow(self, text: str) -> torch.Tensor:
        v = torch.zeros(len(self), dtype=torch.float32)
        words = tok(text)
        if not words:
            return v
        counts = Counter(words)
        denom = max(1.0, float(len(words)))
        for w, n in counts.items():
            v[self.token_to_id.get(w, 1)] += float(n) / denom
        return v

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        obj = json.loads(path.read_text(encoding="utf-8"))
        v = cls(min_freq=int(obj.get("min_freq", 1)), max_size=int(obj.get("max_size", 50000)))
        v.token_to_id = {str(k): int(vv) for k, vv in obj["token_to_id"].items()}
        v.id_to_token = [str(x) for x in obj["id_to_token"]]
        return v


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, hidden: Sequence[int], drop: float = 0.2):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop)]
            d = h
        self.net = nn.Sequential(*layers)
        self.out_dim = d

    def forward(self, x):
        return self.net(x)


class BehaviorNet(nn.Module):
    def __init__(self, tok_dim: int, scalar_dim: int, pair_dim: int, num_classes: int):
        super().__init__()
        self.cls_enc = MLPBlock(tok_dim + scalar_dim, [512, 256], 0.25)
        self.cls_head = nn.Linear(self.cls_enc.out_dim, num_classes)
        self.dt_enc = MLPBlock(tok_dim + scalar_dim + tok_dim + scalar_dim + pair_dim, [512, 256], 0.20)
        self.dt_head = nn.Linear(self.dt_enc.out_dim, 1)

    def forward_action(self, x_cur_tok, x_cur_scalars):
        x = torch.cat([x_cur_tok, x_cur_scalars], dim=1)
        return self.cls_head(self.cls_enc(x))

    def forward_dt(self, x_cur_tok, x_cur_scalars, x_nxt_tok, x_nxt_scalars, pair_scalars):
        x = torch.cat([x_cur_tok, x_cur_scalars, x_nxt_tok, x_nxt_scalars, pair_scalars], dim=1)
        return self.dt_head(self.dt_enc(x)).squeeze(1)


def find_metadata(weight_path: Path) -> Optional[dict]:
    candidates = [
        weight_path.with_name("metadata.json"),
        weight_path.with_suffix(".json"),
        weight_path.parent / "metadata.json",
        weight_path.parent / "labels.json",
        weight_path.parent / "config.json",
        weight_path.parent / "classes.json",
    ]
    for p in candidates:
        data = load_json_if_exists(p)
        if isinstance(data, dict):
            return data
    return None


def infer_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            val = ckpt.get(key)
            if isinstance(val, dict):
                return val
            if isinstance(val, nn.Module):
                return val.state_dict()
        tensor_dict = {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
        if tensor_dict:
            return tensor_dict
    raise RuntimeError("Не удалось извлечь state_dict из checkpoint.")


def strip_prefixes(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefixes = ("module.", "model.", "behavior.", "behavior_model.")
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        kk = k
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if kk.startswith(p):
                    kk = kk[len(p):]
                    changed = True
        out[kk] = v
    return out


def infer_layout(state_dict: Dict[str, torch.Tensor]) -> Optional[Dict[str, str]]:
    keys = set(state_dict.keys())

    def has_all(*suffixes: str) -> bool:
        return all(any(k.endswith(s) for k in keys) for s in suffixes)

    if has_all("cls_enc.net.0.weight", "cls_head.weight", "dt_enc.net.0.weight", "dt_head.weight"):
        return {"family": "cls", "cls_key": "cls_enc.net.0.weight", "head_key": "cls_head.weight", "dt_key": "dt_enc.net.0.weight", "dt_head_key": "dt_head.weight"}
    if has_all("action_encoder.net.0.weight", "action_head.weight", "dt_encoder.net.0.weight", "dt_head.weight"):
        return {"family": "action", "cls_key": "action_encoder.net.0.weight", "head_key": "action_head.weight", "dt_key": "dt_encoder.net.0.weight", "dt_head_key": "dt_head.weight"}
    return None


def remap_state_dict_to_current(state_dict: Dict[str, torch.Tensor], family: str) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        kk = k
        if family == "action":
            kk = kk.replace("action_encoder.", "cls_enc.")
            kk = kk.replace("action_head.", "cls_head.")
            kk = kk.replace("dt_encoder.", "dt_enc.")
        out[kk] = v
    return out


def load_vocab_from_metadata_or_files(weight_path: Path, metadata: Dict[str, Any], expected_vocab_size: Optional[int] = None) -> Optional[Vocab]:
    for vp in [weight_path.with_name("vocab.json"), weight_path.parent / "vocab.json"]:
        if vp.exists():
            try:
                return Vocab.load(vp)
            except Exception:
                pass
    vocab_obj = metadata.get("vocab")
    if isinstance(vocab_obj, list) and vocab_obj:
        v = Vocab(max_size=max(len(vocab_obj), 2))
        v.id_to_token = [str(x) for x in vocab_obj]
        v.token_to_id = {tok: i for i, tok in enumerate(v.id_to_token)}
        return v
    if isinstance(vocab_obj, dict):
        if "id_to_token" in vocab_obj and isinstance(vocab_obj["id_to_token"], list):
            v = Vocab(max_size=max(len(vocab_obj["id_to_token"]), 2))
            v.id_to_token = [str(x) for x in vocab_obj["id_to_token"]]
            v.token_to_id = {tok: i for i, tok in enumerate(v.id_to_token)}
            return v
        if "token_to_id" in vocab_obj and isinstance(vocab_obj["token_to_id"], dict):
            items = sorted(((int(v), str(k)) for k, v in vocab_obj["token_to_id"].items()), key=lambda x: x[0])
            v = Vocab(max_size=max(len(items), 2))
            v.id_to_token = [tok for _, tok in items]
            v.token_to_id = {tok: i for i, tok in enumerate(v.id_to_token)}
            return v
    if expected_vocab_size is not None and expected_vocab_size > 0:
        v = Vocab(max_size=expected_vocab_size)
        v.id_to_token = [f"__tok_{i}__" for i in range(expected_vocab_size)]
        v.token_to_id = {tok: i for i, tok in enumerate(v.id_to_token)}
        return v
    return None


def load_labels_from_metadata_or_files(weight_path: Path, metadata: Dict[str, Any], num_classes: int) -> Dict[int, str]:
    for lp in [weight_path.with_name("labels.json"), weight_path.parent / "labels.json"]:
        if lp.exists():
            try:
                obj = json_load(lp)
                if isinstance(obj, dict):
                    i2l = obj.get("id_to_label") or obj.get("idx_to_label") or obj.get("labels")
                    if isinstance(i2l, dict):
                        return {int(k): str(v) for k, v in i2l.items()}
                    if isinstance(i2l, list):
                        return {i: str(v) for i, v in enumerate(i2l)}
            except Exception:
                pass
    for key in ("labels", "idx_to_label", "id_to_label"):
        maybe = metadata.get(key)
        if isinstance(maybe, dict):
            return {int(k): str(v) for k, v in maybe.items()}
        if isinstance(maybe, list):
            return {i: str(v) for i, v in enumerate(maybe)}
    if num_classes == 9:
        return {i: lab for i, lab in enumerate(DEFAULT_BEHAVIOR_LABELS_9)}
    if num_classes == 10:
        return {i: lab for i, lab in enumerate(DEFAULT_BEHAVIOR_LABELS_10)}
    return {i: f"class_{i}" for i in range(num_classes)}


@dataclass
class BehaviorBundle:
    path: Path
    model: BehaviorNet
    family: str
    tok_dim: int
    scalar_dim: int
    pair_dim: int
    num_classes: int
    labels: Dict[int, str]
    vocab: Optional[Vocab]
    metadata: Dict[str, Any]
    weight: float = 1.0


def load_behavior_bundle(path: Path) -> Optional[BehaviorBundle]:
    if not path.exists():
        return None
    ckpt = torch.load(str(path), map_location="cpu")
    raw_state = strip_prefixes(infer_state_dict(ckpt))
    layout = infer_layout(raw_state)
    if layout is None:
        raise RuntimeError(f"Checkpoint {path} не похож на ожидаемую behavior-модель.")
    metadata: Dict[str, Any]
    if isinstance(ckpt, dict) and isinstance(ckpt.get("metadata"), dict):
        metadata = dict(ckpt["metadata"])
    else:
        metadata = find_metadata(path) or {}

    cls_key = layout["cls_key"]
    head_key = layout["head_key"]
    dt_key = layout["dt_key"]
    dt_head_key = layout["dt_head_key"]
    family = layout["family"]

    cls_w = raw_state[cls_key]
    dt_w = raw_state[dt_key]
    head_w = raw_state[head_key]

    scalar_dim = int(metadata.get("scalar_dim", metadata.get("features_dim", 32)) or 32)
    pair_dim = int(metadata.get("pair_dim", 14) or 14)
    num_classes = int(metadata.get("num_classes", head_w.shape[0]) or head_w.shape[0])

    tok_dim = int(cls_w.shape[1] - scalar_dim)
    if tok_dim <= 0:
        vocab_guess = load_vocab_from_metadata_or_files(path, metadata, expected_vocab_size=None)
        if vocab_guess is not None:
            tok_dim = len(vocab_guess)
            scalar_dim = int(cls_w.shape[1] - tok_dim)
    if tok_dim <= 0:
        raise RuntimeError(f"Не удалось вывести tok_dim из {path}")

    expected_dt_in = tok_dim + scalar_dim + tok_dim + scalar_dim + pair_dim
    if int(dt_w.shape[1]) != expected_dt_in:
        pair_dim = int(dt_w.shape[1] - 2 * (tok_dim + scalar_dim))
        if pair_dim < 0:
            raise RuntimeError(f"Не удалось вывести pair_dim из {path}")

    if int(raw_state[dt_head_key].shape[0]) != 1:
        raise RuntimeError(f"dt_head имеет неожиданный shape в {path}")

    model = BehaviorNet(tok_dim=tok_dim, scalar_dim=scalar_dim, pair_dim=pair_dim, num_classes=num_classes)
    remapped = remap_state_dict_to_current(raw_state, family)
    model.load_state_dict(remapped, strict=True)
    model.eval()

    labels = load_labels_from_metadata_or_files(path, metadata, num_classes)
    vocab = load_vocab_from_metadata_or_files(path, metadata, expected_vocab_size=tok_dim)
    weight = float(metadata.get("score", 1.0) or 1.0)

    metadata.setdefault("scalar_dim", scalar_dim)
    metadata.setdefault("pair_dim", pair_dim)
    metadata.setdefault("num_classes", num_classes)
    metadata.setdefault("tok_dim", tok_dim)
    metadata.setdefault("family", family)

    return BehaviorBundle(
        path=path,
        model=model,
        family=family,
        tok_dim=tok_dim,
        scalar_dim=scalar_dim,
        pair_dim=pair_dim,
        num_classes=num_classes,
        labels=labels,
        vocab=vocab,
        metadata=metadata,
        weight=weight,
    )


def frame_blob_features(blob: Optional[dict], self_xy: Optional[Tuple[float, float]]) -> Tuple[str, List[float], Counter]:
    if not isinstance(blob, dict):
        return "", [0.0] * (len(ROOTS) + 6), Counter()

    root_counts = Counter()
    tokens: List[str] = []
    shapes = blob.get("shapes")
    if isinstance(shapes, list):
        for sh in shapes:
            if not isinstance(sh, dict):
                continue
            lab = normalize_label(sh.get("label") or sh.get("name") or sh.get("class"))
            if not lab:
                continue
            root_counts[lab] += 1
            tokens.append(f"root_{lab}")
            xy = obj_xy(sh)
            if xy is not None:
                if self_xy is not None:
                    side = side_from_xy(self_xy[0], self_xy[1], xy[0], xy[1])
                    d = math.hypot(xy[0] - self_xy[0], xy[1] - self_xy[1])
                    tokens += [f"rel_{lab}_{side}", f"dist_{('near' if d < 180 else 'mid' if d < 360 else 'far')}", f"rel_{side}"]
                else:
                    tokens.append(f"rel_{lab}")

    feats = [float(root_counts.get(r, 0)) for r in ROOTS]
    feats += [float(len(tokens)), float(sum(root_counts.values())), float(sum(1 for v in root_counts.values() if v > 0)), float(root_counts.get("enemy_player", 0)), float(root_counts.get("smoke", 0)), float(root_counts.get("bush", 0))]
    return " ".join(tokens), feats, root_counts


def scene_scalar10(scene: Dict[str, Any]) -> List[float]:
    if not isinstance(scene, dict):
        return [0.0] * 10

    def c(v):
        if v is None:
            return 0
        if isinstance(v, dict):
            return len(v)
        if isinstance(v, (list, tuple, set)):
            return len(v)
        return 1

    return [
        float(c(scene.get("enemy_players"))),
        float(c(scene.get("uncollected_can"))),
        float(c(scene.get("water"))),
        float(c(scene.get("obstacles"))),
        float(c(scene.get("far_impassables"))),
        float(c(scene.get("bushes"))),
        float(c(scene.get("smoke"))),
        float(c(scene.get("map_edge"))),
        float(c(scene.get("collected_can"))),
        float(c(scene.get("self_player"))),
    ]


def compose_scalar_features(scene: Dict[str, Any]) -> List[float]:
    base = scene_scalar10(scene)
    frame_feats = []
    framejson = scene.get("framejson", {})
    if isinstance(framejson, dict):
        feats = framejson.get("features", [])
        if isinstance(feats, list):
            frame_feats = [safe_float(x) for x in feats]
    feats_all = base + frame_feats
    if len(feats_all) < 32:
        feats_all += [0.0] * (32 - len(feats_all))
    return feats_all[:32]


def fit_text_to_bundle(bundle: BehaviorBundle, text: str) -> torch.Tensor:
    if bundle.vocab is not None and len(bundle.vocab) > 0:
        x = bundle.vocab.encode_bow(text)
    else:
        x = hash_bow(text, bundle.tok_dim)
    return _fit_to_dim_1d(x, bundle.tok_dim)


def label_to_joystick(label: str) -> Optional[str]:
    s = normalize_action_name(label)
    if s in CANONICAL_ACTIONS:
        return s
    if "up_left" in s or "upleft" in s or "up-left" in s:
        return "up_left"
    if "up_right" in s or "upright" in s or "up-right" in s:
        return "up_right"
    if "down_left" in s or "downleft" in s or "down-left" in s:
        return "down_left"
    if "down_right" in s or "downright" in s or "down-right" in s:
        return "down_right"
    if s == "up":
        return "up"
    if s == "down":
        return "down"
    if s == "left":
        return "left"
    if s == "right":
        return "right"
    if any(k in s for k in ("hold", "stay", "idle", "none")):
        return "hold_position"
    if "left" in s:
        return "left"
    if "right" in s:
        return "right"
    if "up" in s:
        return "up"
    if "down" in s:
        return "down"
    return None


def probs_to_joystick_probs(raw_probs: Dict[str, float]) -> Dict[str, float]:
    out = {a: 0.0 for a in CANONICAL_ACTIONS}
    for label, p in raw_probs.items():
        mapped = label_to_joystick(label)
        if mapped is not None and mapped in out:
            out[mapped] += float(p)
    total = sum(out.values())
    if total <= 1e-9:
        out["hold_position"] = 1.0
        return out
    return {k: v / total for k, v in out.items()}


def apply_heuristic_prior(scene: Dict[str, Any], probs: Dict[str, float]) -> Dict[str, float]:
    out = dict(probs)
    threats: List[dict] = []
    threats.extend(scene.get("nearest_enemy", [])[:2])
    threats.extend(scene.get("nearest_smoke", [])[:2])
    threats.extend(scene.get("nearest_impassable", [])[:2])
    threats.extend(scene.get("nearest_water", [])[:1])

    opposite = {
        "left": "right",
        "right": "left",
        "top": "down",
        "bottom": "up",
        "top_left": "down_right",
        "top_right": "down_left",
        "bottom_left": "up_right",
        "bottom_right": "up_left",
        "center": "hold_position",
    }

    for it in threats:
        side = str(it.get("side", "center"))
        dist = float(it.get("distance", 9999.0))
        boost = HEURISTIC_BOOST * max(0.0, 1.0 - min(dist, 600.0) / 600.0)
        act = opposite.get(side, "hold_position")
        if act in out:
            out[act] += boost

    img = scene.get("image", {})
    w = max(1, int(img.get("width", 1)))
    h = max(1, int(img.get("height", 1)))
    self_xy = scene.get("self_player", {})
    px = safe_float(self_xy.get("x", w / 2.0)) if isinstance(self_xy, dict) else w / 2.0
    py = safe_float(self_xy.get("y", h / 2.0)) if isinstance(self_xy, dict) else h / 2.0
    centered = abs(px / w - 0.5) < 0.10 and abs(py / h - 0.5) < 0.10
    low_threat = len(threats) == 0

    if centered and low_threat and "hold_position" in out:
        out["hold_position"] += 0.10

    s = sum(out.values())
    if s > 1e-9:
        out = {k: v / s for k, v in out.items()}
    return out


@torch.no_grad()
def predict_action_for_bundle(bundle: BehaviorBundle, scene: Dict[str, Any]) -> Tuple[str, float, Dict[str, float], Dict[str, float]]:
    text_cur = scene_to_text(scene)
    x_cur_tok = fit_text_to_bundle(bundle, text_cur)

    scalar_feats = compose_scalar_features(scene)
    cur_feat = torch.tensor(scalar_feats, dtype=torch.float32)
    cur_feat = _fit_to_dim_1d(cur_feat, bundle.scalar_dim).unsqueeze(0)

    logits = bundle.model.forward_action(x_cur_tok.unsqueeze(0), cur_feat)
    probs_t = torch.softmax(logits, dim=1)[0].cpu()

    raw_probs = {bundle.labels.get(i, f"class_{i}"): float(probs_t[i]) for i in range(len(probs_t))}
    raw_probs_sorted = dict(sorted(raw_probs.items(), key=lambda kv: kv[1], reverse=True))
    joystick_probs = probs_to_joystick_probs(raw_probs)
    if USE_HEURISTIC_PRIOR:
        joystick_probs = apply_heuristic_prior(scene, joystick_probs)
    action = max(joystick_probs.items(), key=lambda kv: kv[1])[0]
    return action, joystick_probs[action], raw_probs_sorted, joystick_probs


def ensemble_action(bundles: List[BehaviorBundle], scene: Dict[str, Any]) -> Tuple[str, float, Dict[str, float], List[Dict[str, Any]]]:
    per_bundle = []
    agg = {a: 0.0 for a in CANONICAL_ACTIONS}
    total_weight = 0.0

    for b in bundles:
        action, prob, raw_probs, joystick_probs = predict_action_for_bundle(b, scene)
        per_bundle.append(
            {
                "model": str(b.path.name),
                "bundle_weight": float(b.weight),
                "top_action": action,
                "top_prob": float(prob),
                "raw_top3": sorted(raw_probs.items(), key=lambda kv: kv[1], reverse=True)[:3],
                "joystick_top3": sorted(joystick_probs.items(), key=lambda kv: kv[1], reverse=True)[:3],
            }
        )
        w = max(1e-6, float(b.weight))
        for k, v in joystick_probs.items():
            if k in agg:
                agg[k] += w * float(v)
        total_weight += w

    if total_weight > 0:
        agg = {k: v / total_weight for k, v in agg.items()}
    if USE_HEURISTIC_PRIOR:
        agg = apply_heuristic_prior(scene, agg)

    best = max(agg.items(), key=lambda kv: kv[1])
    return best[0], float(best[1]), agg, per_bundle

# =========================
# SAFE ACTION LOGIC
# =========================

def player_is_between_points(
    player_xy: Tuple[float, float],
    a_xy: Optional[Tuple[float, float]],
    b_xy: Optional[Tuple[float, float]],
    dot_threshold: float = -0.25,
) -> bool:
    if a_xy is None or b_xy is None:
        return False

    px, py = player_xy
    va = np.array([a_xy[0] - px, a_xy[1] - py], dtype=np.float32)
    vb = np.array([b_xy[0] - px, b_xy[1] - py], dtype=np.float32)

    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-6 or nb <= 1e-6:
        return False

    va /= na
    vb /= nb
    return float(np.dot(va, vb)) < dot_threshold


def action_toward_point_bonus(action: str, player_xy: Tuple[float, float], target_xy: Tuple[float, float]) -> float:
    vec = normalize_vec(ACTION_VECTORS.get(action, ACTION_VECTORS["hold_position"]))
    target = np.array([target_xy[0] - player_xy[0], target_xy[1] - player_xy[1]], dtype=np.float32)
    norm = float(np.linalg.norm(target))
    if norm <= 1e-9:
        return 0.0
    target = target / norm
    return max(0.0, float(np.dot(vec, target))) * 0.35


def action_away_from_point_bonus(action: str, player_xy: Tuple[float, float], threat_xy: Tuple[float, float]) -> float:
    vec = ACTION_VECTORS.get(action, ACTION_VECTORS["hold_position"])
    vec = normalize_vec(vec)
    rel = np.array([threat_xy[0] - player_xy[0], threat_xy[1] - player_xy[1]], dtype=np.float32)
    norm = float(np.linalg.norm(rel))
    if norm <= 1e-9:
        return 0.0
    rel = rel / norm
    away = -float(np.dot(vec, rel))
    return max(0.0, away) * 0.35


def action_escape_bonus_from_side(action: str, side: str) -> float:
    side = side or "center"
    escape = SIDE_ESCAPE_ACTION.get(side, "hold_position")
    if action == escape:
        return 4.50
    if action in SIDE_ESCAPE_ACTIONS.get(side, []):
        return 1.60
    if side in {"left", "right", "top", "bottom"} and action in {"up_left", "up_right", "down_left", "down_right"}:
        return 0.30
    return -0.35


def action_escape_side_bonus(action: str, player_xy: Tuple[float, float], threat_xy: Tuple[float, float]) -> float:
    side = side_from_player(player_xy, threat_xy)
    return action_escape_bonus_from_side(action, side)


ACTION_BLOCKING_CLASSES = {"obstacle", "breakable_obstacle", "obstacle_in_smoke", "water", "water_in_smoke", "map_edge", "far_impassable"}
ACTION_BLOCKING_HORIZON_PX = 340.0
ACTION_BLOCKING_COS_THRESHOLD = 0.42
ACTION_BLOCKING_MARGIN_PX = 30.0


def action_direction_is_blocked(
    scene: Dict[str, Any],
    action: str,
    player_xy: Tuple[float, float],
    goal_xy: Optional[Tuple[float, float]] = None,
) -> bool:
    if action == "hold_position":
        return False

    vec = normalize_vec(ACTION_VECTORS.get(action, ACTION_VECTORS["hold_position"]))
    if float(np.linalg.norm(vec)) <= 1e-9:
        return False

    px, py = player_xy
    goal_dist = None
    if goal_xy is not None:
        goal_dist = distance(player_xy, goal_xy)

    blockers: List[dict] = []
    blockers.extend(scene.get("nearest_impassable", []) or [])
    blockers.extend(scene.get("nearest_water", []) or [])
    blockers.extend(scene.get("nearest_obstacle", []) or [])
    blockers.extend(scene.get("map_edge", []) or [])
    blockers.extend(scene.get("far_impassables", []) or [])

    max_dist = ACTION_BLOCKING_HORIZON_PX
    if goal_dist is not None:
        max_dist = min(max_dist, max(0.0, goal_dist - ACTION_BLOCKING_MARGIN_PX))

    for it in blockers[:12]:
        center = it.get("center")
        if not isinstance(center, (list, tuple)) or len(center) < 2:
            continue
        tx, ty = safe_float(center[0]), safe_float(center[1])
        rel = np.array([tx - px, ty - py], dtype=np.float32)
        dist = float(np.linalg.norm(rel))
        if dist <= 1e-6:
            return True
        if dist > max_dist:
            continue
        rel_n = rel / dist
        if float(np.dot(vec, rel_n)) >= ACTION_BLOCKING_COS_THRESHOLD:
            return True
    return False


def action_obstacle_penalty(
    scene: Dict[str, Any],
    action: str,
    player_xy: Tuple[float, float],
    goal_xy: Optional[Tuple[float, float]] = None,
) -> float:
    vec = normalize_vec(ACTION_VECTORS.get(action, ACTION_VECTORS["hold_position"]))
    px, py = player_xy
    penalty = 0.0

    blocks: List[dict] = []
    blocks.extend(scene.get("nearest_impassable", []) or [])
    blocks.extend(scene.get("nearest_water", []) or [])
    blocks.extend(scene.get("map_edge", []) or [])
    blocks.extend(scene.get("nearest_obstacle", []) or [])

    goal_vec = None
    if goal_xy is not None:
        gv = np.array([goal_xy[0] - px, goal_xy[1] - py], dtype=np.float32)
        gnorm = float(np.linalg.norm(gv))
        if gnorm > 1e-6:
            goal_vec = gv / gnorm

    for it in blocks[:8]:
        center = it.get("center")
        if not isinstance(center, (list, tuple)) or len(center) < 2:
            continue

        tx, ty = safe_float(center[0]), safe_float(center[1])
        rel = np.array([tx - px, ty - py], dtype=np.float32)
        dist = float(np.linalg.norm(rel))
        if dist <= 1e-6:
            continue

        rel_n = rel / dist
        alignment = float(np.dot(vec, rel_n))
        closeness = max(0.0, 1.0 - min(dist, 560.0) / 560.0)

        if alignment > 0.18:
            penalty += alignment * closeness * 1.9
        elif alignment > 0.0:
            penalty += alignment * closeness * 0.8

        if goal_vec is not None:
            route_align = float(np.dot(goal_vec, rel_n))
            if route_align > 0.35:
                cross_goal = float(goal_vec[0] * rel_n[1] - goal_vec[1] * rel_n[0])
                act_cross = float(goal_vec[0] * vec[1] - goal_vec[1] * vec[0])
                if cross_goal * act_cross < 0:
                    penalty -= 0.18 * closeness

    return max(0.0, penalty)


def action_safety_score(
    scene: Dict[str, Any],
    action: str,
    base_prob: float,
    player_xy: Tuple[float, float],
    mode: str,
    enemy_xy: Optional[Tuple[float, float]] = None,
    smoke_xy: Optional[Tuple[float, float]] = None,
    bush_xy: Optional[Tuple[float, float]] = None,
    repeat_count: int = 0,
) -> float:
    score = float(base_prob)

    goal_xy: Optional[Tuple[float, float]] = None
    if mode == "escape_enemy":
        goal_xy = enemy_xy
    elif mode == "escape_smoke":
        goal_xy = smoke_xy
    elif mode == "go_bush":
        goal_xy = bush_xy

    if action_direction_is_blocked(scene, action, player_xy, goal_xy=goal_xy):
        return -1e9

    if mode == "escape_enemy":
        if enemy_xy is not None:
            side = side_from_player(player_xy, enemy_xy)
            exact = SIDE_ESCAPE_ACTION.get(side, "hold_position")
            if action == exact:
                score += 6.0
            elif action in SIDE_ESCAPE_ACTIONS.get(side, []):
                score += 2.2
            else:
                score += action_away_from_point_bonus(action, player_xy, enemy_xy) * 0.6

    elif mode == "escape_smoke":
        if smoke_xy is not None:
            side = side_from_player(player_xy, smoke_xy)
            exact = SIDE_ESCAPE_ACTION.get(side, "hold_position")
            if action == exact:
                score += 6.0
            elif action in SIDE_ESCAPE_ACTIONS.get(side, []):
                score += 2.2
            else:
                score += action_away_from_point_bonus(action, player_xy, smoke_xy) * 0.6

    elif mode == "escape_both":
        # Соперник важнее дыма: точный побег от соперника получает максимум.
        if enemy_xy is not None:
            side = side_from_player(player_xy, enemy_xy)
            exact = SIDE_ESCAPE_ACTION.get(side, "hold_position")
            if action == exact:
                score += 6.8
            elif action in SIDE_ESCAPE_ACTIONS.get(side, []):
                score += 2.4
            else:
                score += action_away_from_point_bonus(action, player_xy, enemy_xy) * 0.75

        if smoke_xy is not None:
            side = side_from_player(player_xy, smoke_xy)
            exact = SIDE_ESCAPE_ACTION.get(side, "hold_position")
            if action == exact:
                score += 2.0
            elif action in SIDE_ESCAPE_ACTIONS.get(side, []):
                score += 0.9
            else:
                score += action_away_from_point_bonus(action, player_xy, smoke_xy) * 0.35

    elif mode == "go_bush":
        if bush_xy is not None:
            score += action_toward_point_bonus(action, player_xy, bush_xy) * 1.15

    score -= action_obstacle_penalty(scene, action, player_xy, goal_xy=goal_xy)

    if repeat_count >= 1 and action in {"up", "down", "left", "right", "up_left", "up_right", "down_left", "down_right"}:
        if repeat_count >= 2:
            score -= 0.03 * repeat_count
        else:
            score -= 0.01

    return score


def choose_safe_action(
    scene: Dict[str, Any],
    agg_probs: Dict[str, float],
    last_action: Optional[str] = None,
    repeat_count: int = 0,
) -> Optional[Tuple[str, float]]:
    self_xy = scene.get("self_player")
    if not isinstance(self_xy, dict):
        return None

    player_xy = (
        safe_float(self_xy.get("x", 0.0)),
        safe_float(self_xy.get("y", 0.0)),
    )

    enemy_xy = nearest_point_from_items(scene.get("nearest_enemy", []))
    smoke_xy = nearest_point_from_items(scene.get("nearest_smoke", []))
    bush_xy = nearest_point_from_items(scene.get("nearest_bush", []))
    if bush_xy is None:
        bush_xy = nearest_point_from_items(scene.get("bushes", []))

    enemy_present = enemy_xy is not None
    smoke_present = smoke_xy is not None
    in_bush = player_in_bush(scene, player_xy)

    if in_bush and not enemy_present and not smoke_present:
        return "hold_position", 1.0

    if enemy_present and not smoke_present:
        mode = "escape_enemy"
    elif smoke_present and not enemy_present:
        mode = "escape_smoke"
    elif enemy_present and smoke_present:
        if player_is_between_points(player_xy, enemy_xy, smoke_xy):
            mode = "escape_enemy"
        else:
            mode = "escape_both"
    else:
        mode = "go_bush"

    scored: Dict[str, float] = {}
    blocked_actions: set[str] = set()
    goal_xy_for_block: Optional[Tuple[float, float]] = None
    if mode == "escape_enemy":
        goal_xy_for_block = enemy_xy
    elif mode == "escape_smoke":
        goal_xy_for_block = smoke_xy
    elif mode == "go_bush":
        goal_xy_for_block = bush_xy

    for action, prob in agg_probs.items():
        if action_direction_is_blocked(scene, action, player_xy, goal_xy=goal_xy_for_block):
            blocked_actions.add(action)
            continue

        score = action_safety_score(
            scene=scene,
            action=action,
            base_prob=float(prob),
            player_xy=player_xy,
            mode=mode,
            enemy_xy=enemy_xy,
            smoke_xy=smoke_xy,
            bush_xy=bush_xy,
            repeat_count=repeat_count if action == last_action else 0,
        )

        if action == "hold_position":
            if in_bush and not enemy_present and not smoke_present:
                score += 2.0
            elif enemy_present or smoke_present:
                score -= 10.0
            else:
                score -= 8.0

        scored[action] = score

    if enemy_present or smoke_present:
        allowed = {k: v for k, v in scored.items() if k != "hold_position"}
    else:
        allowed = dict(scored)

    if blocked_actions:
        allowed = {k: v for k, v in allowed.items() if k not in blocked_actions}

    if not allowed:
        if in_bush and not enemy_present and not smoke_present:
            return "hold_position", 1.0
        return None

    best_action, best_score = max(allowed.items(), key=lambda kv: kv[1])

    if mode == "go_bush" and bush_xy is not None:
        if best_action == "hold_position":
            move_only = {k: v for k, v in allowed.items() if k != "hold_position"}
            if move_only:
                best_action, best_score = max(move_only.items(), key=lambda kv: kv[1])

    return best_action, float(best_score)

# =========================
# LOAD MODELS
# =========================

def load_detectors() -> List[Tuple[str, YOLO]]:
    detectors: List[Tuple[str, YOLO]] = []
    for w in DETECTOR_WEIGHTS:
        wp = Path(w)
        if not wp.exists():
            print(f"[WARN] detector weight missing: {wp}")
            continue
        try:
            detectors.append((str(wp), load_detector(wp)))
            print(f"[OK] detector loaded: {wp}")
        except Exception as e:
            print(f"[WARN] failed to load detector {wp}: {e}")
    return detectors


def load_behavior_bundles() -> List[BehaviorBundle]:
    bundles: List[BehaviorBundle] = []
    for ckpt in BEHAVIOR_CKPTS:
        if not ckpt.exists():
            print(f"[WARN] behavior ckpt missing: {ckpt}")
            continue
        try:
            b = load_behavior_bundle(ckpt)
            if b is not None:
                bundles.append(b)
                print(f"[OK] loaded behavior: {ckpt}")
        except Exception as e:
            print(f"[WARN] failed to load behavior {ckpt}: {e}")
    if len(bundles) > 3:
        bundles = bundles[:3]
        print("[WARN] behavior bundles > 3, использую только первые 3 модели.")
    return bundles

# =========================
# MAIN LOOP
# =========================

def main() -> None:
    parser = argparse.ArgumentParser(description="Brawl Stars bot: Wi-Fi ADB + capture + inference + swipe")
    parser.add_argument("--adb", type=str, default=None, help="Путь к adb.exe (если не в PATH)")
    parser.add_argument("--debug", action="store_true", help="Подробный вывод")
    args = parser.parse_args()

    adb_path = find_adb(args.adb)
    if not adb_path:
        raise RuntimeError("adb.exe не найден. Укажи --adb или добавь adb в PATH.")

    print("Использую adb:", adb_path)
    if not test_adb(adb_path, debug=args.debug):
        raise RuntimeError("adb не отвечает корректно.")

    refresh_adb(adb_path)

    serial = resolve_adb_serial(adb_path, debug=args.debug)
    if not serial:
        raise RuntimeError("Не удалось подключиться по Wi-Fi ADB.")

    detectors = load_detectors()
    if not detectors:
        raise RuntimeError("Не удалось загрузить ни одну YOLO-модель.")

    behavior_bundles = load_behavior_bundles()
    if not behavior_bundles:
        raise RuntimeError("Не удалось загрузить ни одной behavior-модели.")

    print("\nLoaded models:")
    for w, _ in detectors:
        print(f"  - {w} [detector]")
    for b in behavior_bundles:
        print(f"  - {b.path} [behavior] labels={list(b.labels.values())[:12]}")
    print(f"ADB device: {serial}")
    print(f"Device: {DEVICE}")
    print("Start loop. Stop with Ctrl+C.\n")

    last_action: Optional[str] = None
    repeat_count = 0

    while True:
        cycle_start = time.perf_counter()

        try:
            if not device_alive(adb_path, serial):
                print("[WARN] устройство недоступно, пробую восстановить Wi-Fi ADB...")
                serial = resolve_adb_serial(adb_path, debug=args.debug)
                if not serial:
                    raise RuntimeError("Не удалось восстановить Wi-Fi ADB.")

            img = capture_phone_screen(adb_path, serial)
            img_h, img_w = img.shape[:2]

            all_dets: List[dict] = []
            per_model_counts: Dict[str, int] = {}

            for weight_path, model in detectors:
                dets = extract_detections(model, weight_path, img)
                model_name = f"{Path(weight_path).parent.name}/{Path(weight_path).name}"
                per_model_counts[model_name] = len(dets)
                all_dets.extend(dets)

            all_dets = relabel_objects_in_smoke(all_dets)

            grouped = defaultdict(list)
            for d in all_dets:
                grouped[d["cls"]].append(d)

            merged: List[dict] = []
            for _, items in grouped.items():
                merged.extend(greedy_nms(items, IOU_NMS))
            all_dets = merged

            self_players = [d for d in all_dets if d["cls"] == "self_player"]
            best_player = None
            if self_players:
                best_player = max(self_players, key=lambda d: d["conf"])
                if float(best_player["conf"]) < PLAYER_MIN_CONF:
                    best_player = None

            player_xy = box_center(best_player["box"]) if best_player is not None else None
            frame_blob = detections_to_frame_blob(all_dets)
            scene = make_scene_summary(all_dets, player_xy, img_w, img_h, frame_blob=frame_blob)

            print(f"[DETECTORS] {per_model_counts}")
            print("\n" + "=" * 100)
            print(f"[FRAME] captured {img_w}x{img_h}")

            if player_xy is None:
                print("[INFO] self_player не найден -> no swipe")
                time.sleep(NO_PLAYER_DELAY_SEC)
                continue

            joystick_action, joystick_prob, agg_probs, per_bundle = ensemble_action(behavior_bundles, scene)
            safe_choice = choose_safe_action(scene, agg_probs, last_action=last_action, repeat_count=repeat_count)

            if safe_choice is None:
                print("[INFO] no safe action -> no swipe")
                time.sleep(NO_PLAYER_DELAY_SEC)
                continue

            action, action_score = safe_choice
            ranked = sorted(agg_probs.items(), key=lambda kv: kv[1], reverse=True)[:3]

            print(f"[JOYSTICK] {joystick_action} prob={joystick_prob:.3f}")
            print(f"[SAFE ACTION] {action} score={action_score:.3f}")
            print(f"[JOYSTICK TOP-3] {[(k, round(v, 3)) for k, v in ranked]}")

            for item in per_bundle:
                print(
                    f"  [MODEL] {item['model']}: top={item['top_action']} prob={item['top_prob']:.3f} "
                    f"raw_top3={[(k, round(v, 3)) for k, v in item['raw_top3']]} "
                    f"joy_top3={[(k, round(v, 3)) for k, v in item['joystick_top3']]}"
                )

            if action == "hold_position":
                print("[SWIPE] hold_position -> no swipe")
            else:
                sent = perform_swipe(adb_path, serial, action)
                if sent:
                    print(f"[SWIPE] action={action} center={JOYSTICK_CENTER} step={SWIPE_DISTANCE_PX}px duration={SWIPE_DURATION_MS}ms")
                else:
                    print(f"[SWIPE] throttled or skipped: {action}")

            if last_action == action:
                repeat_count += 1
            else:
                last_action = action
                repeat_count = 0

            elapsed = time.perf_counter() - cycle_start
            sleep_for = MIN_LOOP_DELAY_SEC - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

        except KeyboardInterrupt:
            print("\nStopped by user.")
            break
        except Exception as e:
            print(f"[ERR] {e}")
            time.sleep(NO_PLAYER_DELAY_SEC)


if __name__ == "__main__":
    main()
