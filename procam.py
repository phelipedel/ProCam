import ctypes
import json
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk

import cv2
import numpy as np
import pyvirtualcam
from PIL import Image, ImageDraw, ImageTk
import pystray
from cv2_enumerate_cameras import enumerate_cameras


APP_NAME = "ProCam"
APP_VERSION = "1.4"


def get_app_dir() -> str:
    """Diretório ao lado do executável (portátil) ou do procam.py."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_resource_path(filename: str) -> str:
    """Busca recursos embutidos no .exe (sys._MEIPASS) ou na pasta local."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidate = os.path.join(sys._MEIPASS, filename)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(get_app_dir(), filename)


CONFIG_PATH = os.path.join(get_app_dir(), "procam_config.json")


def detect_universal_gpu() -> tuple[bool, str, bool]:
    """Detecta GPU OpenCL universal (NVIDIA, AMD, Intel) e identifica se é NVIDIA RTX."""
    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            dev = cv2.ocl.Device.getDefault()
            if dev and dev.name():
                raw = dev.name().strip()
                is_rtx = "rtx" in raw.lower()
                short = (
                    raw.replace("NVIDIA GeForce ", "")
                    .replace("AMD Radeon(TM) ", "Radeon ")
                    .replace("AMD Radeon ", "Radeon ")
                    .replace("Intel(R) ", "Intel ")
                    .replace(" Graphics", "")
                    .strip()
                )
                if len(short) > 22:
                    short = short[:22].strip()
                return True, short, is_rtx
    except Exception:
        pass
    return False, "CPU", False


GPU_AVAILABLE, GPU_NAME, IS_RTX = detect_universal_gpu()

# Kernel em cruz para AMD FSR 1.0 RCAS (Robust Contrast-Adaptive Sharpening - zero halo)
RCAS_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

# Lentes Profissionais (mm) + Padrão (zero peso)
LENS_PROFILES = [
    (
        "padrao",
        "Padrão",
        "Padrão — Lente Original da Câmera (Máximo FPS)",
        "Imagem 100% original sem distorção nem desfoque óptico. Máxima leveza em 720p e Full HD.",
        1.00,
        0.00,
        0,
    ),
    (
        "24mm",
        "24-28mm",
        "24mm a 28mm — Grande-angular (1x padrão)",
        "Campo amplo estilo lente 1x de celular: mostra mais do ambiente, estica o que está mais perto.",
        1.00,
        0.05,
        0,
    ),
    (
        "35mm",
        "35mm",
        "35mm — Grande-angular suave",
        "Equilíbrio entre você e o cenário, proporção natural com leve correção de bordas.",
        1.22,
        -0.04,
        10,
    ),
    (
        "50mm",
        "50mm",
        '50mm — "Cinquentinha" / Lente normal',
        "Mostra o rosto com proporções muito parecidas com o que o olho humano vê ao vivo.",
        1.55,
        -0.09,
        22,
    ),
    (
        "85mm",
        "85mm",
        "85mm — Lente de Retrato (Tele curta)",
        "Favorita p/ beleza: reduz aparência de nariz grande, deixa o rosto simétrico e desfoca bem o fundo.",
        2.00,
        -0.14,
        45,
    ),
    (
        "135mm",
        "135mm",
        "135mm — Teleobjetiva média",
        "Comprime bastante a imagem deixando o rosto muito harmônico, com desfoque de fundo super intenso.",
        2.60,
        -0.18,
        68,
    ),
]

LENS_BY_ID = {item[0]: item for item in LENS_PROFILES}

# Modos FSR / RTX Super-Resolução (sempre nítidos, sem interpolação borrada!)
UPSCALE_ENGINES = [
    ("off", "Desligado", "Nativo (Sem Upscaling)", "Pipeline direto ultra leve (~6 ms em Full HD). Máxima fidelidade nativa."),
    (
        "fsr",
        "AMD FSR",
        "AMD FSR 1.0 (RCAS) — Qualquer GPU (AMD / Intel / NVIDIA)",
        "Reconstrução de nitidez adaptativa RCAS sem halos brancos. Melhora detalhes no Zoom ou ao subir de 720p→1080p.",
    ),
    (
        "rtx",
        "RTX Super-Res",
        "RTX Super-Res (Vídeo 2D) — Exclusivo NVIDIA RTX",
        "Upscaling cúbico de alta precisão na GPU RTX + micro-reconstrução RCAS multi-escala (sem borrar a imagem!).",
    ),
]
UPSCALE_BY_ID = {item[0]: item for item in UPSCALE_ENGINES}

UPSCALE_QUALITY_MODES = [
    "Qualidade (Nativo + Super-Res)",
    "Performance (+Leve: 720p → 1080p)",
]

DEFAULT_CONFIG = {
    "camera_name": "FHD Camera",
    "width": 1920,
    "height": 1080,
    "fps": 60,
    "use_gpu": True,
    # FSR / RTX (desligado por padrão p/ manter a leveza pura da v1.2)
    "upscale_engine": "off",
    "upscale_quality": "Qualidade (Nativo + Super-Res)",
    "upscale_sharpness": 60,
    # Lentes & Enquadramento
    "lens_id": "padrao",
    "lens_distortion": 0.0,
    "lens_bokeh": 0,
    "zoom": 1.0,
    "pan_x": 0.0,
    "pan_y": 0.0,
    "mirror": False,
    "show_preview": True,
    "frame_format": "16:9 (Normal)",
    "bg_style": "Preto",
    "rounded_corners": True,
    # Cores & tons
    "color_preset": "Natural",
    "brightness": 0,
    "contrast": 0,
    "gamma": 0,
    "temperature": 0,
    "saturation": 0,
    # Limpeza & nitidez
    "denoise": 0,
    "sharpen": 0,
}

RESOLUTIONS = [
    ("1920x1080 (1080p - Full HD)", 1920, 1080),
    ("1280x720 (720p - Leve)", 1280, 720),
    ("854x480 (480p - Ultra Leve)", 854, 480),
]

FPS_OPTIONS = [60, 30]

FRAME_FORMATS = [
    ("16:9 (Normal)", 16 / 9, "rect"),
    ("9:16 (Vertical / Comprido)", 9 / 16, "rect"),
    ("4:5 (Vertical Compacto)", 4 / 5, "rect"),
    ("3:4 (Retrato Largo)", 3 / 4, "rect"),
    ("1:1 (Quadrado)", 1.0, "rect"),
    ("Círculo (Redondo)", 1.0, "circle"),
]

BG_STYLES = ["Preto", "Desfoque (Blur)", "Cinza Escuro"]

COLOR_PRESETS = {
    "Natural": (0, 0, 0, 0, 0),
    "Estúdio": (4, 14, 10, 4, 14),
    "Quente": (4, 8, 8, 18, 12),
    "Cinema": (-4, 22, -4, 10, 8),
    "Vívido": (6, 16, 12, 6, 30),
    "Noite (+Luz)": (14, 10, 26, 8, 10),
}

PREVIEW_W = 656
PREVIEW_H = 368


def load_config() -> dict:
    cfg = DEFAULT_CONFIG.copy()
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    if cfg.get("upscale_engine") == "rtx" and not IS_RTX:
        cfg["upscale_engine"] = "fsr"
    return cfg


def save_config(cfg: dict) -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def list_input_cameras() -> list[dict]:
    """Prioriza MSMF (sem bug 5 FPS), mantendo índice DirectShow para Propriedades do Windows."""
    msmf_map: dict[str, int] = {}
    dshow_map: dict[str, int] = {}

    try:
        for cam in enumerate_cameras(cv2.CAP_MSMF):
            name = cam.name.strip()
            if "obs virtual camera" in name.lower():
                continue
            msmf_map[name] = cam.index
    except Exception:
        pass

    try:
        for cam in enumerate_cameras(cv2.CAP_DSHOW):
            name = cam.name.strip()
            if "obs virtual camera" in name.lower():
                continue
            dshow_map[name] = cam.index
    except Exception:
        pass

    devices: list[dict] = []
    seen = set()

    for name, m_idx in msmf_map.items():
        seen.add(name)
        devices.append(
            {
                "name": name,
                "api": cv2.CAP_MSMF,
                "index": m_idx,
                "dshow_index": dshow_map.get(name, m_idx),
                "api_label": "MSMF",
            }
        )

    for name, d_idx in dshow_map.items():
        if name in seen:
            continue
        devices.append(
            {
                "name": name,
                "api": cv2.CAP_DSHOW,
                "index": d_idx,
                "dshow_index": d_idx,
                "api_label": "DSHOW",
            }
        )

    if not devices:
        devices.append(
            {
                "name": "Câmera Padrão (0)",
                "api": cv2.CAP_MSMF,
                "index": 0,
                "dshow_index": 0,
                "api_label": "MSMF",
            }
        )
    return devices


def render_procam_icon(size: int = 256, active: bool = True) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(s * 0.05)
    rad = int(s * 0.22)
    border_w = max(2, int(s * 0.035))
    accent = (56, 189, 248, 255) if active else (100, 116, 139, 255)

    draw.rounded_rectangle(
        [pad, pad, s - pad, s - pad],
        radius=rad,
        fill=(15, 23, 42, 255),
        outline=accent,
        width=border_w,
    )

    m1 = int(s * 0.16)
    draw.ellipse([m1, m1, s - m1, s - m1], fill=(30, 41, 59, 255), outline=(71, 85, 105, 255), width=max(2, int(s * 0.025)))

    m2 = int(s * 0.23)
    draw.ellipse([m2, m2, s - m2, s - m2], fill=(17, 24, 39, 255), outline=(37, 99, 235, 255), width=max(2, int(s * 0.03)))

    m3 = int(s * 0.30)
    draw.ellipse([m3, m3, s - m3, s - m3], fill=(12, 74, 110, 255))

    m4 = int(s * 0.38)
    draw.ellipse([m4, m4, s - m4, s - m4], fill=(9, 13, 24, 255), outline=(56, 189, 248, 180), width=max(1, int(s * 0.015)))

    draw.ellipse([int(s * 0.36), int(s * 0.33), int(s * 0.49), int(s * 0.46)], fill=(224, 242, 254, 220))
    draw.ellipse([int(s * 0.54), int(s * 0.55), int(s * 0.62), int(s * 0.63)], fill=(129, 140, 248, 180))

    led_color = (34, 197, 94, 255) if active else (148, 163, 184, 255)
    led_r = max(3, int(s * 0.055))
    lx, ly = int(s * 0.78), int(s * 0.22)
    draw.ellipse([lx - led_r, ly - led_r, lx + led_r, ly + led_r], fill=led_color, outline=(15, 23, 42, 255), width=max(1, int(s * 0.015)))

    return img


def build_bgr_lut(brightness: float, contrast: float, gamma: float, temperature: float) -> np.ndarray | None:
    if abs(brightness) < 0.5 and abs(contrast) < 0.5 and abs(gamma) < 0.5 and abs(temperature) < 0.5:
        return None

    x = np.arange(256, dtype=np.float32) / 255.0

    if abs(gamma) >= 0.5:
        g_exp = 2.0 ** (-gamma / 65.0)
        x = np.power(np.clip(x, 0.0, 1.0), g_exp)

    c_factor = 1.0 + (contrast / 65.0)
    b_shift = brightness / 180.0
    x = (x - 0.5) * c_factor + 0.5 + b_shift

    t = temperature / 180.0
    b = np.clip((x - t * 0.85) * 255.0, 0.0, 255.0).astype(np.uint8)
    g = np.clip((x + t * 0.12) * 255.0, 0.0, 255.0).astype(np.uint8)
    r = np.clip((x + t * 0.85) * 255.0, 0.0, 255.0).astype(np.uint8)

    return np.stack([b, g, r], axis=1).reshape(1, 256, 3)


def build_sat_lut(saturation: float) -> np.ndarray | None:
    if abs(saturation) < 0.5:
        return None
    factor = max(0.0, 1.0 + saturation / 65.0)
    x = np.arange(256, dtype=np.float32)
    return np.clip((x - 128.0) * factor + 128.0, 0.0, 255.0).astype(np.uint8)


def build_shape_layout(out_w: int, out_h: int, fmt_name: str, rounded: bool) -> dict:
    ratio = 16 / 9
    kind = "rect"
    for name, r, k in FRAME_FORMATS:
        if name == fmt_name:
            ratio = r
            kind = k
            break

    is_full = kind == "rect" and abs(ratio - (out_w / out_h)) < 0.02
    if is_full:
        return {
            "is_full": True,
            "ratio": out_w / out_h,
            "kind": "rect",
            "x0": 0,
            "y0": 0,
            "box_w": out_w,
            "box_h": out_h,
            "mask": None,
        }

    pad = max(12, int(out_h * 0.03))
    avail_w = out_w - pad * 2
    avail_h = out_h - pad * 2

    if avail_w / avail_h > ratio:
        box_h = avail_h
        box_w = int(round(box_h * ratio))
    else:
        box_w = avail_w
        box_h = int(round(box_w / ratio))

    box_w = max(16, box_w - (box_w % 2))
    box_h = max(16, box_h - (box_h % 2))
    x0 = (out_w - box_w) // 2
    y0 = (out_h - box_h) // 2

    mask = None
    if kind == "circle":
        mask = np.zeros((box_h, box_w), dtype=np.uint8)
        radius = min(box_w, box_h) // 2
        cv2.circle(mask, (box_w // 2, box_h // 2), radius, 255, -1, lineType=cv2.LINE_AA)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    elif rounded:
        mask = np.zeros((box_h, box_w), dtype=np.uint8)
        r = max(12, min(box_w, box_h) // 14)
        cv2.rectangle(mask, (r, 0), (box_w - r, box_h), 255, -1)
        cv2.rectangle(mask, (0, r), (box_w, box_h - r), 255, -1)
        cv2.circle(mask, (r, r), r, 255, -1)
        cv2.circle(mask, (box_w - r, r), r, 255, -1)
        cv2.circle(mask, (r, box_h - r), r, 255, -1)
        cv2.circle(mask, (box_w - r, box_h - r), r, 255, -1)

    return {
        "is_full": False,
        "ratio": box_w / box_h,
        "kind": kind,
        "x0": x0,
        "y0": y0,
        "box_w": box_w,
        "box_h": box_h,
        "mask": mask,
    }


def build_crop_lens_remap(crop_w: int, crop_h: int, k_optico: float) -> tuple[np.ndarray, np.ndarray] | None:
    if abs(k_optico) < 0.005:
        return None

    rw = min(crop_w, 1280)
    rh = max(2, int(round(rw * (crop_h / max(1, crop_w)))))

    xs = np.linspace(-1.0, 1.0, rw, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, rh, dtype=np.float32)
    xn, yn = np.meshgrid(xs, ys)
    r2 = xn * xn + yn * yn

    k = float(np.clip(k_optico, -0.26, 0.20))
    if k > 0:
        scale = (1.0 + k * r2) / (1.0 + k * 2.0)
    else:
        edge_scale = 1.0 + k * 1.0
        scale = (1.0 + k * r2) / max(0.55, edge_scale)
        max_val = float(np.max(np.abs(xn * scale)))
        if max_val > 1.0:
            scale = scale / max_val

    map_x = ((xn * scale + 1.0) * 0.5 * (crop_w - 1)).astype(np.float32)
    map_y = ((yn * scale + 1.0) * 0.5 * (crop_h - 1)).astype(np.float32)
    np.clip(map_x, 0.0, crop_w - 1.0, out=map_x)
    np.clip(map_y, 0.0, crop_h - 1.0, out=map_y)

    map1, map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
    return map1, map2


def build_bokeh_masks(box_w: int, box_h: int, bokeh_level: int, use_gpu: bool) -> dict | None:
    if bokeh_level <= 0:
        return None

    strength = np.clip(bokeh_level / 100.0, 0.0, 1.0)
    xs = np.linspace(-1.0, 1.0, box_w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, box_h, dtype=np.float32)
    xn, yn = np.meshgrid(xs, ys)

    aspect = box_w / max(1, box_h)
    rx = 0.44 if aspect > 1.2 else 0.72
    ry = 0.74
    dist = np.sqrt((xn / rx) ** 2 + ((yn + 0.04) / ry) ** 2)

    inner = 0.72 - strength * 0.22
    outer = inner + 0.55
    alpha = np.clip((dist - inner) / max(0.15, outer - inner), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    alpha = np.clip(alpha * (0.45 + 0.55 * strength), 0.0, 1.0)

    alpha_u8 = (alpha * 255.0).astype(np.uint8)
    alpha_3 = np.repeat(alpha_u8[:, :, None], 3, axis=2)
    inv_3 = 255 - alpha_3

    if use_gpu and GPU_AVAILABLE:
        return {"gpu": True, "alpha": cv2.UMat(alpha_3), "inv": cv2.UMat(inv_3)}
    return {"gpu": False, "alpha": alpha_3, "inv": inv_3}


def apply_rcas_gpu(u_y: cv2.UMat, strength: float, rtx_detail: bool = False) -> None:
    """AMD FSR 1.0 RCAS (zero-halo) + micro-reconstrução opcional no modo RTX."""
    if strength <= 0.01:
        return
    u_min = cv2.erode(u_y, RCAS_CROSS)
    u_max = cv2.dilate(u_y, RCAS_CROSS)
    u_avg = cv2.blur(u_y, (3, 3))
    u_s = cv2.addWeighted(u_y, 1.0 + strength, u_avg, -strength, 0)
    if rtx_detail:
        u_wide = cv2.blur(u_y, (7, 7))
        u_s = cv2.addWeighted(u_s, 1.10, u_wide, -0.10, 0)
    u_s = cv2.max(u_s, u_min)
    u_s = cv2.min(u_s, u_max)
    cv2.copyTo(u_s, None, u_y)


def apply_rcas_cpu(y_plane: np.ndarray, strength: float, rtx_detail: bool = False) -> None:
    if strength <= 0.01:
        return
    y_min = cv2.erode(y_plane, RCAS_CROSS)
    y_max = cv2.dilate(y_plane, RCAS_CROSS)
    y_avg = cv2.blur(y_plane, (3, 3))
    y_s = cv2.addWeighted(y_plane, 1.0 + strength, y_avg, -strength, 0)
    if rtx_detail:
        y_wide = cv2.blur(y_plane, (7, 7))
        y_s = cv2.addWeighted(y_s, 1.10, y_wide, -0.10, 0)
    np.clip(y_s, y_min, y_max, out=y_plane)


class CameraEngine:
    """
    Base limpa e ultra rápida da v1.2 (~6,9 ms em Full HD na GPU!)
    + suporte opcional a AMD FSR (universal) e RTX Super-Res (exclusivo NVIDIA RTX).
    SEM interpolação óptica borrada — imagem 100% nítida e responsiva!
    """

    def __init__(self, on_status_change=None):
        self.on_status_change = on_status_change

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._cur_device: dict | None = None
        self._settings_open = False

        # GPU & Upscaling
        self.use_gpu = GPU_AVAILABLE
        self.upscale_engine = "off"  # "off" | "fsr" | "rtx"
        self.upscale_quality = UPSCALE_QUALITY_MODES[0]
        self.upscale_sharpness = 60

        # Enquadramento & Lente
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.mirror = False
        self.preview_active = True
        self.frame_format = "16:9 (Normal)"
        self.bg_style = "Preto"
        self.rounded_corners = True
        self.lens_distortion = 0.0
        self.lens_bokeh = 0

        # Cor & Limpeza
        self.bgr_lut_cpu: np.ndarray | None = None
        self.bgr_lut_gpu: cv2.UMat | None = None
        self.sat_lut: np.ndarray | None = None
        self.denoise_level = 0
        self.sharpen_level = 0

        # Flags de recálculo
        self._layout_dirty = True
        self._lens_dirty = True
        self._bokeh_dirty = True
        self._reset_temporal = True

        # Telemetria
        self.running = False
        self.cam_fps = 0.0
        self.out_fps = 0.0
        self.proc_ms = 0.0
        self.active_accel = f"GPU {GPU_NAME}" if GPU_AVAILABLE else "CPU"
        self.src_resolution = ""
        self.virtual_device = "OBS Virtual Camera"

        # Preview
        self._preview_lock = threading.Lock()
        self._latest_preview_rgb: np.ndarray | None = None
        self._preview_seq = 0

    def update_color_luts(self, brightness: float, contrast: float, gamma: float, temperature: float, saturation: float):
        lut = build_bgr_lut(brightness, contrast, gamma, temperature)
        self.bgr_lut_cpu = lut
        self.bgr_lut_gpu = cv2.UMat(lut) if (lut is not None and GPU_AVAILABLE) else None
        self.sat_lut = build_sat_lut(saturation)

    def mark_layout_dirty(self):
        self._layout_dirty = True
        self._lens_dirty = True
        self._bokeh_dirty = True
        self._reset_temporal = True

    def mark_lens_dirty(self):
        self._lens_dirty = True
        self._reset_temporal = True

    def mark_bokeh_dirty(self):
        self._bokeh_dirty = True

    def mark_motion_reset(self):
        self._reset_temporal = True

    def _emit_status(self, state: str, message: str):
        if self.on_status_change:
            self.on_status_change(state, message)

    def _compute_capture_resolution(self, out_w: int, out_h: int) -> tuple[int, int]:
        if self.upscale_engine in ("fsr", "rtx") and "Performance" in self.upscale_quality and out_w >= 1920:
            return 1280, 720
        return out_w, out_h

    def start(self, device: dict, width: int, height: int, fps: int):
        self.stop()
        self._stop_event.clear()
        self._cur_device = device
        self._layout_dirty = True
        self._lens_dirty = True
        self._bokeh_dirty = True
        self._reset_temporal = True
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(device, width, height, fps),
            daemon=True,
            name="ProCamVideoThread",
        )
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.5)
        self._thread = None
        self.running = False
        self.cam_fps = 0.0
        self.out_fps = 0.0
        self.proc_ms = 0.0
        with self._preview_lock:
            self._latest_preview_rgb = None
            self._preview_seq += 1

    def open_windows_properties(self) -> bool:
        dev = self._cur_device
        if dev is None or not self.running:
            return False
        if self._settings_open:
            return True

        def _worker():
            self._settings_open = True
            tmp_cap = None
            try:
                ctypes.windll.ole32.CoInitialize(0)
                if dev["api"] == cv2.CAP_DSHOW and self._cap is not None:
                    self._cap.set(cv2.CAP_PROP_SETTINGS, 1)
                else:
                    tmp_cap = cv2.VideoCapture(dev["dshow_index"], cv2.CAP_DSHOW)
                    if tmp_cap.isOpened():
                        tmp_cap.set(cv2.CAP_PROP_SETTINGS, 1)
            except Exception:
                pass
            finally:
                if tmp_cap is not None:
                    try:
                        tmp_cap.release()
                    except Exception:
                        pass
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass
                self._settings_open = False

        threading.Thread(target=_worker, daemon=True, name="ProCamPropsDialog").start()
        return True

    def get_preview_frame(self, last_seq: int) -> tuple[np.ndarray | None, int]:
        with self._preview_lock:
            if self._preview_seq == last_seq or self._latest_preview_rgb is None:
                return None, last_seq
            return self._latest_preview_rgb, self._preview_seq

    def _open_virtual_camera(self, out_w: int, out_h: int, target_fps: int):
        try:
            return pyvirtualcam.Camera(
                width=out_w,
                height=out_h,
                fps=target_fps,
                fmt=pyvirtualcam.PixelFormat.I420,
                backend="obs",
            )
        except Exception:
            return pyvirtualcam.Camera(
                width=out_w,
                height=out_h,
                fps=target_fps,
                fmt=pyvirtualcam.PixelFormat.I420,
            )

    def _run_loop(self, device: dict, out_w: int, out_h: int, target_fps: int):
        cam_name = device["name"]
        api = device["api"]
        cam_index = device["index"]
        api_label = device["api_label"]
        cap_w, cap_h = self._compute_capture_resolution(out_w, out_h)

        self._emit_status("connecting", f"Abrindo '{cam_name}' via {api_label} ({cap_w}x{cap_h} → {out_w}x{out_h})...")

        cap = None
        vcam = None
        grab_stop = threading.Event()
        grab_thread = None

        try:
            try:
                ctypes.windll.ole32.CoInitialize(0)
            except Exception:
                pass

            cap = cv2.VideoCapture(cam_index, api)
            if not cap.isOpened() and api == cv2.CAP_MSMF:
                cap = cv2.VideoCapture(device["dshow_index"], cv2.CAP_DSHOW)
                api = cv2.CAP_DSHOW
                api_label = "DSHOW"

            if not cap.isOpened():
                self._emit_status(
                    "error",
                    f"Não foi possível abrir '{cam_name}'. Verifique se outro app está travando a câmera.",
                )
                return

            if api == cv2.CAP_MSMF:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
                cap.set(cv2.CAP_PROP_FPS, target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                mjpg = cv2.VideoWriter_fourcc(*"MJPG")
                cap.set(cv2.CAP_PROP_FOURCC, mjpg)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
                cap.set(cv2.CAP_PROP_FOURCC, mjpg)
                cap.set(cv2.CAP_PROP_FPS, target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, test_frame = False, None
            for _ in range(15):
                if self._stop_event.is_set():
                    return
                ret, test_frame = cap.read()
                if ret and test_frame is not None and test_frame.size > 0:
                    break
                time.sleep(0.04)

            if not ret or test_frame is None:
                self._emit_status(
                    "error",
                    f"'{cam_name}' abriu mas não enviou imagem. Feche o NVIDIA Broadcast ou clique em Reconectar.",
                )
                return

            src_h, src_w = test_frame.shape[:2]
            self.src_resolution = f"{src_w}x{src_h}"
            self._cap = cap

            # Thread leitora assíncrona (igual v1.2 — zero fila, zero delay!)
            latest_lock = threading.Lock()
            latest_holder = {"frame": test_frame, "seq": 1, "alive": True}

            def _grabber():
                g_count = 0
                g_t0 = time.perf_counter()
                fails = 0
                while not grab_stop.is_set() and not self._stop_event.is_set():
                    ok, fr = cap.read()
                    if not ok or fr is None:
                        fails += 1
                        if fails > 60:
                            latest_holder["alive"] = False
                            break
                        time.sleep(0.004)
                        continue
                    fails = 0
                    with latest_lock:
                        latest_holder["frame"] = fr
                        latest_holder["seq"] += 1
                    g_count += 1
                    now_g = time.perf_counter()
                    dt_g = now_g - g_t0
                    if dt_g >= 0.5:
                        self.cam_fps = g_count / dt_g
                        g_count = 0
                        g_t0 = now_g

            grab_thread = threading.Thread(target=_grabber, daemon=True, name="ProCamGrabber")
            grab_thread.start()

            cv2.setNumThreads(min(6, os.cpu_count() or 4))
            if GPU_AVAILABLE:
                cv2.ocl.setUseOpenCL(True)

            # Buffers CPU pré-alocados (exatamente o pipeline rápido da v1.2!)
            out_buf = np.empty((out_h, out_w, 3), dtype=np.uint8)
            i420_buf = np.empty((out_h * 3 // 2, out_w), dtype=np.uint8)
            blur_bg_small = np.empty((36, 64, 3), dtype=np.uint8)
            prev_y = np.empty((out_h, out_w), dtype=np.uint8)
            diff_buf = np.empty((out_h, out_w), dtype=np.uint8)
            mask_buf = np.empty((out_h, out_w), dtype=np.uint8)
            blend_buf = np.empty((out_h, out_w), dtype=np.uint8)
            blur_y_buf = np.empty((out_h, out_w), dtype=np.uint8)

            # Preview mini-I420 (512x288)
            p_i420 = np.empty((PREVIEW_H * 3 // 2, PREVIEW_W), dtype=np.uint8)
            p_y = p_i420[:PREVIEW_H, :]
            p_uv_px = (PREVIEW_H // 2) * (PREVIEW_W // 2)
            p_uv_flat = p_i420[PREVIEW_H:, :].ravel()
            p_u = p_uv_flat[:p_uv_px].reshape(PREVIEW_H // 2, PREVIEW_W // 2)
            p_v = p_uv_flat[p_uv_px:].reshape(PREVIEW_H // 2, PREVIEW_W // 2)
            p_rgb_buf = np.empty((PREVIEW_H, PREVIEW_W, 3), dtype=np.uint8)

            y_plane = i420_buf[:out_h, :]
            uv_pixels = (out_h // 2) * (out_w // 2)
            uv_flat = i420_buf[out_h:, :].ravel()
            u_plane = uv_flat[:uv_pixels].reshape(out_h // 2, out_w // 2)
            v_plane = uv_flat[uv_pixels:].reshape(out_h // 2, out_w // 2)

            layout = build_shape_layout(out_w, out_h, self.frame_format, self.rounded_corners)
            box_w, box_h = layout["box_w"], layout["box_h"]
            fg_buf = np.empty((box_h, box_w, 3), dtype=np.uint8)
            fg_blur_buf = np.empty((box_h, box_w, 3), dtype=np.uint8)
            fg_tmp1 = np.empty((box_h, box_w, 3), dtype=np.uint8)
            fg_tmp2 = np.empty((box_h, box_w, 3), dtype=np.uint8)
            bokeh_small_w = max(48, box_w // 8)
            bokeh_small_h = max(48, box_h // 8)
            bokeh_small_buf = np.empty((bokeh_small_h, bokeh_small_w, 3), dtype=np.uint8)

            lens_maps = None
            last_crop_dims = (0, 0)
            bokeh_masks = None
            last_gpu_flag = self.use_gpu
            has_prev_y = False
            last_processed_seq = -1

            vcam = self._open_virtual_camera(out_w, out_h, target_fps)
            self.virtual_device = vcam.device
            self.running = True
            accel_txt = f"GPU {GPU_NAME}" if (self.use_gpu and GPU_AVAILABLE) else "CPU"
            self.active_accel = accel_txt
            up_tag = " • RTX Super-Res" if (self.upscale_engine == "rtx" and IS_RTX) else (" • AMD FSR" if self.upscale_engine == "fsr" else "")
            self._emit_status(
                "live",
                f"Transmitindo → {vcam.device} ({src_w}x{src_h}→{out_w}x{out_h} • {api_label} • {accel_txt}{up_tag})",
            )

            fps_counter = 0
            fps_t0 = time.perf_counter()
            last_preview_t = 0.0
            proc_ema = 0.0
            warmup_frames = 0

            while not self._stop_event.is_set():
                if not latest_holder["alive"]:
                    self._emit_status("error", f"Sinal perdido de '{cam_name}'. Clique em Reconectar.")
                    break

                with latest_lock:
                    frame = latest_holder["frame"]
                    cur_seq = latest_holder["seq"]

                use_gpu = bool(self.use_gpu and GPU_AVAILABLE)
                if use_gpu != last_gpu_flag:
                    last_gpu_flag = use_gpu
                    self._bokeh_dirty = True
                    self.active_accel = f"GPU {GPU_NAME}" if use_gpu else "CPU"

                # Base v1.2 pura: se ainda não veio frame novo da webcam, apenas reenvia o buffer pronto em 0.3 ms
                # sem nenhum borrão de interpolação!
                if cur_seq == last_processed_seq and not (self._layout_dirty or self._lens_dirty or self._bokeh_dirty):
                    vcam.send(i420_buf)
                    fps_counter += 1
                    now = time.perf_counter()
                    dt = now - fps_t0
                    if dt >= 0.5:
                        self.out_fps = fps_counter / dt
                        fps_counter = 0
                        fps_t0 = now
                    vcam.sleep_until_next_frame()
                    continue

                last_processed_seq = cur_seq
                t_proc_start = time.perf_counter()
                fh, fw = frame.shape[:2]

                if self._layout_dirty:
                    layout = build_shape_layout(out_w, out_h, self.frame_format, self.rounded_corners)
                    box_w, box_h = layout["box_w"], layout["box_h"]
                    fg_buf = np.empty((box_h, box_w, 3), dtype=np.uint8)
                    fg_blur_buf = np.empty((box_h, box_w, 3), dtype=np.uint8)
                    fg_tmp1 = np.empty((box_h, box_w, 3), dtype=np.uint8)
                    fg_tmp2 = np.empty((box_h, box_w, 3), dtype=np.uint8)
                    bokeh_small_w = max(48, box_w // 8)
                    bokeh_small_h = max(48, box_h // 8)
                    bokeh_small_buf = np.empty((bokeh_small_h, bokeh_small_w, 3), dtype=np.uint8)
                    self._layout_dirty = False
                    self._lens_dirty = True
                    self._bokeh_dirty = True
                    has_prev_y = False

                zoom = self.zoom
                pan_x = self.pan_x
                pan_y = self.pan_y
                mirror = self.mirror
                k_opt = self.lens_distortion
                bokeh_lvl = self.lens_bokeh
                bgr_lut_cpu = self.bgr_lut_cpu
                bgr_lut_gpu = self.bgr_lut_gpu
                sat_lut = self.sat_lut
                denoise = self.denoise_level
                sharpen = self.sharpen_level
                bg_style = self.bg_style

                up_engine = self.upscale_engine
                if up_engine == "rtx" and not IS_RTX:
                    up_engine = "fsr"
                is_rtx_mode = up_engine == "rtx"
                up_sharp = (self.upscale_sharpness / 100.0) * 1.05 if up_engine in ("fsr", "rtx") else 0.0

                if self._bokeh_dirty:
                    bokeh_masks = build_bokeh_masks(box_w, box_h, bokeh_lvl, use_gpu)
                    self._bokeh_dirty = False

                if self._reset_temporal:
                    has_prev_y = False
                    self._reset_temporal = False

                # 1. Recorte zero-copy na fonte
                target_ratio = layout["ratio"]
                src_ratio = fw / fh
                if src_ratio >= target_ratio:
                    base_h = float(fh)
                    base_w = base_h * target_ratio
                else:
                    base_w = float(fw)
                    base_h = base_w / target_ratio

                crop_w = max(2, min(fw, int(round(base_w / zoom))))
                crop_h = max(2, min(fh, int(round(base_h / zoom))))
                max_dx = fw - crop_w
                max_dy = fh - crop_h
                x1 = int(round((pan_x + 1.0) * 0.5 * max_dx))
                y1 = int(round((pan_y + 1.0) * 0.5 * max_dy))
                x1 = 0 if x1 < 0 else (max_dx if x1 > max_dx else x1)
                y1 = 0 if y1 < 0 else (max_dy if y1 > max_dy else y1)

                if mirror:
                    rx1 = fw - (x1 + crop_w)
                    cropped = frame[y1 : y1 + crop_h, rx1 : rx1 + crop_w]
                else:
                    cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]

                if self._lens_dirty or (crop_w, crop_h) != last_crop_dims:
                    lens_maps = build_crop_lens_remap(crop_w, crop_h, k_opt)
                    last_crop_dims = (crop_w, crop_h)
                    self._lens_dirty = False
                    has_prev_y = False

                if lens_maps is not None:
                    cropped = cv2.remap(cropped, lens_maps[0], lens_maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                resize_interp = cv2.INTER_CUBIC if (is_rtx_mode and cropped.shape[1] < box_w) else cv2.INTER_LINEAR

                # 2A. PIPELINE RÁPIDO NA GPU (v1.2 — ~6,9 ms!) + RCAS opcional
                if use_gpu:
                    u_fg = cv2.UMat(cropped)
                    if mirror:
                        u_fg = cv2.flip(u_fg, 1)
                    if cropped.shape[1] != box_w or cropped.shape[0] != box_h:
                        u_fg = cv2.resize(u_fg, (box_w, box_h), interpolation=resize_interp)

                    if bokeh_masks is not None and bokeh_masks["gpu"]:
                        k_blur = 5 + int((bokeh_lvl / 100.0) * 10)
                        if k_blur % 2 == 0:
                            k_blur += 1
                        u_sm = cv2.resize(u_fg, (bokeh_small_w, bokeh_small_h), interpolation=cv2.INTER_NEAREST)
                        u_sm = cv2.GaussianBlur(u_sm, (k_blur, k_blur), 0)
                        u_bl = cv2.resize(u_sm, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
                        u_t1 = cv2.multiply(u_fg, bokeh_masks["inv"], scale=1.0 / 255.0)
                        u_t2 = cv2.multiply(u_bl, bokeh_masks["alpha"], scale=1.0 / 255.0)
                        u_fg = cv2.add(u_t1, u_t2)

                    if bgr_lut_gpu is not None:
                        u_fg = cv2.LUT(u_fg, bgr_lut_gpu)

                    if layout["is_full"]:
                        u_i420 = cv2.cvtColor(u_fg, cv2.COLOR_BGR2YUV_I420)
                        if up_sharp > 0.01:
                            u_y = cv2.UMat(u_i420, (0, out_h), (0, out_w))
                            apply_rcas_gpu(u_y, up_sharp, rtx_detail=is_rtx_mode)
                        i420_buf[:] = u_i420.get()
                    else:
                        fg_cpu = u_fg.get()
                        x0, y0, shape_mask = layout["x0"], layout["y0"], layout["mask"]
                        if bg_style == "Desfoque (Blur)":
                            cv2.resize(frame, (64, 36), dst=blur_bg_small, interpolation=cv2.INTER_NEAREST)
                            if mirror:
                                cv2.flip(blur_bg_small, 1, dst=blur_bg_small)
                            cv2.GaussianBlur(blur_bg_small, (9, 9), 0, dst=blur_bg_small)
                            cv2.convertScaleAbs(blur_bg_small, alpha=0.58, beta=0, dst=blur_bg_small)
                            cv2.resize(blur_bg_small, (out_w, out_h), dst=out_buf, interpolation=cv2.INTER_LINEAR)
                        elif bg_style == "Cinza Escuro":
                            out_buf[:, :] = (24, 20, 17)
                        else:
                            out_buf.fill(0)
                        roi = out_buf[y0 : y0 + box_h, x0 : x0 + box_w]
                        if shape_mask is not None:
                            cv2.copyTo(fg_cpu, shape_mask, dst=roi)
                        else:
                            roi[:] = fg_cpu
                        cv2.cvtColor(out_buf, cv2.COLOR_BGR2YUV_I420, dst=i420_buf)
                        if up_sharp > 0.01:
                            apply_rcas_cpu(y_plane, up_sharp, rtx_detail=is_rtx_mode)

                # 2B. FALLBACK CPU
                else:
                    if mirror:
                        cropped = cv2.flip(cropped, 1)
                    if cropped.shape[1] != box_w or cropped.shape[0] != box_h:
                        cv2.resize(cropped, (box_w, box_h), dst=fg_buf, interpolation=resize_interp)
                        active_fg = fg_buf
                    else:
                        if bokeh_masks is not None or bgr_lut_cpu is not None or not layout["is_full"]:
                            fg_buf[:] = cropped
                            active_fg = fg_buf
                        else:
                            active_fg = cropped

                    if bokeh_masks is not None and not bokeh_masks["gpu"]:
                        k_blur = 5 + int((bokeh_lvl / 100.0) * 10)
                        if k_blur % 2 == 0:
                            k_blur += 1
                        cv2.resize(active_fg, (bokeh_small_w, bokeh_small_h), dst=bokeh_small_buf, interpolation=cv2.INTER_NEAREST)
                        cv2.GaussianBlur(bokeh_small_buf, (k_blur, k_blur), 0, dst=bokeh_small_buf)
                        cv2.resize(bokeh_small_buf, (box_w, box_h), dst=fg_blur_buf, interpolation=cv2.INTER_LINEAR)
                        cv2.multiply(active_fg, bokeh_masks["inv"], dst=fg_tmp1, scale=1.0 / 255.0)
                        cv2.multiply(fg_blur_buf, bokeh_masks["alpha"], dst=fg_tmp2, scale=1.0 / 255.0)
                        cv2.add(fg_tmp1, fg_tmp2, dst=fg_buf)
                        active_fg = fg_buf

                    if bgr_lut_cpu is not None:
                        cv2.LUT(active_fg, bgr_lut_cpu, dst=fg_buf)
                        active_fg = fg_buf

                    if layout["is_full"]:
                        cv2.cvtColor(active_fg, cv2.COLOR_BGR2YUV_I420, dst=i420_buf)
                    else:
                        x0, y0, shape_mask = layout["x0"], layout["y0"], layout["mask"]
                        if bg_style == "Desfoque (Blur)":
                            cv2.resize(frame, (64, 36), dst=blur_bg_small, interpolation=cv2.INTER_NEAREST)
                            if mirror:
                                cv2.flip(blur_bg_small, 1, dst=blur_bg_small)
                            cv2.GaussianBlur(blur_bg_small, (9, 9), 0, dst=blur_bg_small)
                            cv2.convertScaleAbs(blur_bg_small, alpha=0.58, beta=0, dst=blur_bg_small)
                            cv2.resize(blur_bg_small, (out_w, out_h), dst=out_buf, interpolation=cv2.INTER_LINEAR)
                        elif bg_style == "Cinza Escuro":
                            out_buf[:, :] = (24, 20, 17)
                        else:
                            out_buf.fill(0)
                        roi = out_buf[y0 : y0 + box_h, x0 : x0 + box_w]
                        if shape_mask is not None:
                            cv2.copyTo(active_fg, shape_mask, dst=roi)
                        else:
                            roi[:] = active_fg
                        cv2.cvtColor(out_buf, cv2.COLOR_BGR2YUV_I420, dst=i420_buf)

                    if up_sharp > 0.01:
                        apply_rcas_cpu(y_plane, up_sharp, rtx_detail=is_rtx_mode)

                # 3. Anti-granulado leve no I420 (exatamente igual v1.2 — só roda se > 0)
                if denoise > 0:
                    cv2.medianBlur(u_plane, 3, dst=u_plane)
                    cv2.medianBlur(v_plane, 3, dst=v_plane)
                    if denoise >= 55:
                        cv2.blur(u_plane, (3, 3), dst=u_plane)
                        cv2.blur(v_plane, (3, 3), dst=v_plane)
                    if has_prev_y:
                        thresh = int(8 + (denoise / 100.0) * 16)
                        prev_weight = 0.25 + (denoise / 100.0) * 0.45
                        cur_weight = 1.0 - prev_weight
                        cv2.absdiff(y_plane, prev_y, dst=diff_buf)
                        cv2.threshold(diff_buf, thresh, 255, cv2.THRESH_BINARY_INV, dst=mask_buf)
                        cv2.addWeighted(y_plane, cur_weight, prev_y, prev_weight, 0, dst=blend_buf)
                        cv2.copyTo(blend_buf, mask_buf, dst=y_plane)
                    prev_y[:] = y_plane
                    has_prev_y = True
                else:
                    has_prev_y = False

                # 4. Saturação LUT (~0.08 ms)
                if sat_lut is not None:
                    cv2.LUT(u_plane, sat_lut, dst=u_plane)
                    cv2.LUT(v_plane, sat_lut, dst=v_plane)

                # 5. Nitidez leve (se > 0)
                if sharpen > 0:
                    amount = (sharpen / 100.0) * 0.85
                    cv2.blur(y_plane, (3, 3), dst=blur_y_buf)
                    cv2.addWeighted(y_plane, 1.0 + amount, blur_y_buf, -amount, 0, dst=y_plane)

                # 6. Envio direto para OBS Virtual Camera
                vcam.send(i420_buf)

                t_proc_ms = (time.perf_counter() - t_proc_start) * 1000.0
                if warmup_frames < 5:
                    warmup_frames += 1
                    proc_ema = t_proc_ms
                else:
                    proc_ema = proc_ema * 0.85 + t_proc_ms * 0.15
                self.proc_ms = proc_ema

                # 7. Preview mini-I420 (~0.25 ms)
                now = time.perf_counter()
                if self.preview_active and (now - last_preview_t) >= 0.045:
                    last_preview_t = now
                    cv2.resize(y_plane, (PREVIEW_W, PREVIEW_H), dst=p_y, interpolation=cv2.INTER_LINEAR)
                    cv2.resize(u_plane, (PREVIEW_W // 2, PREVIEW_H // 2), dst=p_u, interpolation=cv2.INTER_NEAREST)
                    cv2.resize(v_plane, (PREVIEW_W // 2, PREVIEW_H // 2), dst=p_v, interpolation=cv2.INTER_NEAREST)
                    cv2.cvtColor(p_i420, cv2.COLOR_YUV2RGB_I420, dst=p_rgb_buf)
                    with self._preview_lock:
                        self._latest_preview_rgb = p_rgb_buf.copy()
                        self._preview_seq += 1

                fps_counter += 1
                dt = now - fps_t0
                if dt >= 0.5:
                    self.out_fps = fps_counter / dt
                    fps_counter = 0
                    fps_t0 = now

                vcam.sleep_until_next_frame()

        except Exception as exc:
            self._emit_status("error", f"Erro: {exc}")
        finally:
            grab_stop.set()
            if grab_thread and grab_thread.is_alive():
                grab_thread.join(timeout=2.0)
            self.running = False
            self._cap = None
            if vcam is not None:
                try:
                    vcam.close()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
            if self._stop_event.is_set():
                self._emit_status("stopped", "Transmissão parada")


# ---------------------------------------------------------------------------
# Design Tokens — Obsidian Cinema Studio + Optical Cyan Precision
# ---------------------------------------------------------------------------
PALETTE = {
    "bg_app": "#0A0B0F",
    "bg_surface": "#11131A",
    "bg_elevated": "#171B24",
    "bg_recessed": "#0D0F15",
    "bg_hover": "#1F2534",
    "border": "#1E2331",
    "border_strong": "#2C3448",
    "text_primary": "#F2F4F8",
    "text_secondary": "#929CB2",
    "text_muted": "#5E677D",
    "accent_cyan": "#38BDF8",
    "accent_cyan_dim": "#10283B",
    "accent_blue": "#2563EB",
    "accent_blue_hover": "#1D4ED8",
    "accent_violet": "#A78BFA",
    "live_green": "#4ADE80",
    "live_green_bg": "#0D2418",
    "live_green_border": "#1D5A39",
    "rtx_green": "#16A34A",
    "fsr_red": "#E11D48",
    "warn_amber": "#FBBF24",
    "warn_bg": "#2B210C",
    "warn_border": "#5A4214",
    "danger_red": "#F87171",
    "danger_bg": "#2C1418",
    "danger_border": "#5B252D",
    "teal_text": "#5EEAD4",
    "teal_bg": "#0E2A2A",
    "teal_hover": "#153D3D",
    "teal_border": "#1F5858",
}

STAGE_W = PREVIEW_W
STAGE_H = PREVIEW_H
STAGE_RADIUS = 12

LENS_SUBTITLES = {
    "padrao": "Original • Max FPS",
    "24mm": "Grande-angular 1x",
    "35mm": "Angular suave",
    "50mm": "Olho humano",
    "85mm": "Retrato & Bokeh",
    "135mm": "Teleobjetiva",
}

CLEAN_PRESETS = [
    ("Desligado", "0% / 0%", 0, 0),
    ("Leve (Dia)", "25% / 25%", 25, 25),
    ("Pouca Luz", "55% / 30%", 55, 30),
    ("Máx. Limpeza", "80% / 20%", 80, 20),
]

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"


def _apply_windows_dark_titlebar(window: tk.Misc, hex_caption: str = "#0A0B0F") -> None:
    """Aplica barra de título escura nativa no Windows 10/11 para integração sem cortes."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        dark_val = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 20, ctypes.byref(dark_val), ctypes.sizeof(dark_val)
        )
        # DWMWA_CAPTION_COLOR = 35 (formato COLORREF 0x00BBGGRR)
        h = hex_caption.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        colorref = ctypes.c_int((b << 16) | (g << 8) | r)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 35, ctypes.byref(colorref), ctypes.sizeof(colorref)
        )
        # DWMWA_BORDER_COLOR = 34
        border_ref = ctypes.c_int((0x31 << 16) | (0x23 << 8) | 0x1E)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 34, ctypes.byref(border_ref), ctypes.sizeof(border_ref)
        )
    except Exception:
        pass


def _build_rounded_corner_mask(width: int, height: int, radius: int) -> Image.Image:
    """Cria máscara alpha suave para arredondar os cantos do preview ao vivo."""
    scale = 2
    mask = Image.new("L", (width * scale, height * scale), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle(
        [0, 0, width * scale - 1, height * scale - 1],
        radius=radius * scale,
        fill=255,
    )
    return mask.resize((width, height), Image.Resampling.LANCZOS)


class ProCamStudioApp:
    """Novo painel estúdio widescreen para o ProCam (v1.4)."""

    def __init__(self, root: ctk.CTk, demo_mode: bool = False):
        self.root = root
        self.demo_mode = demo_mode

        self.root.title(f"{APP_NAME} v{APP_VERSION} — Estúdio de Câmera Virtual")
        self.root.configure(fg_color=PALETTE["bg_app"])
        self.root.resizable(False, False)

        ico_path = get_resource_path("procam.ico")
        if os.path.exists(ico_path):
            try:
                self.root.iconbitmap(ico_path)
            except Exception:
                pass

        self.cfg = load_config()
        self.cameras: list[dict] = []
        self.engine = CameraEngine(on_status_change=self._on_engine_status)

        self._last_preview_seq = -1
        self._photo_ref = None
        self._canvas_img_id = None
        self._drag_start: tuple[int, int, float, float] | None = None
        self._save_after_id = None
        self._tray_icon: pystray.Icon | None = None
        self._is_hidden_to_tray = False

        # Máscara e fundo pré-renderizados para cantos arredondados perfeitos no canvas
        self._stage_mask = _build_rounded_corner_mask(STAGE_W, STAGE_H, STAGE_RADIUS)
        self._stage_bg_img = Image.new("RGB", (STAGE_W, STAGE_H), (17, 19, 26))

        # Referências de controles interativos
        self._lens_cards: dict[str, ctk.CTkButton] = {}
        self._upscale_cards: dict[str, ctk.CTkButton] = {}
        self._color_preset_btns: dict[str, ctk.CTkButton] = {}
        self._clean_preset_btns: list[tuple[ctk.CTkButton, int, int]] = []
        self._tab_frames: dict[str, ctk.CTkFrame] = {}

        # Variáveis de estado (100% compatíveis com procam_config.json)
        self.var_camera = tk.StringVar()
        self.var_res = tk.StringVar()
        self.var_fps = tk.StringVar(value=f"{int(self.cfg['fps'])} FPS")
        self.var_use_gpu = tk.BooleanVar(value=bool(self.cfg.get("use_gpu", True)) and GPU_AVAILABLE)
        self.var_up_engine = tk.StringVar(value=str(self.cfg.get("upscale_engine", "off")))
        self.var_up_quality = tk.StringVar(value=str(self.cfg.get("upscale_quality", UPSCALE_QUALITY_MODES[0])))
        self.var_up_sharp = tk.DoubleVar(value=float(self.cfg.get("upscale_sharpness", 60)))

        self.var_lens_id = tk.StringVar(value=str(self.cfg.get("lens_id", "padrao")))
        self.var_lens_dist = tk.DoubleVar(value=float(self.cfg.get("lens_distortion", 0.0)) * 100.0)
        self.var_lens_bokeh = tk.DoubleVar(value=float(self.cfg.get("lens_bokeh", 0)))
        self.var_format = tk.StringVar(value=str(self.cfg.get("frame_format", "16:9 (Normal)")))
        self.var_bg_style = tk.StringVar(value=str(self.cfg.get("bg_style", "Preto")))
        self.var_rounded = tk.BooleanVar(value=bool(self.cfg.get("rounded_corners", True)))
        self.var_zoom = tk.DoubleVar(value=float(self.cfg["zoom"]))
        self.var_pan_x = tk.DoubleVar(value=float(self.cfg["pan_x"]))
        self.var_pan_y = tk.DoubleVar(value=float(self.cfg["pan_y"]))
        self.var_mirror = tk.BooleanVar(value=bool(self.cfg["mirror"]))
        self.var_preview = tk.BooleanVar(value=bool(self.cfg["show_preview"]))

        self.var_preset = tk.StringVar(value=str(self.cfg.get("color_preset", "Natural")))
        self.var_brightness = tk.DoubleVar(value=float(self.cfg.get("brightness", 0)))
        self.var_contrast = tk.DoubleVar(value=float(self.cfg.get("contrast", 0)))
        self.var_gamma = tk.DoubleVar(value=float(self.cfg.get("gamma", 0)))
        self.var_temp = tk.DoubleVar(value=float(self.cfg.get("temperature", 0)))
        self.var_sat = tk.DoubleVar(value=float(self.cfg.get("saturation", 0)))

        self.var_denoise = tk.DoubleVar(value=float(self.cfg.get("denoise", 0)))
        self.var_sharpen = tk.DoubleVar(value=float(self.cfg.get("sharpen", 0)))

        self._apply_engine_params()
        self._apply_color_params()
        self._build_ui()
        self._populate_cameras()
        _apply_windows_dark_titlebar(self.root, PALETTE["bg_app"])

        if not self.demo_mode:
            self.root.bind("<Unmap>", self._on_window_unmap)
            self.root.bind("<Map>", self._on_window_map)
            self.root.protocol("WM_DELETE_WINDOW", self.quit_app)
            self._start_tray_icon()
            self._ui_tick()
            self.root.after(150, self.start_camera)
        else:
            self._setup_demo_showcase()

    # -----------------------------------------------------------------------
    # Helpers de Componentes Visuais
    # -----------------------------------------------------------------------
    def _create_slider_row(
        self,
        parent: ctk.CTkFrame,
        label_text: str,
        var: tk.DoubleVar,
        from_: float,
        to: float,
        command,
        accent: str = PALETTE["accent_cyan"],
        default_val: float = 0.0,
        bold: bool = False,
        steps: int | None = None,
        pady_bottom: int = 8,
    ) -> ctk.CTkLabel:
        block = ctk.CTkFrame(parent, fg_color="transparent")
        block.pack(fill="x", pady=(0, pady_bottom))

        top = ctk.CTkFrame(block, fg_color="transparent")
        top.pack(fill="x", pady=(0, 3))

        ctk.CTkLabel(
            top,
            text=label_text,
            text_color=PALETTE["text_primary"] if bold else PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold" if bold else "normal"),
            anchor="w",
        ).pack(side="left")

        val_pill = ctk.CTkLabel(
            top,
            text="0",
            text_color=accent,
            fg_color=PALETTE["bg_elevated"],
            corner_radius=6,
            width=58,
            height=21,
            font=ctk.CTkFont(family=FONT_MONO, size=11, weight="bold"),
        )
        val_pill.pack(side="right")

        # Detalhe tátil: duplo clique na pílula de valor reseta o controle para o neutro
        def _reset_single(_event):
            var.set(default_val)
            command(default_val)

        val_pill.configure(cursor="hand2")
        val_pill.bind("<Double-Button-1>", _reset_single)

        slider_kwargs = dict(
            master=block,
            from_=from_,
            to=to,
            variable=var,
            command=command,
            height=15,
            corner_radius=8,
            button_corner_radius=8,
            button_length=2,
            fg_color="#23293A",
            progress_color=accent,
            button_color="#F1F5F9",
            button_hover_color="#FFFFFF",
        )
        if steps is not None:
            slider_kwargs["number_of_steps"] = steps

        slider = ctk.CTkSlider(**slider_kwargs)
        slider.pack(fill="x")
        return val_pill

    def _create_option_menu(
        self,
        parent: ctk.CTkFrame,
        variable: tk.StringVar,
        values: list[str],
        command,
        width: int = 160,
    ) -> ctk.CTkOptionMenu:
        return ctk.CTkOptionMenu(
            parent,
            variable=variable,
            values=values if values else ["Nenhuma câmera"],
            command=command,
            width=width,
            height=32,
            corner_radius=8,
            fg_color=PALETTE["bg_elevated"],
            button_color=PALETTE["bg_hover"],
            button_hover_color="#2A3246",
            dropdown_fg_color=PALETTE["bg_elevated"],
            dropdown_hover_color=PALETTE["accent_blue"],
            dropdown_text_color=PALETTE["text_primary"],
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=12),
            dropdown_font=ctk.CTkFont(family=FONT_UI, size=12),
        )

    # -----------------------------------------------------------------------
    # Construção da Interface Principal (Widescreen 2 Colunas)
    # -----------------------------------------------------------------------
    def _build_ui(self):
        # 1. TOP HEADER BAR
        header = ctk.CTkFrame(
            self.root,
            fg_color=PALETTE["bg_app"],
            corner_radius=0,
            height=54,
        )
        header.pack(fill="x", padx=18, pady=(12, 8))

        brand_left = ctk.CTkFrame(header, fg_color="transparent")
        brand_left.pack(side="left", fill="y")

        # Ícone óptico renderizado da engine
        icon_pil = render_procam_icon(64, active=True)
        self._brand_icon_ctk = ctk.CTkImage(light_image=icon_pil, dark_image=icon_pil, size=(28, 28))
        ctk.CTkLabel(brand_left, image=self._brand_icon_ctk, text="").pack(side="left", padx=(0, 9))

        ctk.CTkLabel(
            brand_left,
            text=APP_NAME,
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=17, weight="bold"),
        ).pack(side="left")

        ctk.CTkLabel(
            brand_left,
            text=f"v{APP_VERSION}",
            text_color=PALETTE["text_muted"],
            fg_color=PALETTE["bg_elevated"],
            corner_radius=6,
            width=36,
            height=20,
            font=ctk.CTkFont(family=FONT_MONO, size=10, weight="bold"),
        ).pack(side="left", padx=(7, 12))

        self.badge_frame = ctk.CTkFrame(
            brand_left,
            fg_color=PALETTE["warn_bg"],
            border_color=PALETTE["warn_border"],
            border_width=1,
            corner_radius=13,
        )
        self.badge_frame.pack(side="left", pady=2)
        self.lbl_badge = ctk.CTkLabel(
            self.badge_frame,
            text="●  INICIANDO...",
            text_color=PALETTE["warn_amber"],
            fg_color="transparent",
            font=ctk.CTkFont(family=FONT_UI, size=11, weight="bold"),
            height=20,
        )
        self.lbl_badge.pack(padx=11, pady=3)

        # Telemetria Monospace à Direita
        telemetry_box = ctk.CTkFrame(
            header,
            fg_color=PALETTE["bg_surface"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=10,
            height=32,
        )
        telemetry_box.pack(side="right", pady=1)

        self.lbl_tel_cam = self._add_telemetry_item(telemetry_box, "CAM", "0.0 fps", PALETTE["text_primary"])
        self._add_telemetry_sep(telemetry_box)
        self.lbl_tel_out = self._add_telemetry_item(telemetry_box, "SAÍDA", "0.0 fps", PALETTE["accent_cyan"])
        self._add_telemetry_sep(telemetry_box)
        self.lbl_tel_ms = self._add_telemetry_item(telemetry_box, "LAT", "0.0 ms", PALETTE["live_green"])

        # Linha divisória sutil abaixo do header
        ctk.CTkFrame(self.root, fg_color=PALETTE["border"], height=1, corner_radius=0).pack(fill="x", padx=18)

        # 2. WORKSPACE PRINCIPAL (2 COLUNAS)
        workspace = ctk.CTkFrame(self.root, fg_color="transparent")
        workspace.pack(fill="both", expand=True, padx=18, pady=(12, 16))
        workspace.grid_columnconfigure(0, weight=0)
        workspace.grid_columnconfigure(1, weight=1)
        workspace.grid_rowconfigure(0, weight=1)

        # -------------------- COLUNA ESQUERDA: STAGE + DOCK --------------------
        left_col = ctk.CTkFrame(workspace, fg_color="transparent", width=STAGE_W + 20)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        # Card do Viewfinder 16:9
        stage_card = ctk.CTkFrame(
            left_col,
            fg_color=PALETTE["bg_surface"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=14,
        )
        stage_card.pack(fill="x")

        stage_inner = ctk.CTkFrame(stage_card, fg_color=PALETTE["bg_surface"], corner_radius=12)
        stage_inner.pack(padx=9, pady=(9, 6))

        self.preview_canvas = tk.Canvas(
            stage_inner,
            width=STAGE_W,
            height=STAGE_H,
            bg=PALETTE["bg_surface"],
            highlightthickness=0,
            bd=0,
            cursor="fleur",
        )
        self.preview_canvas.pack()

        self.preview_canvas.bind("<MouseWheel>", self._on_preview_wheel)
        self.preview_canvas.bind("<ButtonPress-1>", self._on_preview_drag_start)
        self.preview_canvas.bind("<B1-Motion>", self._on_preview_drag_move)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_preview_drag_end)
        self.preview_canvas.bind("<Double-Button-1>", lambda _e: self.reset_zoom())

        # Barra de HUD Óptico abaixo do Viewfinder
        hud_bar = ctk.CTkFrame(stage_card, fg_color="transparent")
        hud_bar.pack(fill="x", padx=12, pady=(0, 9))

        self.lbl_stage_hud = ctk.CTkLabel(
            hud_bar,
            text="Padrão  •  1.00x  •  16:9  •  1080p 60fps",
            text_color=PALETTE["accent_cyan"],
            fg_color=PALETTE["bg_recessed"],
            corner_radius=6,
            height=22,
            padx=9,
            font=ctk.CTkFont(family=FONT_MONO, size=11),
        )
        self.lbl_stage_hud.pack(side="left")

        ctk.CTkLabel(
            hud_bar,
            text="Scroll: Zoom  •  Arrastar: Pan  •  2× Clique: Padrão",
            text_color=PALETTE["text_muted"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
        ).pack(side="right")

        # Dock de Ações Rápidas
        dock_card = ctk.CTkFrame(
            left_col,
            fg_color=PALETTE["bg_surface"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=12,
        )
        dock_card.pack(fill="x", pady=(10, 8))

        dock_row = ctk.CTkFrame(dock_card, fg_color="transparent")
        dock_row.pack(fill="x", padx=10, pady=10)

        self.btn_win_props = ctk.CTkButton(
            dock_row,
            text="⚙  Propriedades (Windows)",
            command=self.open_camera_properties,
            height=36,
            corner_radius=9,
            fg_color=PALETTE["accent_blue"],
            hover_color=PALETTE["accent_blue_hover"],
            text_color="#FFFFFF",
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
        )
        self.btn_win_props.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.btn_reset = ctk.CTkButton(
            dock_row,
            text="↺  Padrão",
            command=self.reset_zoom,
            width=92,
            height=36,
            corner_radius=9,
            fg_color=PALETTE["bg_elevated"],
            hover_color=PALETTE["bg_hover"],
            border_color=PALETTE["border_strong"],
            border_width=1,
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
        )
        self.btn_reset.pack(side="left", padx=(0, 8))

        self.btn_preview_quick = ctk.CTkButton(
            dock_row,
            text="●  Preview",
            command=self._toggle_preview_quick,
            width=98,
            height=36,
            corner_radius=9,
            fg_color=PALETTE["bg_elevated"],
            hover_color=PALETTE["bg_hover"],
            border_color=PALETTE["border_strong"],
            border_width=1,
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
        )
        self.btn_preview_quick.pack(side="left", padx=(0, 8))

        self.btn_tray = ctk.CTkButton(
            dock_row,
            text="⬇  Bandeja",
            command=self.hide_to_tray,
            width=96,
            height=36,
            corner_radius=9,
            fg_color=PALETTE["teal_bg"],
            hover_color=PALETTE["teal_hover"],
            border_color=PALETTE["teal_border"],
            border_width=1,
            text_color=PALETTE["teal_text"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
        )
        self.btn_tray.pack(side="left", padx=(0, 8))

        self.btn_toggle = ctk.CTkButton(
            dock_row,
            text="■  Parar",
            command=self.toggle_camera,
            width=92,
            height=36,
            corner_radius=9,
            fg_color=PALETTE["danger_bg"],
            hover_color="#3E1B21",
            border_color=PALETTE["danger_border"],
            border_width=1,
            text_color=PALETTE["danger_red"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
        )
        self.btn_toggle.pack(side="left")

        # Linha de Status de Saída
        status_row = ctk.CTkFrame(left_col, fg_color="transparent")
        status_row.pack(fill="x", padx=2)

        self.lbl_status_dot = ctk.CTkLabel(
            status_row,
            text="●",
            text_color=PALETTE["warn_amber"],
            font=ctk.CTkFont(family=FONT_UI, size=10),
        )
        self.lbl_status_dot.pack(side="left", padx=(0, 6))

        self.lbl_status = ctk.CTkLabel(
            status_row,
            text="Selecione 'OBS Virtual Camera' no Discord, Meet, Zoom ou Navegador.",
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
        )
        self.lbl_status.pack(side="left", fill="x", expand=True)

        # -------------------- COLUNA DIREITA: INSPETOR --------------------
        inspector = ctk.CTkFrame(
            workspace,
            fg_color=PALETTE["bg_surface"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=14,
            width=418,
        )
        inspector.grid(row=0, column=1, sticky="nsew")
        inspector.pack_propagate(False)

        # Navegação segmentada limpa no topo do inspetor
        nav_wrap = ctk.CTkFrame(inspector, fg_color="transparent")
        nav_wrap.pack(fill="x", padx=12, pady=(12, 10))

        self.nav_tabs = ctk.CTkSegmentedButton(
            nav_wrap,
            values=["Lentes", "FSR / RTX", "Formato", "Cores", "Limpeza"],
            command=self._switch_tab,
            height=34,
            corner_radius=9,
            border_width=3,
            fg_color=PALETTE["bg_recessed"],
            selected_color=PALETTE["accent_blue"],
            selected_hover_color=PALETTE["accent_blue_hover"],
            unselected_color=PALETTE["bg_recessed"],
            unselected_hover_color=PALETTE["bg_elevated"],
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
        )
        self.nav_tabs.pack(fill="x")

        ctk.CTkFrame(inspector, fg_color=PALETTE["border"], height=1, corner_radius=0).pack(fill="x", padx=12)

        # Container dos painéis do inspetor
        self.panel_container = ctk.CTkFrame(inspector, fg_color="transparent")
        self.panel_container.pack(fill="both", expand=True, padx=14, pady=12)

        self._build_tab_lentes()
        self._build_tab_upscale()
        self._build_tab_formato()
        self._build_tab_cores()
        self._build_tab_limpeza()

        self.nav_tabs.set("Lentes")
        self._switch_tab("Lentes")

        # Estado visual inicial
        self._draw_stage_placeholder(
            title="Iniciando ProCam Studio",
            subtitle="Preparando captura de baixa latência...",
            accent=PALETTE["warn_amber"],
        )
        self._refresh_lens_ui()
        self._refresh_upscale_ui()
        self._refresh_color_preset_ui()
        self._refresh_clean_preset_ui()
        self._refresh_preview_button_ui()
        self._update_all_labels()

    def _add_telemetry_item(self, parent: ctk.CTkFrame, label: str, value: str, color: str) -> ctk.CTkLabel:
        cell = ctk.CTkFrame(parent, fg_color="transparent")
        cell.pack(side="left", padx=10, pady=4)
        ctk.CTkLabel(
            cell,
            text=label,
            text_color=PALETTE["text_muted"],
            font=ctk.CTkFont(family=FONT_MONO, size=10, weight="bold"),
        ).pack(side="left", padx=(0, 5))
        lbl_val = ctk.CTkLabel(
            cell,
            text=value,
            text_color=color,
            font=ctk.CTkFont(family=FONT_MONO, size=11, weight="bold"),
            width=56,
            anchor="e",
        )
        lbl_val.pack(side="left")
        return lbl_val

    def _add_telemetry_sep(self, parent: ctk.CTkFrame) -> None:
        ctk.CTkFrame(parent, fg_color=PALETTE["border"], width=1, height=16, corner_radius=0).pack(side="left", pady=6)

    def _switch_tab(self, tab_name: str):
        for name, frame in self._tab_frames.items():
            if name == tab_name:
                frame.pack(fill="both", expand=True)
            else:
                frame.pack_forget()

    # -----------------------------------------------------------------------
    # ABA 1: LENTES ÓPTICAS (mm)
    # -----------------------------------------------------------------------
    def _build_tab_lentes(self):
        tab = ctk.CTkFrame(self.panel_container, fg_color="transparent")
        self._tab_frames["Lentes"] = tab

        hdr = ctk.CTkFrame(tab, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            hdr,
            text="Perfil de lente óptica",
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=13, weight="bold"),
        ).pack(side="left")
        ctk.CTkLabel(
            hdr,
            text="2× clique no valor p/ resetar",
            text_color=PALETTE["text_muted"],
            font=ctk.CTkFont(family=FONT_UI, size=10),
        ).pack(side="right")

        # Grid 3x2 de lentes táteis
        lens_grid = ctk.CTkFrame(tab, fg_color="transparent")
        lens_grid.pack(fill="x", pady=(0, 10))
        for col in range(3):
            lens_grid.grid_columnconfigure(col, weight=1, uniform="lens_col")

        for idx, (lid, short_lbl, _title, _desc, _z, _k, _bk) in enumerate(LENS_PROFILES):
            r, c = divmod(idx, 3)
            sub = LENS_SUBTITLES.get(lid, "")
            btn = ctk.CTkButton(
                lens_grid,
                text=f"{short_lbl}\n{sub}",
                command=lambda x=lid: self.select_lens(x),
                height=44,
                corner_radius=10,
                fg_color=PALETTE["bg_elevated"],
                hover_color=PALETTE["bg_hover"],
                border_color=PALETTE["border"],
                border_width=1,
                text_color=PALETTE["text_primary"],
                font=ctk.CTkFont(family=FONT_UI, size=11, weight="bold"),
            )
            pad_r = 0 if c == 2 else 6
            pad_b = 0 if r == 1 else 6
            btn.grid(row=r, column=c, sticky="ew", padx=(0, pad_r), pady=(0, pad_b))
            self._lens_cards[lid] = btn

        # Card editorial da lente ativa
        info_card = ctk.CTkFrame(
            tab,
            fg_color=PALETTE["bg_recessed"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=10,
        )
        info_card.pack(fill="x", pady=(0, 12))

        self.lbl_lens_title = ctk.CTkLabel(
            info_card,
            text="",
            text_color=PALETTE["accent_cyan"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
            anchor="w",
        )
        self.lbl_lens_title.pack(fill="x", padx=12, pady=(9, 2))

        self.lbl_lens_desc = ctk.CTkLabel(
            info_card,
            text="",
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
            justify="left",
            wraplength=360,
        )
        self.lbl_lens_desc.pack(fill="x", padx=12, pady=(0, 9))

        # Sliders ópticos
        self.lbl_bokeh_val = self._create_slider_row(
            tab, "Desfoque de fundo (Bokeh)", self.var_lens_bokeh, 0, 100, self._on_bokeh_slider,
            accent=PALETTE["accent_cyan"], default_val=0.0, bold=True, steps=100,
        )
        self.lbl_dist_val = self._create_slider_row(
            tab, "Perspectiva óptica", self.var_lens_dist, -24, 16, self._on_lens_dist_slider,
            accent=PALETTE["accent_violet"], default_val=0.0, steps=40,
        )
        self.lbl_lens_zoom_val = self._create_slider_row(
            tab, "Zoom da lente", self.var_zoom, 1.0, 4.0, self._on_frame_slider,
            accent="#60A5FA", default_val=1.0,
        )

        # Rodapé de aceleração GPU
        gpu_pill = ctk.CTkFrame(
            tab,
            fg_color=PALETTE["live_green_bg"] if GPU_AVAILABLE else PALETTE["bg_recessed"],
            border_color=PALETTE["live_green_border"] if GPU_AVAILABLE else PALETTE["border"],
            border_width=1,
            corner_radius=9,
        )
        gpu_pill.pack(fill="x", side="bottom", pady=(4, 0))
        gpu_txt = (
            f"●  Aceleração GPU OpenCL ativa ({GPU_NAME}) — ~6 ms em Full HD"
            if GPU_AVAILABLE
            else "●  Modo CPU otimizado em execução"
        )
        ctk.CTkLabel(
            gpu_pill,
            text=gpu_txt,
            text_color=PALETTE["live_green"] if GPU_AVAILABLE else PALETTE["text_secondary"],
            fg_color="transparent",
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
            height=20,
        ).pack(fill="x", padx=11, pady=5)

    # -----------------------------------------------------------------------
    # ABA 2: FSR / RTX SUPER-RESOLUÇÃO
    # -----------------------------------------------------------------------
    def _build_tab_upscale(self):
        tab = ctk.CTkFrame(self.panel_container, fg_color="transparent")
        self._tab_frames["FSR / RTX"] = tab

        # Banner de hardware detectado
        hw_bg = PALETTE["live_green_bg"] if IS_RTX else (PALETTE["accent_cyan_dim"] if GPU_AVAILABLE else PALETTE["bg_recessed"])
        hw_border = PALETTE["live_green_border"] if IS_RTX else (PALETTE["border_strong"] if GPU_AVAILABLE else PALETTE["border"])
        hw_fg = PALETTE["live_green"] if IS_RTX else (PALETTE["accent_cyan"] if GPU_AVAILABLE else PALETTE["text_secondary"])
        hw_txt = (
            f"✔  NVIDIA {GPU_NAME} detectada — AMD FSR e RTX Super-Res prontos"
            if IS_RTX
            else (
                f"✔  GPU {GPU_NAME} detectada — AMD FSR disponível (RTX requer NVIDIA RTX)"
                if GPU_AVAILABLE
                else "CPU detectada — AMD FSR em software (RTX requer NVIDIA RTX)"
            )
        )

        hw_banner = ctk.CTkFrame(tab, fg_color=hw_bg, border_color=hw_border, border_width=1, corner_radius=10)
        hw_banner.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            hw_banner,
            text=hw_txt,
            text_color=hw_fg,
            fg_color="transparent",
            font=ctk.CTkFont(family=FONT_UI, size=11, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=362,
        ).pack(fill="x", padx=11, pady=8)

        ctk.CTkLabel(
            tab,
            text="Motor de reconstrução",
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=13, weight="bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        up_grid = ctk.CTkFrame(tab, fg_color="transparent")
        up_grid.pack(fill="x", pady=(0, 12))
        for col in range(3):
            up_grid.grid_columnconfigure(col, weight=1, uniform="up_col")

        for idx, (uid, short_lbl, _title, _desc) in enumerate(UPSCALE_ENGINES):
            disabled = uid == "rtx" and not IS_RTX
            lbl = short_lbl if not disabled else "RTX\n(Requer RTX)"
            btn = ctk.CTkButton(
                up_grid,
                text=lbl,
                command=(lambda x=uid: self.select_upscale_engine(x)) if not disabled else None,
                height=44,
                corner_radius=10,
                fg_color=PALETTE["bg_recessed"] if disabled else PALETTE["bg_elevated"],
                hover_color=PALETTE["bg_recessed"] if disabled else PALETTE["bg_hover"],
                border_color=PALETTE["border"],
                border_width=1,
                text_color=PALETTE["text_muted"] if disabled else PALETTE["text_primary"],
                state="disabled" if disabled else "normal",
                font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
            )
            btn.grid(row=0, column=idx, sticky="ew", padx=(0, 0 if idx == 2 else 6))
            self._upscale_cards[uid] = btn

        # Info do modo selecionado
        up_info = ctk.CTkFrame(
            tab,
            fg_color=PALETTE["bg_recessed"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=10,
        )
        up_info.pack(fill="x", pady=(0, 14))

        self.lbl_up_title = ctk.CTkLabel(
            up_info,
            text="",
            text_color=PALETTE["accent_cyan"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
            anchor="w",
            wraplength=360,
            justify="left",
        )
        self.lbl_up_title.pack(fill="x", padx=12, pady=(9, 2))

        self.lbl_up_desc = ctk.CTkLabel(
            up_info,
            text="",
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
            wraplength=360,
            justify="left",
        )
        self.lbl_up_desc.pack(fill="x", padx=12, pady=(0, 9))

        # Perfil de qualidade / performance
        ctk.CTkLabel(
            tab,
            text="Perfil de captura",
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=12),
            anchor="w",
        ).pack(fill="x", pady=(0, 5))

        if self.var_up_quality.get() not in UPSCALE_QUALITY_MODES:
            self.var_up_quality.set(UPSCALE_QUALITY_MODES[0])

        self.cmb_up_quality = self._create_option_menu(
            tab,
            self.var_up_quality,
            UPSCALE_QUALITY_MODES,
            command=lambda _v: self._on_upscale_quality_changed(),
            width=380,
        )
        self.cmb_up_quality.pack(fill="x", pady=(0, 14))

        # Slider de intensidade RCAS
        self.lbl_up_sharp = self._create_slider_row(
            tab, "Intensidade da reconstrução (RCAS)", self.var_up_sharp, 0, 100, self._on_upscale_slider,
            accent=PALETTE["live_green"], default_val=60.0, bold=True, steps=100,
        )

        ctk.CTkLabel(
            tab,
            text="Pipeline limpo sem interpolação borrada. FSR e RTX aplicam reconstrução RCAS zero-halo diretamente na GPU.",
            text_color=PALETTE["text_muted"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
            justify="left",
            wraplength=375,
        ).pack(fill="x", side="bottom", pady=(6, 0))

    # -----------------------------------------------------------------------
    # ABA 3: FORMATO, CÂMERA & ENQUADRAMENTO
    # -----------------------------------------------------------------------
    def _build_tab_formato(self):
        tab = ctk.CTkFrame(self.panel_container, fg_color="transparent")
        self._tab_frames["Formato"] = tab

        # Câmera de entrada
        ctk.CTkLabel(
            tab,
            text="Dispositivo de entrada",
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11, weight="bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 3))

        cam_row = ctk.CTkFrame(tab, fg_color="transparent")
        cam_row.pack(fill="x", pady=(0, 7))
        self.cmb_camera = self._create_option_menu(
            cam_row,
            self.var_camera,
            ["Detectando câmeras..."],
            command=lambda _v: self._on_device_setting_changed(),
            width=336,
        )
        self.cmb_camera.configure(height=30)
        self.cmb_camera.pack(side="left", fill="x", expand=True, padx=(0, 6))

        ctk.CTkButton(
            cam_row,
            text="↻",
            command=self._refresh_cameras_and_reconnect,
            width=34,
            height=30,
            corner_radius=8,
            fg_color=PALETTE["bg_elevated"],
            hover_color=PALETTE["bg_hover"],
            border_color=PALETTE["border_strong"],
            border_width=1,
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=14, weight="bold"),
        ).pack(side="right")

        # Resolução & FPS lado a lado
        qual_grid = ctk.CTkFrame(tab, fg_color="transparent")
        qual_grid.pack(fill="x", pady=(0, 7))
        qual_grid.grid_columnconfigure(0, weight=7)
        qual_grid.grid_columnconfigure(1, weight=3)

        ctk.CTkLabel(
            qual_grid, text="Resolução de saída", text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11), anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=(0, 2))
        ctk.CTkLabel(
            qual_grid, text="Taxa (FPS)", text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11), anchor="w",
        ).grid(row=0, column=1, sticky="w", padx=(8, 0), pady=(0, 2))

        res_labels = [r[0] for r in RESOLUTIONS]
        current_res_label = res_labels[0]
        for label, rw, rh in RESOLUTIONS:
            if rw == self.cfg["width"] and rh == self.cfg["height"]:
                current_res_label = label
                break
        self.var_res.set(current_res_label)

        self.cmb_res = self._create_option_menu(
            qual_grid, self.var_res, res_labels,
            command=lambda _v: self._on_device_setting_changed(), width=250,
        )
        self.cmb_res.configure(height=30)
        self.cmb_res.grid(row=1, column=0, sticky="ew")

        self.cmb_fps = self._create_option_menu(
            qual_grid, self.var_fps, [f"{f} FPS" for f in FPS_OPTIONS],
            command=lambda _v: self._on_device_setting_changed(), width=110,
        )
        self.cmb_fps.configure(height=30)
        self.cmb_fps.grid(row=1, column=1, sticky="ew", padx=(8, 0))

        # Formato & Fundo lado a lado
        fmt_grid = ctk.CTkFrame(tab, fg_color="transparent")
        fmt_grid.pack(fill="x", pady=(0, 8))
        fmt_grid.grid_columnconfigure(0, weight=6)
        fmt_grid.grid_columnconfigure(1, weight=4)

        ctk.CTkLabel(
            fmt_grid, text="Formato do quadro", text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11), anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=(0, 2))
        ctk.CTkLabel(
            fmt_grid, text="Fundo da moldura", text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11), anchor="w",
        ).grid(row=0, column=1, sticky="w", padx=(8, 0), pady=(0, 2))

        fmt_labels = [f[0] for f in FRAME_FORMATS]
        if self.var_format.get() not in fmt_labels:
            self.var_format.set(fmt_labels[0])

        self.cmb_format = self._create_option_menu(
            fmt_grid, self.var_format, fmt_labels,
            command=lambda _v: self._on_format_change(), width=220,
        )
        self.cmb_format.configure(height=30)
        self.cmb_format.grid(row=1, column=0, sticky="ew")

        self.cmb_bg = self._create_option_menu(
            fmt_grid, self.var_bg_style, BG_STYLES,
            command=lambda _v: self._on_format_change(), width=140,
        )
        self.cmb_bg.configure(height=30)
        self.cmb_bg.grid(row=1, column=1, sticky="ew", padx=(8, 0))

        # Sliders de Enquadramento
        self.lbl_zoom_val = self._create_slider_row(
            tab, "Zoom digital", self.var_zoom, 1.0, 4.0, self._on_frame_slider,
            accent="#60A5FA", default_val=1.0, bold=True, pady_bottom=6,
        )
        self.lbl_x_val = self._create_slider_row(
            tab, "Deslocamento Horizontal (X)", self.var_pan_x, -1.0, 1.0, self._on_frame_slider,
            accent=PALETTE["text_secondary"], default_val=0.0, pady_bottom=6,
        )
        self.lbl_y_val = self._create_slider_row(
            tab, "Deslocamento Vertical (Y)", self.var_pan_y, -1.0, 1.0, self._on_frame_slider,
            accent=PALETTE["text_secondary"], default_val=0.0, pady_bottom=6,
        )

        # Switches em painel recolhido 2x2
        sw_card = ctk.CTkFrame(
            tab,
            fg_color=PALETTE["bg_recessed"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=10,
        )
        sw_card.pack(fill="x", side="bottom", pady=(2, 0))
        sw_card.grid_columnconfigure(0, weight=1)
        sw_card.grid_columnconfigure(1, weight=1)

        sw_style = dict(
            switch_width=34,
            switch_height=18,
            progress_color=PALETTE["accent_blue"],
            fg_color="#283044",
            button_color="#F2F4F8",
            button_hover_color="#FFFFFF",
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
        )

        ctk.CTkSwitch(
            sw_card, text="Espelhar imagem", variable=self.var_mirror,
            command=self._on_option_change, **sw_style,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 4))

        ctk.CTkSwitch(
            sw_card, text="Cantos arredondados", variable=self.var_rounded,
            command=self._on_format_change, **sw_style,
        ).grid(row=0, column=1, sticky="w", padx=8, pady=(8, 4))

        ctk.CTkSwitch(
            sw_card, text="Exibir preview", variable=self.var_preview,
            command=self._on_option_change, **sw_style,
        ).grid(row=1, column=0, sticky="w", padx=12, pady=(2, 8))

        if GPU_AVAILABLE:
            ctk.CTkSwitch(
                sw_card, text=f"GPU ({GPU_NAME[:14]})", variable=self.var_use_gpu,
                command=self._on_option_change, **sw_style,
            ).grid(row=1, column=1, sticky="w", padx=8, pady=(2, 8))

    # -----------------------------------------------------------------------
    # ABA 4: CORES & TONS
    # -----------------------------------------------------------------------
    def _build_tab_cores(self):
        tab = ctk.CTkFrame(self.panel_container, fg_color="transparent")
        self._tab_frames["Cores"] = tab

        hdr = ctk.CTkFrame(tab, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            hdr,
            text="Perfis de cor (LUT 1D)",
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=13, weight="bold"),
        ).pack(side="left")

        ctk.CTkButton(
            hdr,
            text="↺ Resetar cores",
            command=self.reset_colors,
            width=104,
            height=26,
            corner_radius=7,
            fg_color=PALETTE["bg_elevated"],
            hover_color=PALETTE["bg_hover"],
            border_color=PALETTE["border_strong"],
            border_width=1,
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11, weight="bold"),
        ).pack(side="right")

        # Presets 3x2
        preset_grid = ctk.CTkFrame(tab, fg_color="transparent")
        preset_grid.pack(fill="x", pady=(0, 12))
        for col in range(3):
            preset_grid.grid_columnconfigure(col, weight=1, uniform="col_p")

        for idx, pname in enumerate(COLOR_PRESETS.keys()):
            r, c = divmod(idx, 3)
            btn = ctk.CTkButton(
                preset_grid,
                text=pname,
                command=lambda p=pname: self._apply_color_preset(p),
                height=32,
                corner_radius=8,
                fg_color=PALETTE["bg_elevated"],
                hover_color=PALETTE["bg_hover"],
                border_color=PALETTE["border"],
                border_width=1,
                text_color=PALETTE["text_primary"],
                font=ctk.CTkFont(family=FONT_UI, size=11, weight="bold"),
            )
            btn.grid(row=r, column=c, sticky="ew", padx=(0, 0 if c == 2 else 6), pady=(0, 0 if r == 1 else 6))
            self._color_preset_btns[pname] = btn

        # Sliders de cor
        self.lbl_bright = self._create_slider_row(
            tab, "Brilho", self.var_brightness, -50, 50, self._on_color_slider,
            accent="#E2E8F0", default_val=0.0, steps=100,
        )
        self.lbl_contrast = self._create_slider_row(
            tab, "Contraste", self.var_contrast, -50, 50, self._on_color_slider,
            accent="#94A3B8", default_val=0.0, steps=100,
        )
        self.lbl_gamma = self._create_slider_row(
            tab, "Sombras / Gama", self.var_gamma, -50, 50, self._on_color_slider,
            accent=PALETTE["accent_cyan"], default_val=0.0, steps=100,
        )
        self.lbl_temp = self._create_slider_row(
            tab, "Temperatura", self.var_temp, -50, 50, self._on_color_slider,
            accent=PALETTE["warn_amber"], default_val=0.0, steps=100,
        )
        self.lbl_sat = self._create_slider_row(
            tab, "Saturação", self.var_sat, -50, 80, self._on_color_slider,
            accent=PALETTE["live_green"], default_val=0.0, steps=130,
        )

        ctk.CTkLabel(
            tab,
            text="Tabela LUT 1D processada na GPU (~0,9 ms em Full HD).",
            text_color=PALETTE["text_muted"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
        ).pack(fill="x", side="bottom", pady=(2, 0))

    # -----------------------------------------------------------------------
    # ABA 5: LIMPEZA & NITIDEZ
    # -----------------------------------------------------------------------
    def _build_tab_limpeza(self):
        tab = ctk.CTkFrame(self.panel_container, fg_color="transparent")
        self._tab_frames["Limpeza"] = tab

        ctk.CTkLabel(
            tab,
            text="Tratamento de imagem",
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=13, weight="bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 10))

        # Card Denoise
        denoise_card = ctk.CTkFrame(
            tab,
            fg_color=PALETTE["bg_recessed"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=10,
        )
        denoise_card.pack(fill="x", pady=(0, 10))
        dn_inner = ctk.CTkFrame(denoise_card, fg_color="transparent")
        dn_inner.pack(fill="x", padx=12, pady=10)

        self.lbl_denoise = self._create_slider_row(
            dn_inner, "Anti-granulado (Denoise)", self.var_denoise, 0, 100, self._on_clean_slider,
            accent=PALETTE["accent_cyan"], default_val=0.0, bold=True, steps=100,
        )
        ctk.CTkLabel(
            dn_inner,
            text="Remove ruído cromático e granulado em ambientes escuros com filtro temporal adaptativo (zero rastro).",
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
            justify="left",
            wraplength=355,
        ).pack(fill="x")

        # Card Sharpen
        sharp_card = ctk.CTkFrame(
            tab,
            fg_color=PALETTE["bg_recessed"],
            border_color=PALETTE["border"],
            border_width=1,
            corner_radius=10,
        )
        sharp_card.pack(fill="x", pady=(0, 14))
        sh_inner = ctk.CTkFrame(sharp_card, fg_color="transparent")
        sh_inner.pack(fill="x", padx=12, pady=10)

        self.lbl_sharpen = self._create_slider_row(
            sh_inner, "Nitidez (Luminância Y)", self.var_sharpen, 0, 100, self._on_clean_slider,
            accent=PALETTE["accent_violet"], default_val=0.0, bold=True, steps=100,
        )
        ctk.CTkLabel(
            sh_inner,
            text="Realça contornos apenas no canal de luminância (Y), preservando tons de pele limpos.",
            text_color=PALETTE["text_secondary"],
            font=ctk.CTkFont(family=FONT_UI, size=11),
            anchor="w",
            justify="left",
            wraplength=355,
        ).pack(fill="x")

        # Perfis rápidos 2x2
        ctk.CTkLabel(
            tab,
            text="Perfis rápidos",
            text_color=PALETTE["text_primary"],
            font=ctk.CTkFont(family=FONT_UI, size=12, weight="bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        clean_grid = ctk.CTkFrame(tab, fg_color="transparent")
        clean_grid.pack(fill="x")
        clean_grid.grid_columnconfigure(0, weight=1, uniform="cl_col")
        clean_grid.grid_columnconfigure(1, weight=1, uniform="cl_col")

        for idx, (title, sub, d_val, s_val) in enumerate(CLEAN_PRESETS):
            r, c = divmod(idx, 2)
            btn = ctk.CTkButton(
                clean_grid,
                text=f"{title}\n{sub}",
                command=lambda dv=d_val, sv=s_val: self._apply_clean_preset(dv, sv),
                height=44,
                corner_radius=9,
                fg_color=PALETTE["bg_elevated"],
                hover_color=PALETTE["bg_hover"],
                border_color=PALETTE["border"],
                border_width=1,
                text_color=PALETTE["text_primary"],
                font=ctk.CTkFont(family=FONT_UI, size=11, weight="bold"),
            )
            btn.grid(row=r, column=c, sticky="ew", padx=(0, 0 if c == 1 else 6), pady=(0, 0 if r == 1 else 6))
            self._clean_preset_btns.append((btn, d_val, s_val))

    # -----------------------------------------------------------------------
    # Renderização do Viewfinder 16:9 (Cantos Arredondados + Retículas Ópticas)
    # -----------------------------------------------------------------------
    def _draw_stage_placeholder(self, title: str, subtitle: str = "", accent: str = PALETTE["accent_cyan"], badge_text: str = ""):
        self._canvas_img_id = None
        c = self.preview_canvas
        c.delete("all")

        # Fundo arredondado via imagem composta limpa (zero serrilhado)
        bg_pil = Image.new("RGB", (STAGE_W, STAGE_H), (7, 9, 14))
        draw = ImageDraw.Draw(bg_pil)

        # Sutil vinheta/grade óptica de estúdio
        # Retículas nos 4 cantos do visor (estilo monitor de câmera profissional)
        m = 24
        arm = 18
        reticle_color = (38, 48, 68)
        # Superior esquerdo
        draw.line([(m, m), (m + arm, m)], fill=reticle_color, width=2)
        draw.line([(m, m), (m, m + arm)], fill=reticle_color, width=2)
        # Superior direito
        draw.line([(STAGE_W - m - arm, m), (STAGE_W - m, m)], fill=reticle_color, width=2)
        draw.line([(STAGE_W - m, m), (STAGE_W - m, m + arm)], fill=reticle_color, width=2)
        # Inferior esquerdo
        draw.line([(m, STAGE_H - m), (m + arm, STAGE_H - m)], fill=reticle_color, width=2)
        draw.line([(m, STAGE_H - m - arm), (m, STAGE_H - m)], fill=reticle_color, width=2)
        # Inferior direito
        draw.line([(STAGE_W - m - arm, STAGE_H - m), (STAGE_W - m, STAGE_H - m)], fill=reticle_color, width=2)
        draw.line([(STAGE_W - m, STAGE_H - m - arm), (STAGE_W - m, STAGE_H - m)], fill=reticle_color, width=2)

        # Cruz central muito discreta
        cx, cy = STAGE_W // 2, STAGE_H // 2
        cross_col = (24, 30, 44)
        draw.line([(cx - 12, cy), (cx - 4, cy)], fill=cross_col, width=1)
        draw.line([(cx + 4, cy), (cx + 12, cy)], fill=cross_col, width=1)
        draw.line([(cx, cy - 12), (cx, cy - 4)], fill=cross_col, width=1)
        draw.line([(cx, cy + 4), (cx, cy + 12)], fill=cross_col, width=1)

        # Anel de lente decorativo muito sutil ao fundo
        ring_r = 92
        draw.ellipse(
            [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
            outline=(18, 23, 35),
            width=1,
        )

        # Borda arredondada sutil do visor
        composed = self._stage_bg_img.copy()
        composed.paste(bg_pil, (0, 0), self._stage_mask)
        cdraw = ImageDraw.Draw(composed)
        cdraw.rounded_rectangle(
            [0, 0, STAGE_W - 1, STAGE_H - 1],
            radius=STAGE_RADIUS,
            outline=(30, 35, 49),
            width=1,
        )

        self._photo_ref = ImageTk.PhotoImage(image=composed)
        c.create_image(0, 0, anchor="nw", image=self._photo_ref)

        # Badge opcional no topo interno do visor
        if badge_text:
            c.create_text(
                cx,
                cy - 44,
                text=badge_text,
                fill=accent,
                font=(FONT_MONO, 9, "bold"),
                justify="center",
            )

        c.create_text(
            cx,
            cy - (12 if subtitle else 0),
            text=title,
            fill=PALETTE["text_primary"],
            font=(FONT_UI, 13, "bold"),
            width=STAGE_W - 80,
            justify="center",
        )

        if subtitle:
            c.create_text(
                cx,
                cy + 26,
                text=subtitle,
                fill=PALETTE["text_secondary"],
                font=(FONT_UI, 10),
                width=STAGE_W - 96,
                justify="center",
            )

    def _render_live_frame_to_stage(self, frame_rgb) -> None:
        img = Image.fromarray(frame_rgb)
        if img.size != (STAGE_W, STAGE_H):
            img = img.resize((STAGE_W, STAGE_H), Image.Resampling.BILINEAR)
        composed = self._stage_bg_img.copy()
        composed.paste(img, (0, 0), self._stage_mask)
        self._photo_ref = ImageTk.PhotoImage(image=composed)
        if self._canvas_img_id is None:
            self.preview_canvas.delete("all")
            self._canvas_img_id = self.preview_canvas.create_image(0, 0, anchor="nw", image=self._photo_ref)
        else:
            self.preview_canvas.itemconfig(self._canvas_img_id, image=self._photo_ref)

    # -----------------------------------------------------------------------
    # Lógica de FSR / RTX
    # -----------------------------------------------------------------------
    def select_upscale_engine(self, uid: str):
        if uid == "rtx" and not IS_RTX:
            return
        old_cap = self.engine._compute_capture_resolution(*self._get_selected_resolution())
        self.var_up_engine.set(uid)
        self._apply_engine_params()
        self._refresh_upscale_ui()
        self._update_all_labels()
        self._commit_save()
        new_cap = self.engine._compute_capture_resolution(*self._get_selected_resolution())
        if self.engine.running and new_cap != old_cap:
            self.start_camera()
        elif self.engine.running:
            self._update_live_badge()

    def _refresh_upscale_ui(self):
        active = self.var_up_engine.get()
        if active not in UPSCALE_BY_ID or (active == "rtx" and not IS_RTX):
            active = "off"
            self.var_up_engine.set(active)

        for uid, btn in self._upscale_cards.items():
            if uid == "rtx" and not IS_RTX:
                continue
            if uid == active:
                if uid == "rtx":
                    btn.configure(fg_color="#123120", hover_color="#173D28", border_color=PALETTE["live_green"], text_color="#FFFFFF")
                elif uid == "fsr":
                    btn.configure(fg_color="#35141E", hover_color="#431926", border_color=PALETTE["fsr_red"], text_color="#FFFFFF")
                else:
                    btn.configure(fg_color="#132544", hover_color="#1A325C", border_color=PALETTE["accent_cyan"], text_color="#FFFFFF")
            else:
                btn.configure(
                    fg_color=PALETTE["bg_elevated"],
                    hover_color=PALETTE["bg_hover"],
                    border_color=PALETTE["border"],
                    text_color=PALETTE["text_secondary"],
                )

        item = UPSCALE_BY_ID[active]
        title_col = PALETTE["live_green"] if active == "rtx" else (PALETTE["fsr_red"] if active == "fsr" else PALETTE["accent_cyan"])
        self.lbl_up_title.configure(text=item[2], text_color=title_col)
        self.lbl_up_desc.configure(text=item[3])

    def _on_upscale_quality_changed(self):
        self._apply_engine_params()
        self._commit_save()
        if self.engine.running and self.var_up_engine.get() in ("fsr", "rtx"):
            self.start_camera()

    def _on_upscale_slider(self, _val=None):
        self._apply_engine_params()
        self._update_all_labels()
        self._schedule_save()

    def _update_live_badge(self):
        up = self.var_up_engine.get()
        tag = " • RTX" if (up == "rtx" and IS_RTX) else (" • FSR" if up == "fsr" else "")
        self.badge_frame.configure(fg_color=PALETTE["live_green_bg"], border_color=PALETTE["live_green_border"])
        self.lbl_badge.configure(text=f"●  AO VIVO  •  {self.engine.active_accel}{tag}", text_color=PALETTE["live_green"])

    # -----------------------------------------------------------------------
    # Lógica de Lentes (mm)
    # -----------------------------------------------------------------------
    def select_lens(self, lens_id: str):
        profile = LENS_BY_ID.get(lens_id)
        if not profile:
            return
        lid, _short, _title, _desc, z_base, k_opt, bokeh_def = profile
        self.var_lens_id.set(lid)
        self.var_zoom.set(z_base)
        self.var_lens_dist.set(k_opt * 100.0)
        self.var_lens_bokeh.set(bokeh_def)
        if z_base <= 1.01:
            self.var_pan_x.set(0.0)
            self.var_pan_y.set(0.0)
        self._apply_engine_params()
        self.engine.mark_lens_dirty()
        self.engine.mark_bokeh_dirty()
        self._refresh_lens_ui()
        self._update_all_labels()
        self._schedule_save()

    def _refresh_lens_ui(self):
        active_id = self.var_lens_id.get()
        if active_id not in LENS_BY_ID:
            active_id = "padrao"
            self.var_lens_id.set(active_id)
        for lid, btn in self._lens_cards.items():
            if lid == active_id:
                btn.configure(
                    fg_color=PALETTE["accent_cyan_dim"],
                    hover_color="#15354E",
                    border_color=PALETTE["accent_cyan"],
                    text_color="#FFFFFF",
                )
            else:
                btn.configure(
                    fg_color=PALETTE["bg_elevated"],
                    hover_color=PALETTE["bg_hover"],
                    border_color=PALETTE["border"],
                    text_color=PALETTE["text_secondary"],
                )
        profile = LENS_BY_ID[active_id]
        self.lbl_lens_title.configure(text=profile[2])
        self.lbl_lens_desc.configure(text=profile[3])

    def _on_lens_dist_slider(self, _val=None):
        self._apply_engine_params()
        self.engine.mark_lens_dirty()
        self._update_all_labels()
        self._schedule_save()

    def _on_bokeh_slider(self, _val=None):
        self._apply_engine_params()
        self.engine.mark_bokeh_dirty()
        self._update_all_labels()
        self._schedule_save()

    # -----------------------------------------------------------------------
    # Câmeras, Resolução e Sincronização da Engine
    # -----------------------------------------------------------------------
    def _populate_cameras(self):
        if self.demo_mode:
            self.cameras = [{"name": "FHD Camera", "api": 0, "index": 0, "dshow_index": 0, "api_label": "MSMF"}]
        else:
            self.cameras = list_input_cameras()
        names = [d["name"] for d in self.cameras]
        self.cmb_camera.configure(values=names)

        target_name = self.cfg.get("camera_name", "")
        if target_name in names:
            self.var_camera.set(target_name)
        else:
            chosen = names[0]
            for n in names:
                if "nvidia" not in n.lower():
                    chosen = n
                    break
            self.var_camera.set(chosen)

    def _get_selected_device(self) -> dict:
        selected = self.var_camera.get()
        for dev in self.cameras:
            if dev["name"] == selected:
                return dev
        return self.cameras[0]

    def _get_selected_resolution(self) -> tuple[int, int]:
        selected = self.var_res.get()
        for label, rw, rh in RESOLUTIONS:
            if label == selected:
                return rw, rh
        return 1920, 1080

    def _get_selected_fps(self) -> int:
        try:
            return int(self.var_fps.get().split()[0])
        except Exception:
            return 60

    def _apply_engine_params(self):
        self.engine.use_gpu = bool(self.var_use_gpu.get()) and GPU_AVAILABLE
        self.engine.upscale_engine = self.var_up_engine.get()
        self.engine.upscale_quality = self.var_up_quality.get()
        self.engine.upscale_sharpness = int(round(self.var_up_sharp.get()))
        self.engine.zoom = round(float(self.var_zoom.get()), 3)
        self.engine.pan_x = round(float(self.var_pan_x.get()), 3)
        self.engine.pan_y = round(float(self.var_pan_y.get()), 3)
        self.engine.mirror = bool(self.var_mirror.get())
        self.engine.frame_format = self.var_format.get()
        self.engine.bg_style = self.var_bg_style.get()
        self.engine.rounded_corners = bool(self.var_rounded.get())
        self.engine.lens_distortion = round(float(self.var_lens_dist.get()) / 100.0, 4)
        self.engine.lens_bokeh = int(round(self.var_lens_bokeh.get()))
        self.engine.denoise_level = int(round(self.var_denoise.get()))
        self.engine.sharpen_level = int(round(self.var_sharpen.get()))
        self.engine.preview_active = bool(self.var_preview.get()) and not self._is_hidden_to_tray

    def _apply_color_params(self):
        self.engine.update_color_luts(
            self.var_brightness.get(),
            self.var_contrast.get(),
            self.var_gamma.get(),
            self.var_temp.get(),
            self.var_sat.get(),
        )

    def _schedule_save(self):
        if self.demo_mode:
            return
        if self._save_after_id is not None:
            self.root.after_cancel(self._save_after_id)
        self._save_after_id = self.root.after(400, self._commit_save)

    def _commit_save(self):
        if self.demo_mode:
            return
        self._save_after_id = None
        dev = self._get_selected_device()
        rw, rh = self._get_selected_resolution()
        self.cfg.update(
            {
                "camera_name": dev["name"],
                "width": rw,
                "height": rh,
                "fps": self._get_selected_fps(),
                "use_gpu": bool(self.var_use_gpu.get()),
                "upscale_engine": self.var_up_engine.get(),
                "upscale_quality": self.var_up_quality.get(),
                "upscale_sharpness": int(round(self.var_up_sharp.get())),
                "lens_id": self.var_lens_id.get(),
                "lens_distortion": round(float(self.var_lens_dist.get()) / 100.0, 4),
                "lens_bokeh": int(round(self.var_lens_bokeh.get())),
                "frame_format": self.var_format.get(),
                "bg_style": self.var_bg_style.get(),
                "rounded_corners": bool(self.var_rounded.get()),
                "zoom": round(float(self.var_zoom.get()), 3),
                "pan_x": round(float(self.var_pan_x.get()), 3),
                "pan_y": round(float(self.var_pan_y.get()), 3),
                "mirror": bool(self.var_mirror.get()),
                "show_preview": bool(self.var_preview.get()),
                "color_preset": self.var_preset.get(),
                "brightness": int(round(self.var_brightness.get())),
                "contrast": int(round(self.var_contrast.get())),
                "gamma": int(round(self.var_gamma.get())),
                "temperature": int(round(self.var_temp.get())),
                "saturation": int(round(self.var_sat.get())),
                "denoise": int(round(self.var_denoise.get())),
                "sharpen": int(round(self.var_sharpen.get())),
            }
        )
        save_config(self.cfg)

    def _update_all_labels(self):
        z_txt = f"{self.var_zoom.get():.2f}x"
        self.lbl_zoom_val.configure(text=z_txt)
        self.lbl_lens_zoom_val.configure(text=z_txt)
        self.lbl_bokeh_val.configure(text=f"{int(round(self.var_lens_bokeh.get()))}%")
        self.lbl_dist_val.configure(text=f"{int(round(self.var_lens_dist.get())):+d}")
        self.lbl_up_sharp.configure(text=f"{int(round(self.var_up_sharp.get()))}%")
        self.lbl_x_val.configure(text=f"{int(round(self.var_pan_x.get() * 100)):+d}%")
        self.lbl_y_val.configure(text=f"{int(round(self.var_pan_y.get() * 100)):+d}%")
        self.lbl_bright.configure(text=f"{int(round(self.var_brightness.get())):+d}")
        self.lbl_contrast.configure(text=f"{int(round(self.var_contrast.get())):+d}")
        self.lbl_gamma.configure(text=f"{int(round(self.var_gamma.get())):+d}")
        self.lbl_temp.configure(text=f"{int(round(self.var_temp.get())):+d}")
        self.lbl_sat.configure(text=f"{int(round(self.var_sat.get())):+d}")
        self.lbl_denoise.configure(text=f"{int(round(self.var_denoise.get()))}%")
        self.lbl_sharpen.configure(text=f"{int(round(self.var_sharpen.get()))}%")

        # Atualiza HUD óptico do viewfinder
        lens_short = LENS_BY_ID.get(self.var_lens_id.get(), LENS_PROFILES[0])[1]
        fmt_short = self.var_format.get().split()[0]
        _rw, rh = self._get_selected_resolution()
        fps = self._get_selected_fps()
        self.lbl_stage_hud.configure(text=f"{lens_short}  •  {z_txt}  •  {fmt_short}  •  {rh}p {fps}fps")

    # -----------------------------------------------------------------------
    # Handlers de Sliders, Presets e Opções
    # -----------------------------------------------------------------------
    def _on_frame_slider(self, _val=None):
        self._apply_engine_params()
        self.engine.mark_lens_dirty()
        self._update_all_labels()
        self._schedule_save()

    def _on_format_change(self):
        self._apply_engine_params()
        self.engine.mark_layout_dirty()
        self._update_all_labels()
        self._schedule_save()

    def _on_color_slider(self, _val=None):
        self.var_preset.set("Personalizado")
        self._refresh_color_preset_ui()
        self._apply_color_params()
        self._update_all_labels()
        self._schedule_save()

    def _apply_color_preset(self, name: str):
        b, c, g, t, s = COLOR_PRESETS[name]
        self.var_preset.set(name)
        self.var_brightness.set(b)
        self.var_contrast.set(c)
        self.var_gamma.set(g)
        self.var_temp.set(t)
        self.var_sat.set(s)
        self._refresh_color_preset_ui()
        self._apply_color_params()
        self._update_all_labels()
        self._schedule_save()

    def _refresh_color_preset_ui(self):
        cur = self.var_preset.get()
        for pname, btn in self._color_preset_btns.items():
            if pname == cur:
                btn.configure(
                    fg_color=PALETTE["accent_cyan_dim"],
                    hover_color="#15354E",
                    border_color=PALETTE["accent_cyan"],
                    text_color="#FFFFFF",
                )
            else:
                btn.configure(
                    fg_color=PALETTE["bg_elevated"],
                    hover_color=PALETTE["bg_hover"],
                    border_color=PALETTE["border"],
                    text_color=PALETTE["text_secondary"],
                )

    def reset_colors(self):
        self._apply_color_preset("Natural")

    def _on_clean_slider(self, _val=None):
        self._apply_engine_params()
        self._refresh_clean_preset_ui()
        self._update_all_labels()
        self._schedule_save()

    def _apply_clean_preset(self, denoise_val: int, sharpen_val: int):
        self.var_denoise.set(denoise_val)
        self.var_sharpen.set(sharpen_val)
        self._apply_engine_params()
        self._refresh_clean_preset_ui()
        self._update_all_labels()
        self._schedule_save()

    def _refresh_clean_preset_ui(self):
        cur_d = int(round(self.var_denoise.get()))
        cur_s = int(round(self.var_sharpen.get()))
        for btn, dv, sv in self._clean_preset_btns:
            if cur_d == dv and cur_s == sv:
                btn.configure(
                    fg_color=PALETTE["accent_cyan_dim"],
                    hover_color="#15354E",
                    border_color=PALETTE["accent_cyan"],
                    text_color="#FFFFFF",
                )
            else:
                btn.configure(
                    fg_color=PALETTE["bg_elevated"],
                    hover_color=PALETTE["bg_hover"],
                    border_color=PALETTE["border"],
                    text_color=PALETTE["text_secondary"],
                )

    def _toggle_preview_quick(self):
        self.var_preview.set(not self.var_preview.get())
        self._on_option_change()

    def _refresh_preview_button_ui(self):
        if self.var_preview.get():
            self.btn_preview_quick.configure(
                text="●  Preview",
                fg_color=PALETTE["bg_elevated"],
                hover_color=PALETTE["bg_hover"],
                border_color=PALETTE["border_strong"],
                text_color=PALETTE["accent_cyan"],
            )
        else:
            self.btn_preview_quick.configure(
                text="⚡ Econômico",
                fg_color=PALETTE["warn_bg"],
                hover_color="#3A2D10",
                border_color=PALETTE["warn_border"],
                text_color=PALETTE["warn_amber"],
            )

    def _on_option_change(self):
        self._apply_engine_params()
        self.engine.mark_motion_reset()
        self._refresh_preview_button_ui()
        if not self.var_preview.get():
            self._draw_stage_placeholder(
                title="Modo Econômico Ativo",
                subtitle="Preview pausado para economizar GPU/CPU.\nA câmera virtual continua transmitindo em tempo real.",
                accent=PALETTE["warn_amber"],
                badge_text="⚡ ECO MODE • TRANSMISSÃO ATIVA",
            )
        self._schedule_save()

    def _on_device_setting_changed(self):
        self._update_all_labels()
        self._commit_save()
        if self.engine.running:
            self.start_camera()

    def _set_zoom(self, value: float):
        value = max(1.0, min(4.0, value))
        self.var_zoom.set(value)
        if value <= 1.001:
            self.var_pan_x.set(0.0)
            self.var_pan_y.set(0.0)
        self._on_frame_slider()

    def reset_zoom(self):
        self.select_lens("padrao")
        self.var_pan_x.set(0.0)
        self.var_pan_y.set(0.0)
        self._on_frame_slider()

    # -----------------------------------------------------------------------
    # Interações Diretas no Viewfinder (Wheel Zoom, Drag Pan, 2x Reset)
    # -----------------------------------------------------------------------
    def _on_preview_wheel(self, event):
        step = 0.12 if event.delta > 0 else -0.12
        self._set_zoom(self.var_zoom.get() + step)

    def _on_preview_drag_start(self, event):
        self._drag_start = (event.x, event.y, self.var_pan_x.get(), self.var_pan_y.get())

    def _on_preview_drag_move(self, event):
        if not self._drag_start:
            return
        sx, sy, spx, spy = self._drag_start
        dx = (sx - event.x) / (STAGE_W * 0.4)
        dy = (sy - event.y) / (STAGE_H * 0.4)
        self.var_pan_x.set(max(-1.0, min(1.0, spx + dx)))
        self.var_pan_y.set(max(-1.0, min(1.0, spy + dy)))
        self._on_frame_slider()

    def _on_preview_drag_end(self, _event):
        self._drag_start = None

    # -----------------------------------------------------------------------
    # Controle da Câmera Virtual
    # -----------------------------------------------------------------------
    def _style_toggle_button(self, running: bool, label_override: str | None = None):
        if running:
            self.btn_toggle.configure(
                text=label_override or "■  Parar",
                fg_color=PALETTE["danger_bg"],
                hover_color="#3E1B21",
                border_color=PALETTE["danger_border"],
                text_color=PALETTE["danger_red"],
            )
        else:
            self.btn_toggle.configure(
                text=label_override or "▶  Iniciar",
                fg_color=PALETTE["live_green_bg"],
                hover_color="#143523",
                border_color=PALETTE["live_green_border"],
                text_color=PALETTE["live_green"],
            )

    def start_camera(self):
        dev = self._get_selected_device()
        rw, rh = self._get_selected_resolution()
        fps = self._get_selected_fps()
        self._apply_engine_params()
        self._apply_color_params()
        self._style_toggle_button(True)
        self.engine.start(dev, rw, rh, fps)

    def stop_camera(self):
        self.engine.stop()
        self._style_toggle_button(False)
        self._draw_stage_placeholder(
            title="Transmissão parada",
            subtitle="Clique em 'Iniciar' no painel inferior para ativar a câmera virtual.",
            accent=PALETTE["text_muted"],
            badge_text="● STANDBY",
        )

    def toggle_camera(self):
        if self.engine.running:
            self.stop_camera()
        else:
            self.start_camera()

    def _refresh_cameras_and_reconnect(self):
        self._populate_cameras()
        self.start_camera()

    def open_camera_properties(self):
        if not self.engine.running:
            messagebox.showinfo(
                APP_NAME,
                "Inicie a câmera primeiro para abrir o painel de Propriedades do Windows.",
            )
            return
        self.engine.open_windows_properties()

    def _on_engine_status(self, state: str, message: str):
        self.root.after(0, lambda: self._apply_status_ui(state, message))

    def _apply_status_ui(self, state: str, message: str):
        self.lbl_status.configure(text=message)
        if state == "live":
            self._update_live_badge()
            self._style_toggle_button(True)
            self.lbl_status_dot.configure(text_color=PALETTE["live_green"])
            self._update_tray_icon(True)
        elif state == "connecting":
            self.badge_frame.configure(fg_color=PALETTE["warn_bg"], border_color=PALETTE["warn_border"])
            self.lbl_badge.configure(text="●  CONECTANDO...", text_color=PALETTE["warn_amber"])
            self.lbl_status_dot.configure(text_color=PALETTE["warn_amber"])
            if self.var_preview.get():
                self._draw_stage_placeholder(
                    title="Conectando à câmera...",
                    subtitle="Abrindo fluxo de vídeo e iniciando OBS Virtual Camera.",
                    accent=PALETTE["warn_amber"],
                    badge_text="● INICIALIZANDO",
                )
        elif state == "error":
            self.badge_frame.configure(fg_color=PALETTE["danger_bg"], border_color=PALETTE["danger_border"])
            self.lbl_badge.configure(text="●  ERRO", text_color=PALETTE["danger_red"])
            self.lbl_status_dot.configure(text_color=PALETTE["danger_red"])
            self._style_toggle_button(False, "▶  Reconectar")
            self._draw_stage_placeholder(
                title="Não foi possível conectar",
                subtitle=message,
                accent=PALETTE["danger_red"],
                badge_text="⚠ SINAL INTERROMPIDO",
            )
            self._update_tray_icon(False)
        else:
            self.badge_frame.configure(fg_color=PALETTE["bg_elevated"], border_color=PALETTE["border_strong"])
            self.lbl_badge.configure(text="●  PARADO", text_color=PALETTE["text_secondary"])
            self.lbl_status_dot.configure(text_color=PALETTE["text_muted"])
            self._style_toggle_button(False)
            self._update_tray_icon(False)

    def _ui_tick(self):
        if self.engine.running:
            self.lbl_tel_cam.configure(text=f"{self.engine.cam_fps:4.1f} fps")
            self.lbl_tel_out.configure(text=f"{self.engine.out_fps:4.1f} fps")
            self.lbl_tel_ms.configure(text=f"{self.engine.proc_ms:4.1f} ms")
            if self.engine.preview_active:
                frame_rgb, seq = self.engine.get_preview_frame(self._last_preview_seq)
                if frame_rgb is not None:
                    self._last_preview_seq = seq
                    self._render_live_frame_to_stage(frame_rgb)
        else:
            self.lbl_tel_cam.configure(text=" 0.0 fps")
            self.lbl_tel_out.configure(text=" 0.0 fps")
            self.lbl_tel_ms.configure(text=" 0.0 ms")

        interval = 45 if (self.engine.running and self.engine.preview_active) else 350
        self.root.after(interval, self._ui_tick)

    # -----------------------------------------------------------------------
    # Bandeja do Sistema (pystray) & Economia de Recursos
    # -----------------------------------------------------------------------
    def _on_window_unmap(self, event):
        if event.widget is self.root and self.root.state() == "iconic":
            self.engine.preview_active = False

    def _on_window_map(self, event):
        if event.widget is self.root and not self._is_hidden_to_tray:
            self.engine.preview_active = bool(self.var_preview.get())

    def hide_to_tray(self):
        self._is_hidden_to_tray = True
        self.engine.preview_active = False
        self.root.withdraw()

    def restore_from_tray(self):
        self._is_hidden_to_tray = False
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.engine.preview_active = bool(self.var_preview.get())

    def _start_tray_icon(self):
        menu = pystray.Menu(
            pystray.MenuItem("Abrir ProCam", lambda _icon, _item: self.root.after(0, self.restore_from_tray), default=True),
            pystray.MenuItem("Propriedades da Câmera (Windows)", lambda _icon, _item: self.root.after(0, self.open_camera_properties)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Sair", lambda _icon, _item: self.root.after(0, self.quit_app)),
        )
        self._tray_icon = pystray.Icon(APP_NAME, render_procam_icon(64, False), f"{APP_NAME} (OBS Virtual Camera)", menu)
        threading.Thread(target=self._tray_icon.run, daemon=True, name="ProCamTrayThread").start()

    def _update_tray_icon(self, active: bool):
        if self._tray_icon is not None:
            try:
                self._tray_icon.icon = render_procam_icon(64, active)
            except Exception:
                pass

    def quit_app(self):
        self._commit_save()
        self.engine.stop()
        if self._tray_icon is not None:
            try:
                self._tray_icon.stop()
            except Exception:
                pass
        self.root.destroy()

    # -----------------------------------------------------------------------
    # Modo Demonstração para Captura Segura (sem acessar webcam física)
    # -----------------------------------------------------------------------
    def _setup_demo_showcase(self):
        self.var_up_engine.set("rtx" if IS_RTX else ("fsr" if GPU_AVAILABLE else "off"))
        self.var_lens_id.set("85mm")
        self.var_zoom.set(2.0)
        self.var_lens_dist.set(-14.0)
        self.var_lens_bokeh.set(45.0)
        self.var_res.set(RESOLUTIONS[0][0])
        self.var_fps.set("60 FPS")
        self.var_preview.set(True)

        self._refresh_lens_ui()
        self._refresh_upscale_ui()
        self._refresh_preview_button_ui()
        self._update_all_labels()

        accel = f"GPU {GPU_NAME}" if GPU_AVAILABLE else "CPU"
        up_tag = " • RTX" if IS_RTX else (" • FSR" if GPU_AVAILABLE else "")
        up_full = " • RTX Super-Res" if IS_RTX else (" • AMD FSR" if GPU_AVAILABLE else "")
        self.badge_frame.configure(fg_color=PALETTE["live_green_bg"], border_color=PALETTE["live_green_border"])
        self.lbl_badge.configure(text=f"●  AO VIVO  •  {accel}{up_tag}", text_color=PALETTE["live_green"])
        self.lbl_tel_cam.configure(text="30.0 fps")
        self.lbl_tel_out.configure(text="60.0 fps")
        self.lbl_tel_ms.configure(text=" 6.3 ms")
        self.lbl_status_dot.configure(text_color=PALETTE["live_green"])
        self.lbl_status.configure(text=f"Transmitindo → OBS Virtual Camera (1920x1080 • MSMF • {accel}{up_full})")
        self._style_toggle_button(True)

        self._draw_stage_placeholder(
            title="ProCam AO VIVO → OBS Virtual Camera",
            subtitle=f"1920×1080 @ 60 FPS  •  Lente 85mm Retrato  •  {accel} OpenCL\n(Preview oculto para privacidade na captura)",
            accent=PALETTE["live_green"],
            badge_text="● REC  •  16:9 VIEWFINDER",
        )


def _capture_window_png(window: ctk.CTk, out_path: str) -> None:
    """Captura a janela renderizada diretamente via Win32 PrintWindow (DWM/GDI)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    window.update_idletasks()
    window.update()

    hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
    if not hwnd:
        hwnd = window.winfo_id()

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", ctypes.c_uint32),
            ("biWidth", ctypes.c_int32),
            ("biHeight", ctypes.c_int32),
            ("biPlanes", ctypes.c_uint16),
            ("biBitCount", ctypes.c_uint16),
            ("biCompression", ctypes.c_uint32),
            ("biSizeImage", ctypes.c_uint32),
            ("biXPelsPerMeter", ctypes.c_int32),
            ("biYPelsPerMeter", ctypes.c_int32),
            ("biClrUsed", ctypes.c_uint32),
            ("biClrImportant", ctypes.c_uint32),
        ]

    rect = RECT()
    ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
    width = max(1, rect.right - rect.left)
    height = max(1, rect.bottom - rect.top)

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    user32.GetWindowDC.restype = ctypes.c_void_p
    gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
    gdi32.CreateDIBSection.restype = ctypes.c_void_p
    gdi32.SelectObject.restype = ctypes.c_void_p

    hdc_win = user32.GetWindowDC(ctypes.c_void_p(hwnd))
    hdc_mem = gdi32.CreateCompatibleDC(ctypes.c_void_p(hdc_win))

    bmi = BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.biWidth = width
    bmi.biHeight = -height  # top-down DIB
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    bmi.biCompression = 0  # BI_RGB

    bits_ptr = ctypes.c_void_p()
    hbm = gdi32.CreateDIBSection(
        ctypes.c_void_p(hdc_mem),
        ctypes.byref(bmi),
        0,
        ctypes.byref(bits_ptr),
        None,
        0,
    )
    old_obj = gdi32.SelectObject(ctypes.c_void_p(hdc_mem), ctypes.c_void_p(hbm))

    try:
        # PW_RENDERFULLCONTENT = 2 captura composição DWM + barra de título escura
        ok = user32.PrintWindow(ctypes.c_void_p(hwnd), ctypes.c_void_p(hdc_mem), 2)
        if not ok:
            user32.PrintWindow(ctypes.c_void_p(hwnd), ctypes.c_void_p(hdc_mem), 0)

        buf = ctypes.string_at(bits_ptr.value, width * height * 4)
        img = Image.frombuffer("RGBA", (width, height), buf, "raw", "BGRA", 0, 1).convert("RGB")

        # Recorta a borda invisível lateral/inferior de sombra do Windows 10/11 se presente
        ext = RECT()
        if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(ext), ctypes.sizeof(ext)) == 0:
            crop_l = max(0, ext.left - rect.left)
            crop_t = max(0, ext.top - rect.top)
            crop_r = min(width, ext.right - rect.left)
            crop_b = min(height, ext.bottom - rect.top)
            if crop_r > crop_l + 100 and crop_b > crop_t + 100:
                img = img.crop((crop_l, crop_t, crop_r, crop_b))

        img.save(out_path)
    finally:
        gdi32.SelectObject(ctypes.c_void_p(hdc_mem), ctypes.c_void_p(old_obj))
        gdi32.DeleteObject(ctypes.c_void_p(hbm))
        gdi32.DeleteDC(ctypes.c_void_p(hdc_mem))
        user32.ReleaseDC(ctypes.c_void_p(hwnd), ctypes.c_void_p(hdc_win))


def main():
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    demo_out = None
    demo_tab = None
    if "--screenshot-demo" in sys.argv:
        idx = sys.argv.index("--screenshot-demo")
        if idx + 1 < len(sys.argv):
            demo_out = sys.argv[idx + 1]
    if "--tab" in sys.argv:
        idx = sys.argv.index("--tab")
        if idx + 1 < len(sys.argv):
            demo_tab = sys.argv[idx + 1]

    root = ctk.CTk()
    app = ProCamStudioApp(root, demo_mode=bool(demo_out))

    # Centraliza a janela na tela após medir layout real
    root.update_idletasks()
    req_w = max(1144, root.winfo_reqwidth())
    req_h = max(618, root.winfo_reqheight())
    scr_w = root.winfo_screenwidth()
    scr_h = root.winfo_screenheight()
    pos_x = max(20, (scr_w - req_w) // 2)
    pos_y = max(20, (scr_h - req_h) // 2 - 20)
    root.geometry(f"{req_w}x{req_h}+{pos_x}+{pos_y}")
    _apply_windows_dark_titlebar(root, PALETTE["bg_app"])

    if demo_out:
        if demo_tab and demo_tab in app._tab_frames:
            app.nav_tabs.set(demo_tab)
            app._switch_tab(demo_tab)

        def _do_shot():
            try:
                root.lift()
                root.update_idletasks()
                root.update()
                _capture_window_png(root, demo_out)
            finally:
                root.destroy()

        root.after(450, _do_shot)

    root.mainloop()


if __name__ == "__main__":
    main()
