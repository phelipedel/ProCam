import ctypes
import json
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
import pyvirtualcam
from PIL import Image, ImageDraw, ImageTk
import pystray
from cv2_enumerate_cameras import enumerate_cameras


APP_NAME = "ProCam"
APP_VERSION = "1.3"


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

PREVIEW_W = 512
PREVIEW_H = 288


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
                    cv2.resize(y_plane, (PREVIEW_W, PREVIEW_H), dst=p_y, interpolation=cv2.INTER_NEAREST)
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


class ProCamApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"{APP_NAME} v{APP_VERSION} — Estúdio de Câmera Virtual")
        self.root.configure(bg="#111319")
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
        self._lens_buttons: dict[str, tk.Button] = {}
        self._upscale_buttons: dict[str, tk.Button] = {}

        # Variáveis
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
        self._setup_styles()
        self._build_ui()
        self._populate_cameras()

        self.root.bind("<Unmap>", self._on_window_unmap)
        self.root.bind("<Map>", self._on_window_map)
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)

        self._start_tray_icon()
        self._ui_tick()
        self.root.after(150, self.start_camera)

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        bg = "#111319"
        card = "#1a1e29"
        fg = "#f1f5f9"
        accent = "#3b82f6"

        style.configure(".", background=bg, foreground=fg, font=("Segoe UI", 9))
        style.configure("TNotebook", background=bg, borderwidth=0, tabmargins=[0, 0, 0, 0])
        style.configure(
            "TNotebook.Tab",
            background="#1a1e29",
            foreground="#94a3b8",
            padding=[8, 7],
            borderwidth=0,
            font=("Segoe UI Semibold", 8),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#252b3b"), ("active", "#202636")],
            foreground=[("selected", "#ffffff"), ("active", "#e2e8f0")],
        )

        style.configure(
            "TCombobox",
            fieldbackground="#0f1218",
            background="#252b3b",
            foreground=fg,
            arrowcolor=fg,
            bordercolor="#2e364a",
            lightcolor="#2e364a",
            darkcolor="#2e364a",
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#0f1218")],
            foreground=[("readonly", fg)],
            selectbackground=[("readonly", "#0f1218")],
            selectforeground=[("readonly", fg)],
        )

        style.configure(
            "TScale",
            background=card,
            troughcolor="#0f1218",
            sliderthickness=14,
            bordercolor=card,
            lightcolor=accent,
            darkcolor=accent,
        )
        style.configure("TCheckbutton", background=card, foreground=fg)
        style.map("TCheckbutton", background=[("active", card)])

    def _make_btn(self, parent, text, command, bg="#252b3b", fg="#f8fafc", hover="#334155", width=None, pady=6):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover,
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=10,
            pady=pady,
            cursor="hand2",
            font=("Segoe UI Semibold", 9),
            width=width,
        )
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))
        return btn

    def _add_slider_row(self, parent, label_text, var, from_, to, command, val_color="#94a3b8", bold=False):
        row = tk.Frame(parent, bg="#1a1e29")
        row.pack(fill="x", pady=(0, 6))
        font_lbl = ("Segoe UI Semibold", 9) if bold else ("Segoe UI", 9)
        fg_lbl = "#f8fafc" if bold else "#cbd5e1"
        tk.Label(row, text=label_text, bg="#1a1e29", fg=fg_lbl, font=font_lbl, width=14, anchor="w").pack(side="left")
        lbl_val = tk.Label(row, text="", bg="#1a1e29", fg=val_color, font=("Consolas", 9, "bold" if bold else "normal"), width=7, anchor="e")
        lbl_val.pack(side="right")
        scl = ttk.Scale(row, from_=from_, to=to, variable=var, command=command)
        scl.pack(side="left", fill="x", expand=True, padx=6)
        return lbl_val

    def _build_ui(self):
        outer = tk.Frame(self.root, bg="#111319", padx=14, pady=12)
        outer.pack(fill="both", expand=True)

        # Cabeçalho
        header = tk.Frame(outer, bg="#111319")
        header.pack(fill="x", pady=(0, 8))

        tk.Label(header, text="ProCam", bg="#111319", fg="#38bdf8", font=("Segoe UI", 15, "bold")).pack(side="left")

        self.lbl_badge = tk.Label(
            header,
            text="● INICIANDO...",
            bg="#1e293b",
            fg="#fbbf24",
            font=("Segoe UI Semibold", 8),
            padx=8,
            pady=3,
        )
        self.lbl_badge.pack(side="left", padx=(8, 0))

        self.lbl_metrics = tk.Label(
            header,
            text="Cam: 0 FPS | Saída: 0 FPS • 0.0 ms",
            bg="#111319",
            fg="#94a3b8",
            font=("Consolas", 8),
        )
        self.lbl_metrics.pack(side="right")

        # Preview
        preview_card = tk.Frame(outer, bg="#0b0d12", highlightbackground="#252b3b", highlightthickness=1)
        preview_card.pack(fill="x")

        self.preview_canvas = tk.Canvas(
            preview_card,
            width=PREVIEW_W,
            height=PREVIEW_H,
            bg="#0b0d12",
            highlightthickness=0,
            cursor="fleur",
        )
        self.preview_canvas.pack()
        self._draw_placeholder("Iniciando ProCam...")

        self.preview_canvas.bind("<MouseWheel>", self._on_preview_wheel)
        self.preview_canvas.bind("<ButtonPress-1>", self._on_preview_drag_start)
        self.preview_canvas.bind("<B1-Motion>", self._on_preview_drag_move)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_preview_drag_end)
        self.preview_canvas.bind("<Double-Button-1>", lambda _e: self.reset_zoom())

        tk.Label(
            outer,
            text="Roda do mouse: Zoom • Arrastar: Enquadrar • Duplo clique: Voltar ao Padrão",
            bg="#111319",
            fg="#64748b",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(3, 8))

        # Abas
        notebook = ttk.Notebook(outer)
        notebook.pack(fill="x", pady=(0, 8))

        tab_lens = tk.Frame(notebook, bg="#1a1e29", padx=12, pady=10)
        tab_upscale = tk.Frame(notebook, bg="#1a1e29", padx=12, pady=10)
        tab_frame = tk.Frame(notebook, bg="#1a1e29", padx=12, pady=10)
        tab_color = tk.Frame(notebook, bg="#1a1e29", padx=12, pady=10)
        tab_clean = tk.Frame(notebook, bg="#1a1e29", padx=12, pady=10)

        notebook.add(tab_lens, text=" Lentes (mm) ")
        notebook.add(tab_upscale, text=" FSR / RTX ")
        notebook.add(tab_frame, text=" Formato & Zoom ")
        notebook.add(tab_color, text=" Cores & Tons ")
        notebook.add(tab_clean, text=" Limpeza ")

        # ==================== ABA 1: LENTES (mm) ====================
        tk.Label(tab_lens, text="Escolha a lente (Padrão = máxima leveza em Full HD):", bg="#1a1e29", fg="#f8fafc", font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(0, 6))

        lens_btn_row = tk.Frame(tab_lens, bg="#1a1e29")
        lens_btn_row.pack(fill="x", pady=(0, 8))

        for lid, short_lbl, _title, _desc, _z, _k, _bk in LENS_PROFILES:
            btn = tk.Button(
                lens_btn_row,
                text=short_lbl,
                command=lambda x=lid: self.select_lens(x),
                bg="#252b3b",
                fg="#e2e8f0",
                activebackground="#2563eb",
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                padx=7,
                pady=7,
                cursor="hand2",
                font=("Segoe UI Semibold", 8),
            )
            btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
            self._lens_buttons[lid] = btn

        info_box = tk.Frame(tab_lens, bg="#121620", padx=10, pady=8, highlightbackground="#263044", highlightthickness=1)
        info_box.pack(fill="x", pady=(0, 10))
        self.lbl_lens_title = tk.Label(info_box, text="", bg="#121620", fg="#38bdf8", font=("Segoe UI Semibold", 9), anchor="w")
        self.lbl_lens_title.pack(fill="x")
        self.lbl_lens_desc = tk.Label(info_box, text="", bg="#121620", fg="#cbd5e1", font=("Segoe UI", 8), anchor="w", wraplength=465, justify="left")
        self.lbl_lens_desc.pack(fill="x", pady=(2, 0))

        self.lbl_bokeh_val = self._add_slider_row(tab_lens, "Desfoque Fundo:", self.var_lens_bokeh, 0, 100, self._on_bokeh_slider, "#38bdf8", bold=True)
        self.lbl_dist_val = self._add_slider_row(tab_lens, "Perspectiva:", self.var_lens_dist, -24, 16, self._on_lens_dist_slider, "#a78bfa")
        self.lbl_lens_zoom_val = self._add_slider_row(tab_lens, "Zoom da Lente:", self.var_zoom, 1.0, 4.0, self._on_frame_slider, "#60a5fa")

        gpu_hint = f"Aceleração GPU ativa ({GPU_NAME} OpenCL) — ~6 ms em Full HD." if GPU_AVAILABLE else "Modo CPU otimizado."
        tk.Label(tab_lens, text=gpu_hint, bg="#1a1e29", fg="#34d399" if GPU_AVAILABLE else "#64748b", font=("Segoe UI", 8), anchor="w").pack(fill="x", pady=(2, 0))

        # ==================== ABA 2: FSR / RTX ====================
        gpu_banner = tk.Frame(tab_upscale, bg="#121620", padx=10, pady=7, highlightbackground="#22c55e" if IS_RTX else "#334155", highlightthickness=1)
        gpu_banner.pack(fill="x", pady=(0, 8))
        banner_txt = (
            f"✔ NVIDIA {GPU_NAME} detectada — AMD FSR e RTX Super-Res disponíveis!"
            if IS_RTX
            else (
                f"✔ GPU {GPU_NAME} detectada — AMD FSR disponível! (RTX Super-Res requer placa NVIDIA RTX)"
                if GPU_AVAILABLE
                else "CPU detectada — AMD FSR disponível em software (RTX requer placa NVIDIA RTX)"
            )
        )
        tk.Label(gpu_banner, text=banner_txt, bg="#121620", fg="#4ade80" if IS_RTX else "#38bdf8", font=("Segoe UI Semibold", 8), anchor="w", wraplength=465, justify="left").pack(fill="x")

        up_btn_row = tk.Frame(tab_upscale, bg="#1a1e29")
        up_btn_row.pack(fill="x", pady=(0, 8))

        for uid, short_lbl, _title, _desc in UPSCALE_ENGINES:
            disabled = uid == "rtx" and not IS_RTX
            lbl_btn = short_lbl if not disabled else "RTX (Requer RTX)"
            btn = tk.Button(
                up_btn_row,
                text=lbl_btn,
                command=(lambda x=uid: self.select_upscale_engine(x)) if not disabled else None,
                bg="#1e222d" if disabled else "#252b3b",
                fg="#475569" if disabled else "#e2e8f0",
                activebackground="#16a34a" if uid == "rtx" else "#dc2626" if uid == "fsr" else "#2563eb",
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                padx=8,
                pady=8,
                cursor="arrow" if disabled else "hand2",
                state="disabled" if disabled else "normal",
                font=("Segoe UI Semibold", 8),
            )
            btn.pack(side="left", fill="x", expand=True, padx=(0, 5))
            self._upscale_buttons[uid] = btn

        up_info = tk.Frame(tab_upscale, bg="#121620", padx=10, pady=7, highlightbackground="#263044", highlightthickness=1)
        up_info.pack(fill="x", pady=(0, 8))
        self.lbl_up_title = tk.Label(up_info, text="", bg="#121620", fg="#38bdf8", font=("Segoe UI Semibold", 9), anchor="w")
        self.lbl_up_title.pack(fill="x")
        self.lbl_up_desc = tk.Label(up_info, text="", bg="#121620", fg="#cbd5e1", font=("Segoe UI", 8), anchor="w", wraplength=465, justify="left")
        self.lbl_up_desc.pack(fill="x", pady=(2, 0))

        up_q_row = tk.Frame(tab_upscale, bg="#1a1e29")
        up_q_row.pack(fill="x", pady=(0, 6))
        tk.Label(up_q_row, text="Perfil:", bg="#1a1e29", fg="#cbd5e1", width=14, anchor="w").pack(side="left")
        if self.var_up_quality.get() not in UPSCALE_QUALITY_MODES:
            self.var_up_quality.set(UPSCALE_QUALITY_MODES[0])
        self.cmb_up_quality = ttk.Combobox(up_q_row, textvariable=self.var_up_quality, values=UPSCALE_QUALITY_MODES, state="readonly", width=36)
        self.cmb_up_quality.pack(side="left", fill="x", expand=True)
        self.cmb_up_quality.bind("<<ComboboxSelected>>", lambda _e: self._on_upscale_quality_changed())

        self.lbl_up_sharp = self._add_slider_row(tab_upscale, "Reconstrução:", self.var_up_sharp, 0, 100, self._on_upscale_slider, "#4ade80", bold=True)

        tk.Label(
            tab_upscale,
            text="Base limpa v1.2 (sem interpolação borrada). FSR/RTX aplicam reconstrução RCAS zero-halo direto na GPU.",
            bg="#1a1e29",
            fg="#64748b",
            font=("Segoe UI", 8),
            wraplength=475,
            justify="left",
        ).pack(anchor="w", pady=(2, 0))

        # ==================== ABA 3: FORMATO & ZOOM ====================
        row_cam = tk.Frame(tab_frame, bg="#1a1e29")
        row_cam.pack(fill="x", pady=(0, 6))
        tk.Label(row_cam, text="Câmera:", bg="#1a1e29", fg="#cbd5e1", width=9, anchor="w").pack(side="left")
        self.cmb_camera = ttk.Combobox(row_cam, textvariable=self.var_camera, state="readonly", width=34)
        self.cmb_camera.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.cmb_camera.bind("<<ComboboxSelected>>", lambda _e: self._on_device_setting_changed())
        self._make_btn(row_cam, "↻", self._refresh_cameras_and_reconnect, width=3, pady=3).pack(side="left")

        row_qual = tk.Frame(tab_frame, bg="#1a1e29")
        row_qual.pack(fill="x", pady=(0, 6))
        tk.Label(row_qual, text="Qualidade:", bg="#1a1e29", fg="#cbd5e1", width=9, anchor="w").pack(side="left")

        res_labels = [r[0] for r in RESOLUTIONS]
        current_res_label = res_labels[0]
        for label, rw, rh in RESOLUTIONS:
            if rw == self.cfg["width"] and rh == self.cfg["height"]:
                current_res_label = label
                break
        self.var_res.set(current_res_label)

        self.cmb_res = ttk.Combobox(row_qual, textvariable=self.var_res, values=res_labels, state="readonly", width=27)
        self.cmb_res.pack(side="left", padx=(0, 6))
        self.cmb_res.bind("<<ComboboxSelected>>", lambda _e: self._on_device_setting_changed())

        self.cmb_fps = ttk.Combobox(row_qual, textvariable=self.var_fps, values=[f"{f} FPS" for f in FPS_OPTIONS], state="readonly", width=9)
        self.cmb_fps.pack(side="left")
        self.cmb_fps.bind("<<ComboboxSelected>>", lambda _e: self._on_device_setting_changed())

        row_fmt = tk.Frame(tab_frame, bg="#1a1e29")
        row_fmt.pack(fill="x", pady=(0, 8))
        tk.Label(row_fmt, text="Formato:", bg="#1a1e29", fg="#f8fafc", font=("Segoe UI Semibold", 9), width=9, anchor="w").pack(side="left")
        fmt_labels = [f[0] for f in FRAME_FORMATS]
        if self.var_format.get() not in fmt_labels:
            self.var_format.set(fmt_labels[0])
        self.cmb_format = ttk.Combobox(row_fmt, textvariable=self.var_format, values=fmt_labels, state="readonly", width=22)
        self.cmb_format.pack(side="left", padx=(0, 6))
        self.cmb_format.bind("<<ComboboxSelected>>", lambda _e: self._on_format_change())

        tk.Label(row_fmt, text="Fundo:", bg="#1a1e29", fg="#cbd5e1").pack(side="left", padx=(2, 4))
        self.cmb_bg = ttk.Combobox(row_fmt, textvariable=self.var_bg_style, values=BG_STYLES, state="readonly", width=13)
        self.cmb_bg.pack(side="left")
        self.cmb_bg.bind("<<ComboboxSelected>>", lambda _e: self._on_format_change())

        self.lbl_zoom_val = self._add_slider_row(tab_frame, "Zoom:", self.var_zoom, 1.0, 4.0, self._on_frame_slider, "#60a5fa", bold=True)
        self.lbl_x_val = self._add_slider_row(tab_frame, "Horizontal (X):", self.var_pan_x, -1.0, 1.0, self._on_frame_slider)
        self.lbl_y_val = self._add_slider_row(tab_frame, "Vertical (Y):", self.var_pan_y, -1.0, 1.0, self._on_frame_slider)

        opt_row1 = tk.Frame(tab_frame, bg="#1a1e29")
        opt_row1.pack(fill="x", pady=(2, 0))
        ttk.Checkbutton(opt_row1, text="Espelhar", variable=self.var_mirror, command=self._on_option_change).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(opt_row1, text="Cantos arredondados", variable=self.var_rounded, command=self._on_format_change).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(opt_row1, text="Preview", variable=self.var_preview, command=self._on_option_change).pack(side="left", padx=(0, 10))
        if GPU_AVAILABLE:
            ttk.Checkbutton(opt_row1, text=f"GPU ({GPU_NAME})", variable=self.var_use_gpu, command=self._on_option_change).pack(side="left")

        # ==================== ABA 4: CORES & TONS ====================
        preset_c_row = tk.Frame(tab_color, bg="#1a1e29")
        preset_c_row.pack(fill="x", pady=(0, 10))
        tk.Label(preset_c_row, text="Presets:", bg="#1a1e29", fg="#f8fafc", font=("Segoe UI Semibold", 9)).pack(side="left", padx=(0, 8))
        for pname in COLOR_PRESETS:
            tk.Button(
                preset_c_row,
                text=pname,
                command=lambda p=pname: self._apply_color_preset(p),
                bg="#252b3b",
                fg="#e2e8f0",
                activebackground="#3b82f6",
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                padx=7,
                pady=3,
                cursor="hand2",
                font=("Segoe UI", 8),
            ).pack(side="left", padx=(0, 4))

        self.lbl_bright = self._add_slider_row(tab_color, "Brilho:", self.var_brightness, -50, 50, self._on_color_slider)
        self.lbl_contrast = self._add_slider_row(tab_color, "Contraste:", self.var_contrast, -50, 50, self._on_color_slider)
        self.lbl_gamma = self._add_slider_row(tab_color, "Sombras/Gama:", self.var_gamma, -50, 50, self._on_color_slider)
        self.lbl_temp = self._add_slider_row(tab_color, "Temperatura:", self.var_temp, -50, 50, self._on_color_slider, "#fbbf24")
        self.lbl_sat = self._add_slider_row(tab_color, "Saturação:", self.var_sat, -50, 80, self._on_color_slider, "#34d399")

        color_footer = tk.Frame(tab_color, bg="#1a1e29")
        color_footer.pack(fill="x", pady=(6, 0))
        tk.Label(color_footer, text="Tabela LUT 1D processada na GPU (~0,9 ms em Full HD).", bg="#1a1e29", fg="#64748b", font=("Segoe UI", 8)).pack(side="left")
        self._make_btn(color_footer, "↺ Resetar Cores", self.reset_colors, pady=4).pack(side="right")

        # ==================== ABA 5: LIMPEZA ====================
        self.lbl_denoise = self._add_slider_row(tab_clean, "Anti-Granulado:", self.var_denoise, 0, 100, self._on_clean_slider, "#38bdf8", bold=True)
        tk.Label(
            tab_clean,
            text="Limpa pontinhos coloridos (chroma) e granulado de pouca luz com filtro temporal adaptativo (sem fantasma).",
            bg="#1a1e29",
            fg="#94a3b8",
            font=("Segoe UI", 8),
            wraplength=470,
            justify="left",
        ).pack(anchor="w", pady=(0, 12))

        self.lbl_sharpen = self._add_slider_row(tab_clean, "Nitidez:", self.var_sharpen, 0, 100, self._on_clean_slider, "#a78bfa", bold=True)
        tk.Label(
            tab_clean,
            text="Realça detalhes apenas na luminância (Y), mantendo a pele limpa e sem ampliar granulado.",
            bg="#1a1e29",
            fg="#94a3b8",
            font=("Segoe UI", 8),
            wraplength=470,
            justify="left",
        ).pack(anchor="w", pady=(0, 12))

        clean_presets = tk.Frame(tab_clean, bg="#1a1e29")
        clean_presets.pack(fill="x", pady=(4, 0))
        tk.Label(clean_presets, text="Perfis rápidos:", bg="#1a1e29", fg="#cbd5e1", font=("Segoe UI", 8)).pack(side="left", padx=(0, 8))
        for title, d_val, s_val in [("Desligado", 0, 0), ("Leve (Dia)", 25, 25), ("Pouca Luz", 55, 30), ("Máx. Limpeza", 80, 20)]:
            tk.Button(
                clean_presets,
                text=title,
                command=lambda dv=d_val, sv=s_val: self._apply_clean_preset(dv, sv),
                bg="#252b3b",
                fg="#e2e8f0",
                activebackground="#3b82f6",
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                padx=8,
                pady=3,
                cursor="hand2",
                font=("Segoe UI", 8),
            ).pack(side="left", padx=(0, 5))

        # ==================== RODAPÉ FIXO ====================
        btn_row = tk.Frame(outer, bg="#111319")
        btn_row.pack(fill="x", pady=(0, 6))

        self._make_btn(btn_row, "⚙ Propriedades da Câmera (Windows)", self.open_camera_properties, bg="#2563eb", hover="#1d4ed8").pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._make_btn(btn_row, "↺ Padrão", self.reset_zoom).pack(side="left", padx=(0, 6))
        self._make_btn(btn_row, "⬇ Bandeja", self.hide_to_tray, bg="#0f766e", hover="#0d9488").pack(side="left")

        footer = tk.Frame(outer, bg="#111319")
        footer.pack(fill="x")

        self.btn_toggle = self._make_btn(footer, "■ Parar", self.toggle_camera, bg="#334155", hover="#475569", width=9)
        self.btn_toggle.pack(side="right", padx=(8, 0))

        self.lbl_status = tk.Label(
            footer,
            text="Selecione 'OBS Virtual Camera' no Discord, Meet, Zoom ou Navegador.",
            bg="#111319",
            fg="#94a3b8",
            font=("Segoe UI", 8),
            anchor="w",
            wraplength=420,
            justify="left",
        )
        self.lbl_status.pack(side="left", fill="x", expand=True)

        self._refresh_lens_ui()
        self._refresh_upscale_ui()
        self._update_all_labels()

    # --- FSR / RTX ---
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
        for uid, btn in self._upscale_buttons.items():
            if uid == "rtx" and not IS_RTX:
                continue
            if uid == active:
                bg = "#16a34a" if uid == "rtx" else ("#dc2626" if uid == "fsr" else "#2563eb")
                btn.configure(bg=bg, fg="#ffffff")
            else:
                btn.configure(bg="#252b3b", fg="#cbd5e1")
        item = UPSCALE_BY_ID[active]
        self.lbl_up_title.configure(text=item[2], fg="#4ade80" if active == "rtx" else ("#f87171" if active == "fsr" else "#38bdf8"))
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
        self.lbl_badge.configure(text=f"● AO VIVO • {self.engine.active_accel}{tag}", fg="#4ade80", bg="#143322")

    # --- Lentes (mm) ---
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
        for lid, btn in self._lens_buttons.items():
            if lid == active_id:
                btn.configure(bg="#2563eb", fg="#ffffff")
            else:
                btn.configure(bg="#252b3b", fg="#cbd5e1")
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

    def _populate_cameras(self):
        self.cameras = list_input_cameras()
        names = [d["name"] for d in self.cameras]
        self.cmb_camera["values"] = names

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
        if self._save_after_id is not None:
            self.root.after_cancel(self._save_after_id)
        self._save_after_id = self.root.after(400, self._commit_save)

    def _commit_save(self):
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

    def _on_frame_slider(self, _val=None):
        self._apply_engine_params()
        self.engine.mark_lens_dirty()
        self._update_all_labels()
        self._schedule_save()

    def _on_format_change(self):
        self._apply_engine_params()
        self.engine.mark_layout_dirty()
        self._schedule_save()

    def _on_color_slider(self, _val=None):
        self.var_preset.set("Personalizado")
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
        self._apply_color_params()
        self._update_all_labels()
        self._schedule_save()

    def reset_colors(self):
        self._apply_color_preset("Natural")

    def _on_clean_slider(self, _val=None):
        self._apply_engine_params()
        self._update_all_labels()
        self._schedule_save()

    def _apply_clean_preset(self, denoise_val: int, sharpen_val: int):
        self.var_denoise.set(denoise_val)
        self.var_sharpen.set(sharpen_val)
        self._apply_engine_params()
        self._update_all_labels()
        self._schedule_save()

    def _on_option_change(self):
        self._apply_engine_params()
        self.engine.mark_motion_reset()
        if not self.var_preview.get():
            self._draw_placeholder("⚡ Modo Econômico Ativo\n\nPreview pausado para economizar recursos.\nA câmera virtual continua transmitindo normalmente!")
        self._schedule_save()

    def _on_device_setting_changed(self):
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

    # --- Interação no Preview ---
    def _on_preview_wheel(self, event):
        step = 0.12 if event.delta > 0 else -0.12
        self._set_zoom(self.var_zoom.get() + step)

    def _on_preview_drag_start(self, event):
        self._drag_start = (event.x, event.y, self.var_pan_x.get(), self.var_pan_y.get())

    def _on_preview_drag_move(self, event):
        if not self._drag_start:
            return
        sx, sy, spx, spy = self._drag_start
        dx = (sx - event.x) / (PREVIEW_W * 0.4)
        dy = (sy - event.y) / (PREVIEW_H * 0.4)
        self.var_pan_x.set(max(-1.0, min(1.0, spx + dx)))
        self.var_pan_y.set(max(-1.0, min(1.0, spy + dy)))
        self._on_frame_slider()

    def _on_preview_drag_end(self, _event):
        self._drag_start = None

    # --- Controle da Câmera ---
    def start_camera(self):
        dev = self._get_selected_device()
        rw, rh = self._get_selected_resolution()
        fps = self._get_selected_fps()
        self._apply_engine_params()
        self._apply_color_params()
        self.btn_toggle.configure(text="■ Parar")
        self.engine.start(dev, rw, rh, fps)

    def stop_camera(self):
        self.engine.stop()
        self.btn_toggle.configure(text="▶ Iniciar")
        self._draw_placeholder("Transmissão parada.\nClique em 'Iniciar' para ativar a câmera virtual.")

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
            self.btn_toggle.configure(text="■ Parar")
            self._update_tray_icon(True)
        elif state == "connecting":
            self.lbl_badge.configure(text="● CONECTANDO...", fg="#fbbf24", bg="#332811")
            if self.var_preview.get():
                self._draw_placeholder("Conectando à câmera...")
        elif state == "error":
            self.lbl_badge.configure(text="● ERRO", fg="#f87171", bg="#3b1619")
            self.btn_toggle.configure(text="▶ Reconectar")
            self._draw_placeholder(f"⚠ {message}")
            self._update_tray_icon(False)
        else:
            self.lbl_badge.configure(text="● PARADO", fg="#94a3b8", bg="#1e293b")
            self.btn_toggle.configure(text="▶ Iniciar")
            self._update_tray_icon(False)

    def _draw_placeholder(self, text: str):
        self._canvas_img_id = None
        self.preview_canvas.delete("all")
        self.preview_canvas.create_text(
            PREVIEW_W // 2,
            PREVIEW_H // 2,
            text=text,
            fill="#94a3b8",
            font=("Segoe UI", 10),
            width=PREVIEW_W - 40,
            justify="center",
        )

    def _ui_tick(self):
        if self.engine.running:
            self.lbl_metrics.configure(
                text=f"Cam: {self.engine.cam_fps:4.1f} FPS | Saída: {self.engine.out_fps:4.1f} FPS • {self.engine.proc_ms:3.1f} ms"
            )
            if self.engine.preview_active:
                frame_rgb, seq = self.engine.get_preview_frame(self._last_preview_seq)
                if frame_rgb is not None:
                    self._last_preview_seq = seq
                    img = Image.fromarray(frame_rgb)
                    self._photo_ref = ImageTk.PhotoImage(image=img)
                    if self._canvas_img_id is None:
                        self.preview_canvas.delete("all")
                        self._canvas_img_id = self.preview_canvas.create_image(0, 0, anchor="nw", image=self._photo_ref)
                    else:
                        self.preview_canvas.itemconfig(self._canvas_img_id, image=self._photo_ref)
        else:
            self.lbl_metrics.configure(text="Cam: 0.0 FPS | Saída: 0.0 FPS • 0.0 ms")

        interval = 45 if (self.engine.running and self.engine.preview_active) else 350
        self.root.after(interval, self._ui_tick)

    # --- Bandeja do Sistema ---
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


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    ProCamApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
