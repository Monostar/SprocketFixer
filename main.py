# -*- coding: utf-8 -*-
"""
胶片齿孔修复工具
流程：照片/胶片方向定位 -> 原图齿孔候选识别 -> 尺寸/周期校验 -> 实际中心定位 -> 固定比例掩膜
"""
import os
import sys
import platform
import numpy as np
import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_NAME = "SprocketFixer"
CANVAS_W, CANVAS_H = 1040, 680


# ---------------- 文件读写（兼容中文路径） ----------------
def imread_u(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_u(path, img):
    ext = os.path.splitext(path)[1] or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        buf.tofile(path)
    return ok


# ---------------- 步骤1：照片定位 + 原图齿孔定位（尺寸作为识别约束） ----------------
def find_photo_bounds(img_bgr):
    """
    定位中间照片主体。若无法可靠定位，返回 None，禁止盲目填白。
    返回 (x0, y0, x1, y1)。
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    threshold = int(np.clip(otsu, 25, 130))
    binary = (gray > threshold).astype(np.uint8)

    k = max(15, int(min(h, w) * 0.022) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary, 8)

    # 优先选择覆盖画面中央、面积足够大的主体区域
    candidates = []
    cx, cy = w / 2.0, h / 2.0
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if bw < w * 0.45 or bh < h * 0.35 or area < h * w * 0.12:
            continue
        dist = np.hypot((centers[i][0] - cx) / w, (centers[i][1] - cy) / h)
        score = area / float(h * w) - dist * 0.35
        candidates.append((score, x, y, x + bw, y + bh))
    if not candidates:
        return None
    _, x0, y0, x1, y1 = max(candidates, key=lambda item: item[0])
    if (x1 - x0) < w * 0.45 or (y1 - y0) < h * 0.35:
        return None
    # 竖幅底片的暗色边缘容易被照片中的建筑/阴影连通区域干扰。
    # 此时用照片中央区域的亮度投影，重新定位左右及上下边界。
    if (x1 - x0) < (y1 - y0):
        px = gray[int(h * 0.25):int(h * 0.75), :].mean(axis=0)
        sx = np.convolve(px, np.ones(21, dtype=np.float32) / 21.0, mode="same")
        dx = np.gradient(sx)
        lx, rx = int(w * 0.10), int(w * 0.45)
        rx0, rx1 = int(w * 0.55), int(w * 0.92)
        refined_x0 = lx + int(np.argmax(dx[lx:rx]))
        refined_x1 = rx0 + int(np.argmin(dx[rx0:rx1]))

        py = gray[:, int(w * 0.35):int(w * 0.65)].mean(axis=1)
        sy = np.convolve(py, np.ones(21, dtype=np.float32) / 21.0, mode="same")
        dy = np.gradient(sy)
        ty0, ty1 = int(h * 0.02), int(h * 0.25)
        by0, by1 = int(h * 0.75), int(h * 0.99)
        refined_y0 = ty0 + int(np.argmax(dy[ty0:ty1]))
        refined_y1 = by0 + int(np.argmin(dy[by0:by1]))

        if (refined_x1 - refined_x0) > w * 0.35 and (refined_y1 - refined_y0) > h * 0.45:
            x0, y0, x1, y1 = refined_x0, refined_y0, refined_x1, refined_y1

    return int(x0), int(y0), int(x1), int(y1)


def _rounded_rect_mask(width, height, radius):
    width, height = int(width), int(height)
    radius = max(2, min(int(radius), width // 2, height // 2))
    mask = np.zeros((height, width), np.uint8)
    cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
    for cx, cy in ((radius, radius), (width - 1 - radius, radius),
                   (radius, height - 1 - radius),
                   (width - 1 - radius, height - 1 - radius)):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def _rounded_rect_ring(width, height, radius, thickness):
    outer = _rounded_rect_mask(width, height, radius)
    t = max(1, int(thickness))
    inner = _rounded_rect_mask(width - 2 * t, height - 2 * t,
                               max(2, radius - t))
    ring = outer.copy()
    ring[t:height - t, t:width - t] = cv2.bitwise_and(
        ring[t:height - t, t:width - t], cv2.bitwise_not(inner))
    return ring



def _enhance_film_edges(gray):
    """
    增强低反差片基上的微弱齿孔信号：
    CLAHE 拉开局部层次，背景估计消除缓慢亮度漂移，
    同时保留亮/暗两种极性的局部结构。
    返回增强灰度图和边缘图；增强图仅用于检测，不参与最终输出。
    """
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    sigma = max(9.0, min(gray.shape[:2]) * 0.025)
    background = cv2.GaussianBlur(clahe, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bright = cv2.subtract(clahe, background)
    dark = cv2.subtract(background, clahe)
    local_contrast = cv2.max(bright, dark)

    # 将极弱信号拉伸，但以百分位限制极端划痕/高光对动态范围的支配。
    lo, hi = np.percentile(local_contrast, (1.0, 99.7))
    if hi <= lo:
        normalized = clahe
    else:
        normalized = np.clip(
            (local_contrast.astype(np.float32) - lo) * 255.0 / (hi - lo),
            0, 255
        ).astype(np.uint8)
    enhanced = cv2.addWeighted(clahe, 0.35, normalized, 0.65, 0)
    edges = cv2.Canny(enhanced, 18, 55)
    return enhanced, edges


def _filter_row_points(points, max_residual):
    """
    用候选之间的中位斜率估计胶片边缘走向，剔除偏离该行的文字/灰尘候选。
    不生成新点，只返回输入候选中的真实位置。
    """
    if len(points) < 4:
        return []
    xs = np.asarray([p[1] for p in points], dtype=np.float32)
    ys = np.asarray([p[2] for p in points], dtype=np.float32)
    slopes = []
    for i in range(len(xs)):
        dx = xs[i + 1:] - xs[i]
        valid = np.abs(dx) > 1
        if np.any(valid):
            slopes.extend(((ys[i + 1:][valid] - ys[i]) / dx[valid]).tolist())
    if not slopes:
        return []
    slope = float(np.median(slopes))
    intercept = float(np.median(ys - slope * xs))
    residual = np.abs(ys - (slope * xs + intercept))
    inliers = [points[i] for i in range(len(points)) if residual[i] <= max_residual]
    if len(inliers) < 4:
        return []
    return sorted(inliers, key=lambda p: p[1])


def _row_is_consistent(points, max_residual):
    """兼容测试与调用：判断是否至少存在四个同排真实候选。"""
    return len(_filter_row_points(points, max_residual)) >= 4


def _template_peaks(edge_map, template, y_start, y_end, min_score=0.085,
                    min_separation=0):
    th, tw = template.shape[:2]
    y_end = min(int(y_end), edge_map.shape[0])
    y_start = max(0, int(y_start))
    if y_end - y_start < th or edge_map.shape[1] < tw:
        return []
    response = cv2.matchTemplate(edge_map, template, cv2.TM_CCOEFF_NORMED)
    region = response[y_start:y_end - th + 1, :]
    local = cv2.dilate(region, np.ones((13, 13), np.uint8))
    yy, xx = np.where((region >= local) & (region >= min_score))
    found = sorted(
        [(float(region[y, x]), float(x + tw / 2.0),
          float(y + y_start + th / 2.0)) for y, x in zip(yy, xx)],
        reverse=True
    )
    selected = []
    separation = max(int(min_separation), int(tw * 0.75))
    for item in found:
        if all(abs(item[1] - old[1]) >= separation for old in selected):
            selected.append(item)
    return selected


def _fit_regular_sequence(points, pitch_min, pitch_max, tolerance):
    """
    从真实候选中心拟合等间距关系，用于剔除误检。
    只返回原图中实际存在的内点，不生成缺失孔位。
    """
    if len(points) < 4:
        return None
    xs = np.array(sorted([p[1] for p in points]), dtype=np.float32)
    best = None
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            delta = float(xs[j] - xs[i])
            for multiple in (1, 2, 3):
                pitch = delta / multiple
                if pitch < pitch_min or pitch > pitch_max:
                    continue
                phase = xs[i]
                indices = np.rint((xs - phase) / pitch).astype(int)
                errors = np.abs(xs - (phase + indices * pitch))
                keep = errors <= tolerance * pitch
                # 每个格点最多保留一个候选
                chosen = {}
                for idx in np.where(keep)[0]:
                    key = int(indices[idx])
                    if key not in chosen or errors[idx] < errors[chosen[key]]:
                        chosen[key] = int(idx)
                if len(chosen) < 4:
                    continue
                keys = sorted(chosen)
                residual = float(np.mean([
                    errors[chosen[key]] / pitch for key in keys
                ]))
                # 奖励更多匹配孔位，惩罚较大的拟合残差
                score = len(keys) - residual * 1.5
                if best is None or score > best[0]:
                    best = (score, pitch, chosen, residual, phase)
    if best is None:
        return None
    _, pitch, chosen, residual, _ = best
    keys = sorted(chosen)
    # 只返回原图中真实检测到、且通过周期性校验的候选点。
    # 绝不根据网格生成缺失位置，避免凭空制造齿孔。
    inlier_points = [points[chosen[k]] for k in keys]
    return inlier_points, float(pitch), keys, residual


def _detect_horizontal_film(img_bgr, bounds=None):
    """
    在统一的横向胶片坐标中检测上下两排齿孔。
    齿孔标准尺寸由扫描图长边比例决定；尺寸约束候选匹配，最终中心必须来自原图真实检测。
    """
    h, w = img_bgr.shape[:2]
    long_edge = float(max(h, w))
    standard_w = max(12, int(round(long_edge * 0.0527)))
    standard_h = max(12, int(round(long_edge * 0.0732)))

    # 只在照片主体外侧的胶片边缘带搜索；边界不可靠时使用固定安全区域。
    top_end = int(h * 0.16)
    bottom_start = int(h * 0.78)
    if bounds is not None:
        _, by0, _, by1 = bounds
        photo_h = max(1, by1 - by0)
        if by0 > h * 0.08:
            top_end = min(top_end, int(by0 + photo_h * 0.04))
        if by1 < h * 0.92:
            bottom_start = max(bottom_start, int(by1 - photo_h * 0.04))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    enhanced, edge = _enhance_film_edges(gray)
    best = None

    # 检测模板只允许小幅缩放；最终填白尺寸始终使用标准比例。
    for scale_step in range(-4, 5):
        scale = 1.0 + scale_step * 0.02
        tw = max(12, int(round(standard_w * scale)))
        th = max(12, int(round(standard_h * scale)))
        template = _rounded_rect_ring(
            tw, th, int(round(min(tw, th) * 0.25)),
            max(1, int(round(min(tw, th) * 0.018)))
        )
        top = _template_peaks(
            edge, template, 0, top_end,
            min_score=0.085, min_separation=int(w * 0.045)
        )
        bottom = _template_peaks(
            edge, template, bottom_start, h,
            min_score=0.085, min_separation=int(w * 0.045)
        )
        if len(top) < 4 or len(bottom) < 4:
            continue
        # 上下两排必须各自符合胶片边缘的连续走向；不能让单个文字/灰尘候选
        # 因为横向间距碰巧正确就混入齿孔序列。
        row_tolerance = max(4.0, standard_h * 0.22)
        top = _filter_row_points(top, row_tolerance)
        bottom = _filter_row_points(bottom, row_tolerance)
        if len(top) < 4 or len(bottom) < 4:
            continue

        pairs = []
        used_bottom = set()
        align_tol = max(8.0, standard_w * 0.35)
        for a in top:
            options = [
                (abs(a[1] - b[1]), j, b)
                for j, b in enumerate(bottom) if j not in used_bottom
            ]
            if not options:
                continue
            distance, j, b = min(options, key=lambda item: item[0])
            if distance <= align_tol:
                used_bottom.add(j)
                # 保留上下排各自的真实中心；平均 X 只用于周期性校验，
                # 不能把一排的位置强行复制到另一排。
                pairs.append((
                    (a[0] + b[0]) / 2.0,
                    (a[1] + b[1]) / 2.0,
                    a[1], a[2], b[1], b[2]
                ))
        if len(pairs) < 4:
            continue

        pairs.sort(key=lambda item: item[1])
        fitted = _fit_regular_sequence(
            pairs,
            pitch_min=standard_w * 1.8,
            pitch_max=standard_w * 2.8,
            tolerance=0.10
        )
        if fitted is None:
            continue
        inlier_pairs, pitch, keys, residual = fitted
        if len(inlier_pairs) < 4 or residual > 0.075:
            continue

        average_score = float(np.mean([p[0] for p in inlier_pairs]))
        score = len(inlier_pairs) * 10.0 + average_score * 5.0 - residual * 20.0
        if best is None or score > best[0]:
            best = (score, inlier_pairs, residual, pitch)

    if best is None:
        return []

    _, inlier_pairs, residual, pitch = best

    # 位置只取自原图中实际匹配到的上下排齿孔中心。
    # 固定比例尺寸用于约束检测和生成填充框，不用于推算/补造位置。
    return _boxes_from_detected_pairs(inlier_pairs, standard_w, standard_h)


def _boxes_from_detected_pairs(pairs, standard_w, standard_h):
    """将标准尺寸放到真实检测中心；不插值、不补齐任何未检测位置。"""
    boxes = []
    for _score, _mean_x, top_x, top_y, bottom_x, bottom_y in pairs:
        boxes.append([
            float(top_x) - standard_w / 2.0,
            float(top_y) - standard_h / 2.0,
            float(standard_w), float(standard_h)
        ])
        boxes.append([
            float(bottom_x) - standard_w / 2.0,
            float(bottom_y) - standard_h / 2.0,
            float(standard_w), float(standard_h)
        ])
    return boxes

def detect_holes(img_bgr, ksize=41, thr=0, rect_ratio=0.28):
    """
    统一检测横幅和竖幅底片。
    先检查照片主体，再按扫描图方向统一坐标，只在胶片两端的边缘带检测。
    齿孔尺寸由扫描图长边比例约束检测，位置只采用原图实际识别到的候选点。
    """
    bounds = find_photo_bounds(img_bgr)
    if bounds is None:
        return []

    h, w = img_bgr.shape[:2]
    if w >= h:
        return _detect_horizontal_film(img_bgr, bounds)

    rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    rotated_bounds = find_photo_bounds(rotated)
    boxes = _detect_horizontal_film(rotated, rotated_bounds)
    return [[y, h - (x + bw), bh, bw] for x, y, bw, bh in boxes]

# ---------------- 按排校验（只筛选，不生成缺失位置） ----------------
def complete_grid(boxes, shape, tol=0.45):
    # 只保留真实检测框；不按网格补齐未检测到的齿孔。
    return list(boxes)


# ---------------- 步骤2：生成白色掩膜 ----------------
def build_mask(shape, boxes, pad=0, radius=0.25):
    H, W = shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for x, y, w, h in boxes:
        x0 = int(round(x)) - pad
        y0 = int(round(y)) - pad
        x1 = int(round(x + w)) + pad
        y1 = int(round(y + h)) + pad
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W - 1, x1), min(H - 1, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        r = int(radius * min(x1 - x0, y1 - y0))
        r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
        if r <= 0:
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
        else:
            cv2.rectangle(mask, (x0 + r, y0), (x1 - r, y1), 255, -1)
            cv2.rectangle(mask, (x0, y0 + r), (x1, y1 - r), 255, -1)
            for c in ((x0 + r, y0 + r), (x1 - r, y0 + r),
                      (x0 + r, y1 - r), (x1 - r, y1 - r)):
                cv2.circle(mask, c, r, 255, -1)
    return mask


# ---------------- 步骤3：把白色贴回原图 ----------------
def apply_white(img_bgr, mask, color=255):
    # 硬掩膜填充：被选中的每个像素直接设为纯白，不做羽化混合。
    out = img_bgr.copy()
    out[mask > 0] = (int(color), int(color), int(color))
    return out


# ---------------- GUI ----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("SprocketFixer")
        root.configure(bg="#F5F5F7")
        root.geometry("1160x850")
        root.minsize(980, 720)

        self.img = None
        self.path = None
        self.boxes = []
        self.history = []
        self.scale = 1.0
        self.off_x = 0
        self.off_y = 0
        self.photo = None
        self.def_w, self.def_h = 40.0, 28.0
        self._job = None

        self._setup_style()
        self._build_ui()

    def _setup_style(self):
        style = ttk.Style(self.root)
        available = style.theme_names()
        # macOS 使用系统 Aqua 控件；其他平台使用 clam 并统一配色。
        preferred = "aqua" if platform.system() == "Darwin" and "aqua" in available else "clam"
        try:
            style.theme_use(preferred)
        except tk.TclError:
            pass
        style.configure("App.TFrame", background="#F5F5F7")
        style.configure("Card.TFrame", background="#FFFFFF")
        style.configure("Title.TLabel", background="#F5F5F7", foreground="#1D1D1F",
                        font=("SF Pro Display", 22, "bold"))
        style.configure("Subtitle.TLabel", background="#F5F5F7", foreground="#86868B",
                        font=("SF Pro Text", 10))
        style.configure("Section.TLabel", background="#FFFFFF", foreground="#1D1D1F",
                        font=("SF Pro Text", 10, "bold"))
        style.configure("Status.TLabel", background="#FFFFFF", foreground="#6E6E73",
                        font=("SF Pro Text", 10))
        style.configure("Primary.TButton", font=("SF Pro Text", 10, "bold"),
                        padding=(16, 9), background="#007AFF", foreground="#FFFFFF")
        style.map("Primary.TButton",
                  background=[("active", "#0066D6"), ("disabled", "#AABED6")],
                  foreground=[("disabled", "#F5F5F7")])
        style.configure("Secondary.TButton", font=("SF Pro Text", 10),
                        padding=(13, 9), background="#E8E8ED", foreground="#1D1D1F")
        style.map("Secondary.TButton", background=[("active", "#DADAE0")])
        style.configure("Tool.TButton", font=("SF Pro Text", 9),
                        padding=(10, 7), background="#F5F5F7", foreground="#1D1D1F")
        style.map("Tool.TButton", background=[("active", "#E5E5EA")])
        style.configure("TCheckbutton", background="#FFFFFF", foreground="#424245",
                        font=("SF Pro Text", 9))
        style.configure("TRadiobutton", background="#FFFFFF", foreground="#424245",
                        font=("SF Pro Text", 9))

    # ---- UI ----
    def _build_ui(self):
        shell = ttk.Frame(self.root, style="App.TFrame", padding=(24, 20, 24, 18))
        shell.pack(fill="both", expand=True)

        header = ttk.Frame(shell, style="App.TFrame")
        header.pack(fill="x", pady=(0, 16))
        heading = ttk.Frame(header, style="App.TFrame")
        heading.pack(side="left", fill="x", expand=True)
        ttk.Label(heading, text="SprocketFixer", style="Title.TLabel").pack(anchor="w")
        ttk.Label(heading, text="胶片齿孔识别与修复", style="Subtitle.TLabel").pack(anchor="w", pady=(3, 0))
        ttk.Button(header, text="选择照片", style="Primary.TButton",
                   command=self.open_image).pack(side="right", padx=(8, 0))

        toolbar = ttk.Frame(shell, style="Card.TFrame", padding=(14, 10))
        toolbar.pack(fill="x", pady=(0, 12))
        ttk.Button(toolbar, text="重新检测", style="Tool.TButton",
                   command=self.redetect).pack(side="left", padx=(0, 7))
        ttk.Button(toolbar, text="保存结果", style="Tool.TButton",
                   command=self.save).pack(side="left", padx=(0, 7))
        ttk.Button(toolbar, text="撤销", style="Tool.TButton",
                   command=self.undo_edit).pack(side="left", padx=(0, 14))

        self.var_preview = tk.BooleanVar(value=False)
        ttk.Checkbutton(toolbar, text="预览修复效果", variable=self.var_preview,
                        command=self.refresh).pack(side="left", padx=(0, 18))

        ttk.Label(toolbar, text="编辑工具", style="Section.TLabel").pack(side="left", padx=(0, 8))
        self.mode = tk.StringVar(value="view")
        for txt, val in (("浏览", "view"), ("手动点孔", "add"), ("删除齿孔", "del")):
            ttk.Radiobutton(toolbar, text=txt, value=val, variable=self.mode).pack(side="left", padx=5)

        workspace = ttk.Frame(shell, style="Card.TFrame", padding=10)
        workspace.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(workspace, width=CANVAS_W, height=CANVAS_H,
                                bg="#ECECF0", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.root.bind("<Command-z>", lambda _event: self.undo_edit())
        self.root.bind("<Control-z>", lambda _event: self.undo_edit())

        footer = ttk.Frame(shell, style="Card.TFrame", padding=(14, 10))
        footer.pack(fill="x", pady=(12, 0))
        self.status_var = tk.StringVar(value="准备就绪 · 可多选照片批量处理；单张照片支持自动识别与手动校正")
        ttk.Label(footer, textvariable=self.status_var, style="Status.TLabel",
                  anchor="w").pack(fill="x")

    def _on_canvas_resize(self, _event=None):
        if self.img is not None:
            self.refresh()

    # ---- 坐标映射 ----
    def _to_image(self, cx, cy):
        return (cx - self.off_x) / self.scale, (cy - self.off_y) / self.scale

    # ---- 打开 / 检测 ----
    def open_image(self):
        paths = filedialog.askopenfilenames(
            title="选择照片（可按住 Command 多选）",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),
                       ("所有文件", "*.*")])
        if not paths:
            return

        # 单张照片进入交互式预览；多张照片直接进入批量处理流程。
        if len(paths) > 1:
            output_dir = filedialog.askdirectory(title=f"为 {len(paths)} 张照片选择结果保存位置")
            if not output_dir:
                self.status_var.set(f"已选择 {len(paths)} 张照片，已取消批量处理")
                return
            self.status_var.set(f"正在逐张识别并处理 {len(paths)} 张照片…")
            self.root.update_idletasks()
            ok, failed = process_batch(paths, output_dir)
            summary = f"批量处理完成：成功 {ok} 张，失败 {len(failed)} 张。\n结果保存位置：{output_dir}"
            if failed:
                summary += "\n\n未成功处理的文件：\n"
                summary += "\n".join(os.path.basename(p) for p in failed[:15])
                if len(failed) > 15:
                    summary += f"\n另有 {len(failed) - 15} 个文件未列出。"
            self.status_var.set(f"批量处理完成 · 成功 {ok} 张 · 失败 {len(failed)} 张")
            messagebox.showinfo(APP_NAME, summary)
            return

        path = paths[0]
        img = imread_u(path)
        if img is None:
            messagebox.showerror(APP_NAME, "无法读取该图片")
            return
        self.path = path
        self.img = img
        image_h, image_w = img.shape[:2]
        long_edge = float(max(image_h, image_w))
        if image_h > image_w:
            self.def_w = long_edge * 0.0732
            self.def_h = long_edge * 0.0527
        else:
            self.def_w = long_edge * 0.0527
            self.def_h = long_edge * 0.0732
        self.boxes = []
        self.history = []
        self.redetect()

    def redetect(self):
        if self.img is None:
            return
        raw = detect_holes(self.img)
        self.boxes = complete_grid(raw, self.img.shape)
        self.history = []

        if self.boxes:
            arr = np.array(self.boxes)
            self.def_w = float(np.median(arr[:, 2]))
            self.def_h = float(np.median(arr[:, 3]))

        self.refresh()
        if len(self.boxes) == 0:
            self.status_var.set(
                "⚠ 自动识别没有达到可信度。可切换【手动点孔】，逐个点击真实齿孔中心；支持撤销。")
        else:
            self.status_var.set(f"实际识别并通过排列校验：{len(self.boxes)} 个齿孔")

    # ---- 重绘 ----
    def refresh(self):
        if self.img is None:
            return
        h, w = self.img.shape[:2]
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        self.scale = min(canvas_w / float(w), canvas_h / float(h))
        dw, dh = int(w * self.scale), int(h * self.scale)
        self.off_x = (canvas_w - dw) // 2
        self.off_y = (canvas_h - dh) // 2

        base = self.img
        if self.var_preview.get() and self.boxes:
            mask = build_mask(self.img.shape, self.boxes,
                              pad=0, radius=0.25)
            base = apply_white(self.img, mask)

        disp = cv2.resize(base, (dw, dh), interpolation=cv2.INTER_AREA)
        for x, y, bw, bh in self.boxes:
            p1 = (int(x * self.scale), int(y * self.scale))
            p2 = (int((x + bw) * self.scale), int((y + bh) * self.scale))
            cv2.rectangle(disp, p1, p2, (0, 80, 255), 1)

        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(self.off_x, self.off_y, anchor="nw",
                                 image=self.photo)

    # ---- 画布交互 ----
    def on_canvas_click(self, event):
        if self.img is None:
            return
        mode = self.mode.get()
        ix, iy = self._to_image(event.x, event.y)
        image_h, image_w = self.img.shape[:2]
        if not (0 <= ix < image_w and 0 <= iy < image_h):
            return
        if mode == "add":
            w, h = self.def_w, self.def_h
            self.history.append([b.copy() for b in self.boxes])
            self.boxes.append([ix - w / 2, iy - h / 2, w, h])
            self.status_var.set(f"已添加 1 个孔，当前共 {len(self.boxes)} 个")
            self.refresh()
        elif mode == "del":
            if not self.boxes:
                return
            arr = np.array(self.boxes)
            cxs = arr[:, 0] + arr[:, 2] / 2
            cys = arr[:, 1] + arr[:, 3] / 2
            d = np.hypot(cxs - ix, cys - iy)
            i = int(np.argmin(d))
            if d[i] < max(arr[i, 2], arr[i, 3]) * 1.2:
                self.history.append([b.copy() for b in self.boxes])
                self.boxes.pop(i)
                self.status_var.set(f"已删除 1 个孔，当前共 {len(self.boxes)} 个")
                self.refresh()

    def undo_edit(self):
        if not self.history:
            self.status_var.set("没有可撤销的手动修改")
            return
        self.boxes = self.history.pop()
        self.status_var.set(f"已撤销上一步 · 当前共 {len(self.boxes)} 个齿孔")
        self.refresh()

    # ---- 保存 ----
    def save(self):
        if self.img is None:
            messagebox.showinfo(APP_NAME, "请先打开图片")
            return
        if not self.boxes:
            messagebox.showinfo(APP_NAME, "没有可用的齿孔，请先检测或手动加孔")
            return
        default = os.path.splitext(os.path.basename(self.path))[0] + "_holes.png"
        out_path = filedialog.asksaveasfilename(
            defaultextension=".png", initialfile=default,
            filetypes=[("PNG", "*.png"), ("TIFF", "*.tif *.tiff")])
        if not out_path:
            return
        if os.path.splitext(out_path)[1].lower() in (".jpg", ".jpeg"):
            messagebox.showwarning(APP_NAME, "JPEG 是有损格式，无法保证齿孔保存后仍为纯白。请使用 PNG 或 TIFF。")
            return
        mask = build_mask(self.img.shape, self.boxes,
                          pad=0, radius=0.25)
        out = apply_white(self.img, mask)
        if imwrite_u(out_path, out):
            self.status_var.set(f"已保存：{out_path}")
        else:
            messagebox.showerror(APP_NAME, "保存失败，请检查路径或格式")


# ---------------- 批量处理（每张照片独立检测） ----------------
def process_batch(files, output_dir):
    ok, failed = 0, []
    os.makedirs(output_dir, exist_ok=True)

    for f in files:
        img = imread_u(f)
        if img is None:
            failed.append(f)
            continue

        # 每张照片独立定位主体、识别真实齿孔并校验；不复用其他照片的位置。
        raw = detect_holes(img)
        boxes = complete_grid(raw, img.shape)
        if not boxes:
            failed.append(f)
            continue

        mask = build_mask(img.shape, boxes, pad=0, radius=0.25)
        out = apply_white(img, mask)

        stem = os.path.splitext(os.path.basename(f))[0]
        output_path = os.path.join(output_dir, stem + "_holes.png")
        suffix = 2
        while os.path.exists(output_path):
            output_path = os.path.join(output_dir, f"{stem}_holes_{suffix}.png")
            suffix += 1

        # 统一输出 PNG，确保填充区域保持纯白。
        if imwrite_u(output_path, out):
            ok += 1
        else:
            failed.append(f)

    return ok, failed


# ---------------- 命令行拖拽批处理兼容 ----------------
def batch_mode(files):
    root = tk.Tk()
    root.withdraw()
    output_dir = filedialog.askdirectory(title="选择批量处理结果保存文件夹")
    if output_dir:
        ok, failed = process_batch(files, output_dir)
        msg = f"批处理完成：成功 {ok} 张，失败 {len(failed)} 张"
        if failed:
            msg += "\n" + "\n".join(os.path.basename(x) for x in failed[:15])
        messagebox.showinfo(APP_NAME, msg)
    root.destroy()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if os.path.isfile(a)]
    if args:
        batch_mode(args)
    else:
        root = tk.Tk()
        App(root)
        root.mainloop()
