# -*- coding: utf-8 -*-
"""
胶片齿孔修复工具
流程：反相找孔 -> 生成白色掩膜 -> 贴回原图
"""
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_NAME = "SprocketFixer"
CANVAS_W, CANVAS_H = 960, 640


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


# ---------------- 步骤1：照片定位 + 标准齿孔模板检测 ----------------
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
    从候选中心拟合等间距序列。允许中间缺孔，但不允许不规则间距。
    返回 (grid_centers, pitch, inlier_indices, residual)。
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
    centers = [float(points[chosen[k]][1]) for k in keys]
    # 用实际候选的中位数偏差校正网格起点
    offsets = [centers[n] - keys[n] * pitch for n in range(len(keys))]
    phase = float(np.median(offsets))
    first, last = keys[0], keys[-1]
    grid = [phase + k * pitch for k in range(first, last + 1)]
    return grid, float(pitch), keys, residual


def _detect_horizontal_film(img_bgr, bounds):
    """统一在横向胶片坐标中检测上下两排齿孔。"""
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = bounds
    photo_w, photo_h = x1 - x0, y1 - y0
    # 齿孔像素尺寸由整张扫描图的分辨率决定，不再随照片主体长宽变化。
    # 这可避免竖幅照片因主体短边较长而把模板估得过大。
    scan_short_side = min(h, w)
    base_w = max(24, int(round(scan_short_side * 0.039)))
    base_h = max(30, int(round(scan_short_side * 0.050)))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)
    edge = cv2.Canny(enhanced, 10, 30)

    top_start, top_end = 0, min(h, y0 + int(photo_h * 0.04))
    bot_start, bot_end = max(0, y1 - int(photo_h * 0.04)), h
    best = None

    # 在有限的标准尺寸容差内搜索；同一张图只允许一套统一尺寸
    for scale_step in range(-5, 6):
        scale = 1.0 + scale_step * 0.03
        tw = max(20, int(round(base_w * scale)))
        th = max(24, int(round(base_h * scale)))
        radius = int(round(min(tw, th) * 0.25))
        thickness = max(1, int(round(min(tw, th) * 0.018)))
        template = _rounded_rect_ring(tw, th, radius, thickness)

        top = _template_peaks(edge, template, top_start, top_end,
                              min_score=0.085, min_separation=int(w * 0.045))
        bottom = _template_peaks(edge, template, bot_start, bot_end,
                                 min_score=0.085, min_separation=int(w * 0.045))
        if len(top) < 4 or len(bottom) < 4:
            continue

        # 上下两排必须在同一横向位置对应，且匹配分数均达标
        pairs = []
        used_bottom = set()
        align_tol = max(8.0, w * 0.025)
        for a in top:
            options = [(abs(a[1] - b[1]), j, b)
                       for j, b in enumerate(bottom) if j not in used_bottom]
            if not options:
                continue
            distance, j, b = min(options, key=lambda item: item[0])
            if distance <= align_tol:
                used_bottom.add(j)
                pairs.append(((a[0] + b[0]) / 2.0,
                              (a[1] + b[1]) / 2.0, a[2], b[2]))

        if len(pairs) < 4:
            continue
        pairs.sort(key=lambda p: p[1])
        pair_points = [(p[0], p[1], 0) for p in pairs]
        fitted = _fit_regular_sequence(
            pair_points, pitch_min=tw * 2.8, pitch_max=tw * 3.8,
            tolerance=0.10
        )
        if fitted is None:
            continue
        grid, pitch, keys, residual = fitted
        # 至少四个真实的上下对应孔位，间距拟合误差必须严格受限
        if len(keys) < 4 or residual > 0.075:
            continue
        avg_score = float(np.mean([pairs[k][0] for k in range(len(pairs))]))
        score = len(keys) * 10.0 + avg_score * 5.0 - residual * 20.0
        if best is None or score > best[0]:
            best = (score, tw, th, grid, pairs, residual)

    if best is None:
        return []
    _, tw, th, grid, pairs, residual = best

    # 以两排所有有效候选的中位数确定各自中心线
    top_y = float(np.median([p[2] for p in pairs]))
    bottom_y = float(np.median([p[3] for p in pairs]))
    # 模板利用明暗反差定位齿孔轮廓；填白时只略微越过轮廓，清除残留边线。
    # 将原先 12% 的扩张收窄到 4%，避免侵入周围片基；所有齿孔仍使用统一尺寸。
    fill_w = tw * 1.04
    fill_h = th * 1.04
    boxes = []
    for center_x in grid:
        boxes.append([center_x - fill_w / 2.0, top_y - fill_h / 2.0,
                      fill_w, fill_h])
        boxes.append([center_x - fill_w / 2.0, bottom_y - fill_h / 2.0,
                      fill_w, fill_h])
    return boxes


def detect_holes(img_bgr, ksize=41, thr=0, rect_ratio=0.28):
    """
    标准齿孔检测：
    1) 定位照片主体；
    2) 自动判断横幅/竖幅胶片方向；
    3) 用统一圆角矩形模板匹配；
    4) 要求两排尺寸、位置、周期互相验证。
    不满足硬性约束时返回空结果，不冒险填白。
    """
    bounds = find_photo_bounds(img_bgr)
    if bounds is None:
        return []

    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = bounds
    if (x1 - x0) >= (y1 - y0):
        return _detect_horizontal_film(img_bgr, bounds)

    # 竖幅：顺时针旋转到统一横向坐标，检测后再映射回原图
    rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    rh, rw = rotated.shape[:2]
    rotated_bounds = (h - y1, x0, h - y0, x1)
    rotated_boxes = _detect_horizontal_film(rotated, rotated_bounds)
    boxes = []
    for x, y, bw, bh in rotated_boxes:
        boxes.append([y, h - (x + bw), bh, bw])
    return boxes


# ---------------- 按排 + 等间距补全 ----------------
def complete_grid(boxes, shape, tol=0.45):
    # detect_holes 已经完成两排配对和等间距补全；不再二次猜测或改变几何尺寸。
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
        root.title("胶片齿孔修复工具")
        root.configure(bg="#202020")
        root.resizable(False, False)

        self.img = None
        self.path = None
        self.boxes = []
        self.scale = 1.0
        self.off_x = 0
        self.off_y = 0
        self.photo = None
        self.def_w, self.def_h = 40.0, 28.0
        self._job = None

        self._build_ui()

    # ---- UI ----
    def _build_ui(self):
        top = tk.Frame(self.root, bg="#202020")
        top.pack(fill="x", padx=8, pady=6)

        tk.Button(top, text="打开图片", command=self.open_image,
                  width=10).pack(side="left", padx=3)
        tk.Button(top, text="重新检测", command=self.redetect,
                  width=10).pack(side="left", padx=3)
        tk.Button(top, text="保存结果", command=self.save,
                  width=10).pack(side="left", padx=3)

        self.var_preview = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text="预览白孔", variable=self.var_preview,
                       command=self.refresh, bg="#202020", fg="white",
                       selectcolor="#404040",
                       activebackground="#202020",
                       activeforeground="white").pack(side="left", padx=10)

        tk.Label(top, text="模式:", bg="#202020", fg="white").pack(side="left", padx=(20, 2))
        self.mode = tk.StringVar(value="view")
        for txt, val in (("浏览", "view"), ("加孔", "add"), ("删孔", "del")):
            tk.Radiobutton(top, text=txt, value=val, variable=self.mode,
                           bg="#202020", fg="white", selectcolor="#404040",
                           activebackground="#202020",
                           activeforeground="white").pack(side="left")

        self.canvas = tk.Canvas(self.root, width=CANVAS_W, height=CANVAS_H,
                                bg="#111111", highlightthickness=0)
        self.canvas.pack(padx=8, pady=4)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # 参数区
        par = tk.Frame(self.root, bg="#202020")
        par.pack(fill="x", padx=8, pady=4)

        def make_slider(parent, row, col, label, frm, to, init, cb, fmt=lambda v: str(int(v))):
            tk.Label(parent, text=label, bg="#202020", fg="white",
                     width=10, anchor="w").grid(row=row, column=col * 3,
                                                sticky="w", padx=(4, 2))
            var = tk.DoubleVar(value=init)
            ttk.Scale(parent, from_=frm, to=to, variable=var,
                      command=cb, orient="horizontal",
                      length=150).grid(row=row, column=col * 3 + 1, padx=2, pady=2)
            lbl = tk.Label(parent, text=fmt(init), bg="#202020", fg="#8fd6ff",
                           width=6, anchor="w")
            lbl.grid(row=row, column=col * 3 + 2, sticky="w")
            return var, lbl

        self.var_k, self.lbl_k = make_slider(
            par, 0, 0, "检测核大小", 11, 151, 41, self.on_detect_param)
        self.var_thr, self.lbl_thr = make_slider(
            par, 1, 0, "阈值(0=自动)", 0, 120, 0, self.on_detect_param,
            fmt=lambda v: "自动" if int(v) <= 0 else str(int(v)))
        self.var_pad, self.lbl_pad = make_slider(
            par, 0, 1, "扩边 pad", -3, 3, 0, self.on_display_param)
        self.var_radius, self.lbl_radius = make_slider(
            par, 2, 0, "圆角比例", 0, 0.5, 0.25, self.on_display_param,
            fmt=lambda v: f"{v:.2f}")

        self.status_var = tk.StringVar(value="就绪：请先打开一张已去色罩的翻拍图")
        tk.Label(self.root, textvariable=self.status_var, bg="#181818",
                 fg="#cccccc", anchor="w", padx=8).pack(fill="x")

    # ---- 参数变化 ----
    def on_detect_param(self, *_):
        self.lbl_k.config(text=str(int(self.var_k.get())))
        v = int(self.var_thr.get())
        self.lbl_thr.config(text="自动" if v <= 0 else str(v))
        self._schedule(self.redetect)

    def on_display_param(self, *_):
        self.lbl_pad.config(text=str(int(self.var_pad.get())))
        self.lbl_radius.config(text=f"{self.var_radius.get():.2f}")
        self._schedule(self.refresh)

    def _schedule(self, fn):
        if self._job is not None:
            try:
                self.root.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.root.after(250, lambda: (setattr(self, "_job", None), fn()))

    # ---- 坐标映射 ----
    def _to_image(self, cx, cy):
        return (cx - self.off_x) / self.scale, (cy - self.off_y) / self.scale

    # ---- 打开 / 检测 ----
    def open_image(self):
        path = filedialog.askopenfilename(
            title="选择已去色罩的翻拍图",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),
                       ("所有文件", "*.*")])
        if not path:
            return
        img = imread_u(path)
        if img is None:
            messagebox.showerror(APP_NAME, "无法读取该图片")
            return
        self.path = path
        self.img = img
        self.boxes = []
        self.redetect()

    def redetect(self):
        if self.img is None:
            return
        ksize = int(self.var_k.get())
        thr = int(self.var_thr.get())
        raw = detect_holes(self.img, ksize=ksize, thr=thr)
        self.boxes = complete_grid(raw, self.img.shape)

        if self.boxes:
            arr = np.array(self.boxes)
            self.def_w = float(np.median(arr[:, 2]))
            self.def_h = float(np.median(arr[:, 3]))

        self.refresh()
        if len(self.boxes) == 0:
            self.status_var.set(
                "⚠ 未检测到齿孔（齿孔与片基对比不足）。请切到【加孔】模式手动点击齿孔位置。")
        else:
            self.status_var.set(f"检测到 {len(raw)} 个候选，补全后共 {len(self.boxes)} 个齿孔")

    # ---- 重绘 ----
    def refresh(self):
        if self.img is None:
            return
        h, w = self.img.shape[:2]
        self.scale = min(CANVAS_W / float(w), CANVAS_H / float(h))
        dw, dh = int(w * self.scale), int(h * self.scale)
        self.off_x = (CANVAS_W - dw) // 2
        self.off_y = (CANVAS_H - dh) // 2

        base = self.img
        if self.var_preview.get() and self.boxes:
            mask = build_mask(self.img.shape, self.boxes,
                              pad=int(self.var_pad.get()),
                              radius=self.var_radius.get())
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
        if mode == "add":
            w, h = self.def_w, self.def_h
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
                self.boxes.pop(i)
                self.status_var.set(f"已删除 1 个孔，当前共 {len(self.boxes)} 个")
                self.refresh()

    # ---- 保存 ----
    def save(self):
        if self.img is None:
            messagebox.showinfo(APP_NAME, "请先打开图片")
            return
        if not self.boxes:
            messagebox.showinfo(APP_NAME, "没有可用的齿孔，请先检测或手动加孔")
            return
        default = os.path.splitext(os.path.basename(self.path))[0] + "_holes.jpg"
        out_path = filedialog.asksaveasfilename(
            defaultextension=".jpg", initialfile=default,
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("TIFF", "*.tif")])
        if not out_path:
            return
        mask = build_mask(self.img.shape, self.boxes,
                          pad=int(self.var_pad.get()),
                          radius=self.var_radius.get())
        out = apply_white(self.img, mask)
        if imwrite_u(out_path, out):
            self.status_var.set(f"已保存：{out_path}")
        else:
            messagebox.showerror(APP_NAME, "保存失败，请检查路径或格式")


# ---------------- 拖拽批处理模式 ----------------
def batch_mode(files):
    root = tk.Tk()
    root.withdraw()
    ok, fail = 0, []
    for f in files:
        img = imread_u(f)
        if img is None:
            fail.append(f)
            continue
        raw = detect_holes(img)
        boxes = complete_grid(raw, img.shape)
        if not boxes:
            fail.append(f)
            continue
        mask = build_mask(img.shape, boxes, pad=0, radius=0.25)
        out = apply_white(img, mask)
        base, ext = os.path.splitext(f)
        if imwrite_u(base + "_holes" + ext, out):
            ok += 1
        else:
            fail.append(f)

    msg = f"批处理完成：成功 {ok} 张"
    if fail:
        msg += f"\n失败 {len(fail)} 张（未检测到齿孔或读写失败）：\n"
        msg += "\n".join(os.path.basename(x) for x in fail[:10])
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