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


# ---------------- 步骤1：定位照片主体并检测齿孔 ----------------
def _smooth_profile(values, win):
    win = max(3, int(win) | 1)
    kernel = np.ones(win, np.float32) / win
    return np.convolve(values.astype(np.float32), kernel, mode="same")


def find_photo_bounds(img_bgr):
    """
    通过照片边缘的连续亮度变化定位主体矩形。
    返回 (x0, y0, x1, y1)。不依赖照片内容是横幅还是竖幅。
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    # 避开图像最外侧少量边缘，减少扫描黑框/文字对投影的干扰
    px = _smooth_profile(np.mean(gx[int(h * .12):int(h * .88), :], axis=0), max(9, w // 180))
    py = _smooth_profile(np.mean(gy[:, int(w * .08):int(w * .92)], axis=1), max(9, h // 180))

    def strongest_pair(profile, length, margin=.035):
        lo = int(length * margin)
        hi = int(length * (1 - margin))
        left_end = int(length * .42)
        right_start = int(length * .58)
        a0, a1 = lo, min(hi, left_end)
        b0, b1 = max(lo, right_start), hi
        if a1 <= a0 or b1 <= b0:
            return None
        i = a0 + int(np.argmax(profile[a0:a1]))
        j = b0 + int(np.argmax(profile[b0:b1]))
        # 两条边必须围出主体的大部分区域
        if j - i < length * .42:
            return None
        baseline = float(np.median(profile))
        if profile[i] < max(3.0, baseline * 1.8) or profile[j] < max(3.0, baseline * 1.8):
            return None
        return i, j

    xp = strongest_pair(px, w)
    yp = strongest_pair(py, h)
    if xp is None or yp is None:
        return 0, 0, w, h
    x0, x1 = xp
    y0, y1 = yp
    # 防止误把内部物体边缘当作照片边界
    if (x1 - x0) < w * .45 or (y1 - y0) < h * .35:
        return 0, 0, w, h
    return x0, y0, x1, y1


def _detect_in_edge_bands(img_bgr, ksize=41, thr=0):
    """仅在照片主体两条长边外侧寻找候选，排除照片内容中的黑色物体。"""
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = find_photo_bounds(img_bgr)
    # 搜索区只覆盖主体边缘外侧；横竖方向由主体矩形自动决定
    horizontal = (x1 - x0) >= (y1 - y0)
    if horizontal:
        bands = [
            (max(0, y0 - int(h * .025)), 0, min(h, y0 + int(h * .015)), w),
            (max(0, y1 - int(h * .015)), 0, min(h, y1 + int(h * .025)), w),
        ]
    else:
        bands = [
            (0, max(0, x0 - int(w * .025)), h, min(w, x0 + int(w * .015))),
            (0, max(0, x1 - int(w * .015)), h, min(w, x1 + int(w * .025))),
        ]

    inv = 255 - img_bgr
    gray = cv2.cvtColor(inv, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    ksize = max(11, int(ksize) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    if thr <= 0:
        t, _ = cv2.threshold(top_hat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        t = max(float(t), 10.0)
    else:
        t = float(thr)
    _, binary = cv2.threshold(top_hat, t, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    boxes = []
    photo_w, photo_h = max(1, x1 - x0), max(1, y1 - y0)
    # 齿孔大小随扫描分辨率变化，不使用固定像素阈值
    scale = max(photo_w, photo_h)
    min_side = max(6, int(scale * .012))
    max_side = max(min_side + 1, int(scale * .105))
    for ya, xa, yb, xb in bands:
        if yb <= ya or xb <= xa:
            continue
        roi = binary[ya:yb, xa:xb]
        cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            rx, ry, rw, rh = cv2.boundingRect(c)
            bw, bh = rw, rh
            if min(bw, bh) < min_side or max(bw, bh) > max_side:
                continue
            ratio = max(bw / float(max(1, bh)), bh / float(max(1, bw)))
            if ratio > 1.9:
                continue
            if cv2.contourArea(c) / float(max(1, bw * bh)) < .28:
                continue
            boxes.append([float(xa + rx), float(ya + ry), float(bw), float(bh)])
    return boxes


def detect_holes(img_bgr, ksize=41, thr=0, rect_ratio=0.28):
    """
    自动定位照片主体，只在两条胶片长边外侧检测。
    照片主体旋转为竖幅时，搜索边也随矩形方向自动切换。
    """
    return _detect_in_edge_bands(img_bgr, ksize=ksize, thr=thr)


# ---------------- 按排 + 等间距补全 ----------------
def complete_grid(boxes, shape, tol=0.45):
    if not boxes:
        return []
    b = np.array(boxes, dtype=float)
    if len(b) < 3:
        return b.tolist()

    cx = b[:, 0] + b[:, 2] / 2.0
    cy = b[:, 1] + b[:, 3] / 2.0
    bw, bh = b[:, 2], b[:, 3]

    # 孔的长边水平 → 两排是上下分布
    long_horizontal = np.median(bw / np.maximum(bh, 1e-6)) > 1.0
    sep = cy if long_horizontal else cx        # 分排方向
    run = cx if long_horizontal else cy        # 沿排方向

    order = np.argsort(sep)
    s = sep[order]
    groups = []
    if len(s) >= 4:
        gaps = np.diff(s)
        gi = int(np.argmax(gaps))
        size_sep = np.median(bh if long_horizontal else bw)
        if gaps[gi] > 1.8 * size_sep:          # 两排分离显著
            groups = [order[:gi + 1], order[gi + 1:]]
    if not groups:
        groups = [order]

    out = []
    for g in groups:
        if len(g) == 0:
            continue
        g = g[np.argsort(run[g])]
        u, v = run[g], sep[g]

        # 剔除不在这条排上的离群点
        v_med = np.median(v)
        v_dev = np.abs(v - v_med)
        thr_v = max(np.median(v_dev) * 4.0,
                    0.6 * np.median(bh if long_horizontal else bw))
        keep = v_dev <= thr_v
        if keep.sum() >= 2:
            g, u, v = g[keep], run[g[keep]], sep[g[keep]]

        if len(g) < 2:
            out.extend(b[g].tolist())
            continue

        du = np.diff(u)
        du = du[du > 0]
        if len(du) == 0:
            out.extend(b[g].tolist())
            continue
        # 用偏小的间距估 pitch，防止缺孔把中位数拉大
        pitch = float(np.median(du[du <= np.percentile(du, 60)]))

        w_m = float(np.median(bw[g]))
        h_m = float(np.median(bh[g]))
        v_m = float(np.median(v))

        u0, u1 = float(u.min()), float(u.max())
        n = int(round((u1 - u0) / pitch)) + 1
        for i in range(n):
            ui = u0 + i * pitch
            if np.min(np.abs(u - ui)) > tol * pitch:      # 缺失则补
                if long_horizontal:
                    out.append([ui - w_m / 2, v_m - h_m / 2, w_m, h_m])
                else:
                    out.append([v_m - w_m / 2, ui - h_m / 2, w_m, h_m])
        out.extend(b[g].tolist())
    return out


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