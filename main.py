# -*- coding: utf-8 -*-
"""
胶片齿孔修复工具
流程：定位齿孔矩形边缘并计算中心 -> 共线/等间距验证 -> 固定比例掩膜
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


def _contrast_energy(img_bgr):
    """多通道局部反差：同时保留亮/暗极性与低饱和度彩色痕迹。"""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0]
    aa = lab[:, :, 1].astype(np.float32)
    bb = lab[:, :, 2].astype(np.float32)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(light)
    base_l = cv2.GaussianBlur(clahe, (0, 0), sigmaX=9, sigmaY=4)
    base_a = cv2.GaussianBlur(aa, (0, 0), sigmaX=9, sigmaY=4)
    base_b = cv2.GaussianBlur(bb, (0, 0), sigmaX=9, sigmaY=4)
    local_l = np.abs(clahe.astype(np.float32) - base_l)
    local_c = np.sqrt((aa - base_a) ** 2 + (bb - base_b) ** 2)
    return cv2.blur(local_l + 0.7 * local_c, (7, 5))


def _sample_profile(profile, x):
    """在候选中心附近取局部峰值，降低亚像素取整和扫描抖动影响。"""
    xi = int(round(float(x)))
    lo, hi = max(0, xi - 3), min(len(profile), xi + 4)
    return float(np.max(profile[lo:hi])) if hi > lo else 0.0


def _validate_row_geometry(points, standard_h):
    """
    对已经从真实齿孔轮廓得到的中心点做几何验证。
    points 为 (score, center_x, center_y)；这里只验证，不移动或生成中心点。
    """
    if len(points) != 8:
        return False, {"reason": "每排必须识别到 8 个真实齿孔"}

    pts = np.asarray([[p[1], p[2]] for p in sorted(points, key=lambda p: p[1])],
                     dtype=np.float32)
    dx = np.diff(pts[:, 0])
    if np.any(dx <= 0):
        return False, {"reason": "中心点横向顺序异常"}

    pitch = float(np.median(dx))
    spacing_rms = float(np.sqrt(np.mean((dx - pitch) ** 2)))
    spacing_max = float(np.max(np.abs(dx - pitch)))
    if spacing_rms > max(2.5, pitch * 0.025) or spacing_max > pitch * 0.06:
        return False, {
            "reason": "相邻齿孔中心间距不均匀",
            "spacing_rms": spacing_rms,
            "pitch": pitch
        }

    # 允许整排有轻微倾斜，但中心点必须贴近同一条直线。
    slope, intercept = np.polyfit(pts[:, 0], pts[:, 1], 1)
    y_fit = slope * pts[:, 0] + intercept
    line_rms = float(np.sqrt(np.mean((pts[:, 1] - y_fit) ** 2)))
    if line_rms > max(2.5, standard_h * 0.035):
        return False, {
            "reason": "齿孔中心点不在同一条直线上",
            "line_rms": line_rms
        }

    return True, {
        "pitch": pitch,
        "spacing_rms": spacing_rms,
        "line_rms": line_rms,
        "slope": float(slope)
    }


def _detect_horizontal_film(img_bgr, bounds=None):
    """
    先用圆角矩形边缘模板识别每个齿孔的真实中心，
    再用共线性、等间距和上下排对应关系筛除误检。
    几何模型只验证中心点，不投影、不移动、不补造中心点。
    """
    h, w = img_bgr.shape[:2]
    long_edge = float(max(h, w))
    standard_w = max(12, int(round(long_edge * 0.0527)))
    standard_h = max(12, int(round(long_edge * 0.0732)))

    # 沿用已验证过的照片主体边缘搜索范围，避免搜索整张照片。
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
    enhanced = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)
    edge = cv2.Canny(enhanced, 10, 30)
    best = None

    # 第一阶段：识别齿孔的矩形边缘，并由模板匹配位置直接得到中心点（保留原始坐标）。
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
        if len(top) < 8 or len(bottom) < 8:
            continue

        # 第二阶段：按横向位置配对上下排的真实中心，不从网格推算位置。
        pairs = []
        used_bottom = set()
        align_tol = max(8.0, standard_w * 0.35)
        for a in sorted(top, key=lambda p: p[1]):
            options = [
                (abs(a[1] - b[1]), j, b)
                for j, b in enumerate(bottom) if j not in used_bottom
            ]
            if not options:
                continue
            distance, j, b = min(options, key=lambda item: item[0])
            if distance <= align_tol:
                used_bottom.add(j)
                pairs.append((
                    (a[0] + b[0]) / 2.0,
                    (a[1] + b[1]) / 2.0,
                    a[1], a[2], b[1], b[2]
                ))
        if len(pairs) < 8:
            continue

        # 第三阶段：验证两排是否形成 8 个连续、均匀的真实孔位。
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
        if len(inlier_pairs) != 8 or len(keys) != 8:
            continue
        if keys[-1] - keys[0] != 7 or residual > 0.075:
            continue

        top_centers = [(p[0], p[2], p[3]) for p in inlier_pairs]
        bottom_centers = [(p[0], p[4], p[5]) for p in inlier_pairs]
        top_ok, top_metrics = _validate_row_geometry(top_centers, standard_h)
        bottom_ok, bottom_metrics = _validate_row_geometry(bottom_centers, standard_h)
        if not top_ok or not bottom_ok:
            continue

        # 上下排对应的中心 X 也必须一致；不把两排中心强制改成同一 X。
        alignment = float(np.sqrt(np.mean([
            (p[2] - p[4]) ** 2 for p in inlier_pairs
        ])))
        if alignment > max(8.0, pitch * 0.035):
            continue

        average_score = float(np.mean([p[0] for p in inlier_pairs]))
        score = (
            80.0 + average_score * 5.0
            - residual * 20.0
            - top_metrics["line_rms"]
            - bottom_metrics["line_rms"]
            - alignment * 0.1
        )
        if best is None or score > best[0]:
            best = (score, inlier_pairs)

    if best is None:
        return []

    # 输出仍然使用轮廓匹配得到的原始中心点；固定尺寸只决定填白框大小。
    _, inlier_pairs = best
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



def _find_photo_frame_bounds(img_bgr):
    """通过照片主体四条边缘的亮度跃迁定位画面范围，不依赖色罩和画面特征。"""
    h, w = img_bgr.shape[:2]
    rotated = h > w
    work = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE) if rotated else img_bgr
    H, W = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def smooth(profile):
        # GaussianBlur 使用镜像边界，避免卷积零填充把画面左/上边界误判到边缘外。
        return cv2.GaussianBlur(profile.reshape(-1, 1), (1, 31), 0).ravel()

    row_profile = smooth(gray[:, int(W * 0.20):int(W * 0.80)].mean(axis=1))
    row_grad = np.gradient(row_profile)
    col_profile = smooth(gray[int(H * 0.30):int(H * 0.70), :].mean(axis=0))
    col_grad = np.gradient(col_profile)

    def strongest(grad, lo, hi, sign):
        lo, hi = max(1, int(lo)), min(len(grad) - 1, int(hi))
        if hi <= lo:
            return None, 0.0
        values = sign * grad[lo:hi]
        idx = lo + int(np.argmax(values))
        return idx, float(values.max())

    # 若当前图本身也有白色齿孔，先找出齿孔所在的上下带，
    # 再把它们排除在照片边界搜索区之外，避免把孔边缘误认为照片边缘。
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    bright = ((gray >= 205) & (hsv[:, :, 1] <= 100)).astype(np.uint8)
    n_comp, comp_labels, comp_stats, comp_centers = cv2.connectedComponentsWithStats(bright, 8)
    top_hole_bottoms, bottom_hole_tops = [], []
    long_edge = float(max(H, W))
    for ci in range(1, n_comp):
        cx, cy = comp_centers[ci]
        xx, yy, ww, hh, area = [int(v) for v in comp_stats[ci]]
        aspect = ww / float(max(1, hh))
        if (0.040 * long_edge <= ww <= 0.065 * long_edge
                and 0.060 * long_edge <= hh <= 0.090 * long_edge
                and 0.58 <= aspect <= 0.82 and area >= ww * hh * 0.68):
            if cy < H * 0.5:
                top_hole_bottoms.append(yy + hh)
            else:
                bottom_hole_tops.append(yy)

    top_lo = max(H * 0.08, max(top_hole_bottoms) if len(top_hole_bottoms) >= 4 else H * 0.08)
    bottom_hi = min(H * 0.86, min(bottom_hole_tops) if len(bottom_hole_tops) >= 4 else H * 0.86)
    top, ts = strongest(row_grad, top_lo, H * 0.35, -1)
    bottom, bs = strongest(row_grad, H * 0.70, bottom_hi, 1)
    left, ls = strongest(col_grad, W * 0.00, W * 0.20, -1)
    right, rs = strongest(col_grad, W * 0.80, W * 1.00, 1)
    if None in (top, bottom, left, right) or min(ts, bs, ls, rs) < 0.35:
        return None
    if right - left < W * 0.45 or bottom - top < H * 0.35:
        return None
    if not rotated:
        return int(left), int(top), int(right), int(bottom)
    return int(top), int(h - right), int(bottom), int(h - left)


def detect_reference_white_holes(reference_bgr):
    """参考图专用：直接识别白色圆角矩形齿孔，不要求去色罩。"""
    if reference_bgr is None:
        return [], {"reason": "参考照片为空"}
    bounds = _find_photo_frame_bounds(reference_bgr)
    if bounds is None:
        return [], {"reason": "无法可靠定位参考照片的画面边界"}

    h, w = reference_bgr.shape[:2]
    long_edge = float(max(h, w))
    gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2HSV)
    white = ((gray >= 205) & (hsv[:, :, 1] <= 100)).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(white, 8)

    bx0, by0, bx1, by1 = bounds
    candidates = []
    for i in range(1, count):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        ratio = bw / float(max(1, bh))
        if not (0.040 * long_edge <= bw <= 0.065 * long_edge):
            continue
        if not (0.060 * long_edge <= bh <= 0.090 * long_edge):
            continue
        if not (0.58 <= ratio <= 0.82) or area < bw * bh * 0.68:
            continue
        cx, cy = centers[i]
        if not (cy < by0 or cy > by1):
            continue
        candidates.append((float(cx), float(cy), x, y, bw, bh))

    if len(candidates) != 16:
        return [], {"reason": f"白色矩形齿孔应为 16 个，实际检测到 {len(candidates)} 个"}
    candidates.sort(key=lambda p: p[1])
    top_row, bottom_row = candidates[:8], candidates[8:]
    rows = []
    for row in (top_row, bottom_row):
        row.sort(key=lambda p: p[0])
        xs = np.asarray([p[0] for p in row], dtype=np.float32)
        ys = np.asarray([p[1] for p in row], dtype=np.float32)
        gaps = np.diff(xs)
        pitch = float(np.median(gaps))
        if np.any(gaps <= 0) or np.sqrt(np.mean((gaps - pitch) ** 2)) > pitch * 0.04:
            return [], {"reason": "白色齿孔中心点间距不均匀"}
        slope, intercept = np.polyfit(xs, ys, 1)
        line_rms = float(np.sqrt(np.mean((ys - (slope * xs + intercept)) ** 2)))
        if line_rms > max(3.0, long_edge * 0.002):
            return [], {"reason": "白色齿孔中心点不在同一条直线上"}
        rows.append(row)

    boxes = []
    for upper, lower in zip(rows[0], rows[1]):
        for p in (upper, lower):
            boxes.append([float(p[2]), float(p[3]), float(p[4]), float(p[5])])
    return boxes, {"count": 16, "photo_bounds": bounds, "threshold": 205}


def map_reference_boxes(reference_bgr, target_bgr, reference_boxes):
    """依据两张照片的画面矩形边界做比例映射，不使用 SIFT/ORB 画面特征。"""
    if reference_bgr is None or target_bgr is None or len(reference_boxes) != 16:
        return [], {"reason": "参考照片必须先识别出完整的 16 个白色齿孔"}
    ref_bounds = _find_photo_frame_bounds(reference_bgr)
    dst_bounds = _find_photo_frame_bounds(target_bgr)
    if ref_bounds is None or dst_bounds is None:
        return [], {"reason": "无法同时定位参考照片和当前照片的画面边界"}

    rx0, ry0, rx1, ry1 = ref_bounds
    tx0, ty0, tx1, ty1 = dst_bounds
    sx = (tx1 - tx0) / float(rx1 - rx0)
    sy = (ty1 - ty0) / float(ry1 - ry0)
    if not (0.5 <= sx <= 2.0 and 0.5 <= sy <= 2.0):
        return [], {"reason": "两张照片的画面尺寸差异过大，无法安全映射"}

    th, tw = target_bgr.shape[:2]
    mapped = []
    for x, y, bw, bh in reference_boxes:
        x0 = tx0 + (float(x) - rx0) * sx
        y0 = ty0 + (float(y) - ry0) * sy
        nw, nh = float(bw) * sx, float(bh) * sy
        if x0 < 0 or y0 < 0 or x0 + nw > tw or y0 + nh > th:
            return [], {"reason": "部分齿孔映射到当前照片画面之外"}
        mapped.append([x0, y0, nw, nh])
    return mapped, {
        "method": "photo_frame_bounds",
        "reference_bounds": ref_bounds,
        "target_bounds": dst_bounds,
        "scale_x": float(sx),
        "scale_y": float(sy)
    }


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
        self.reference_img = None
        self.reference_path = None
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
        tk.Button(top, text="批量处理", command=self.batch_process,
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

        content = tk.Frame(self.root, bg="#202020")
        content.pack(fill="both", expand=True, padx=8, pady=4)

        self.canvas = tk.Canvas(content, width=CANVAS_W, height=CANVAS_H,
                                bg="#111111", highlightthickness=0)
        self.canvas.pack(side="left", padx=(0, 10), pady=0)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # 备用辅助识别区：默认不需要操作，自动检测失败时才使用。
        side = tk.Frame(content, bg="#292929", width=205,
                        highlightbackground="#454545", highlightthickness=1)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="辅助识别", bg="#292929", fg="#f2f2f2",
                 font=("Arial", 13, "bold")).pack(anchor="w", padx=12, pady=(16, 5))
        tk.Label(side, text="自动检测失败时使用", bg="#292929", fg="#aaaaaa",
                 font=("Arial", 9)).pack(anchor="w", padx=12, pady=(0, 14))
        tk.Button(side, text="添加辅助照片…",
                  command=self.add_reference_photo, width=19).pack(
                      padx=10, pady=4)
        self.reference_var = tk.StringVar(value="尚未添加参考照片")
        tk.Label(side, textvariable=self.reference_var, bg="#292929",
                 fg="#cccccc", wraplength=175, justify="left",
                 font=("Arial", 9)).pack(anchor="w", padx=12, pady=(8, 12))
        tk.Label(side, text="参考照片无需去色罩。程序先定位照片范围，再识别白色齿孔，并按照片范围比例映射；不匹配画面内容。",
                 bg="#292929", fg="#999999", wraplength=175,
                 justify="left", font=("Arial", 9)).pack(
                     anchor="w", padx=12, pady=4)
        tk.Button(side, text="移除辅助照片",
                  command=self.clear_reference_photo, width=19).pack(
                      padx=10, pady=(12, 4))

        # 齿孔尺寸与圆角由胶片长边比例固定，不提供改变填白几何尺寸的滑块。
        # 预览与保存共用同一套固定掩膜参数，避免显示和导出结果不一致。

        self.status_var = tk.StringVar(value="就绪：请先打开一张已去色罩的翻拍图")
        tk.Label(self.root, textvariable=self.status_var, bg="#181818",
                 fg="#cccccc", anchor="w", padx=8).pack(fill="x")

    # ---- 批量处理 ----
    def batch_process(self):
        paths = filedialog.askopenfilenames(
            title="选择要批量处理的照片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),
                       ("所有文件", "*.*")])
        if not paths:
            return
        output_dir = filedialog.askdirectory(title="选择批量处理结果保存文件夹")
        if not output_dir:
            return

        self.status_var.set(f"正在批量处理 {len(paths)} 张照片，请稍候…")
        self.root.update_idletasks()
        ok, failed = process_batch(paths, output_dir)
        summary = f"批量处理完成：成功 {ok} 张，失败 {len(failed)} 张。\\n结果保存位置：{output_dir}"
        if failed:
            summary += "\\n\\n未成功处理的文件（可能未检测到足够的真实齿孔，或读写失败）：\\n"
            summary += "\\n".join(os.path.basename(p) for p in failed[:15])
            if len(failed) > 15:
                summary += f"\\n另有 {len(failed) - 15} 个文件未列出。"
        self.status_var.set(f"批量处理完成：成功 {ok} 张，失败 {len(failed)} 张")
        messagebox.showinfo(APP_NAME, summary)

    # ---- 辅助照片（自动检测失败时的备用路径） ----
    def add_reference_photo(self):
        if self.img is None:
            messagebox.showinfo(APP_NAME, "请先打开需要修复的当前照片")
            return
        path = filedialog.askopenfilename(
            title="选择同一张底片的参考照片（无需去色罩）",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),
                       ("所有文件", "*.*")])
        if not path:
            return
        reference = imread_u(path)
        if reference is None:
            messagebox.showerror(APP_NAME, "无法读取辅助照片")
            return

        self.status_var.set("正在定位照片范围并识别白色齿孔…")
        self.root.update_idletasks()
        ref_boxes, detection_info = detect_reference_white_holes(reference)
        if len(ref_boxes) != 16:
            messagebox.showwarning(
                APP_NAME,
                "参考照片识别未通过：\n" +
                detection_info.get("reason", "没有找到完整的白色齿孔") +
                "\n\n参考照片无需去色罩；请确保同一张底片的上下齿孔清晰可见。")
            self.status_var.set("参考照片识别未通过；当前照片未改变")
            return

        mapped, info = map_reference_boxes(reference, self.img, ref_boxes)
        if len(mapped) != 16:
            messagebox.showwarning(
                APP_NAME,
                "无法可靠地将辅助照片映射到当前照片：\n" +
                info.get("reason", "几何匹配失败") +
                "\n\n请确认两张照片是同一张底片，且照片范围完整可见。")
            self.status_var.set("辅助照片映射失败；当前检测结果未改变")
            return

        self.reference_img = reference
        self.reference_path = path
        self.boxes = mapped
        arr = np.asarray(mapped, dtype=np.float32)
        self.def_w = float(np.median(arr[:, 2]))
        self.def_h = float(np.median(arr[:, 3]))
        self.reference_var.set(os.path.basename(path) +
                               f"\n已映射 16 个齿孔（按照片范围映射）")
        self.refresh()
        self.status_var.set("辅助识别完成：已按照片范围映射 16 个白色齿孔；请检查绿色中心点和边框，确认后再保存")

    def clear_reference_photo(self):
        self.reference_img = None
        self.reference_path = None
        self.reference_var.set("尚未添加参考照片")
        self.status_var.set("已移除辅助照片；当前齿孔框保持不变")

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
        self.reference_img = None
        self.reference_path = None
        if hasattr(self, "reference_var"):
            self.reference_var.set("尚未添加参考照片")
        image_h, image_w = img.shape[:2]
        long_edge = float(max(image_h, image_w))
        if image_h > image_w:
            self.def_w = long_edge * 0.0732
            self.def_h = long_edge * 0.0527
        else:
            self.def_w = long_edge * 0.0527
            self.def_h = long_edge * 0.0732
        self.boxes = []
        self.redetect()

    def redetect(self):
        if self.img is None:
            return
        raw = detect_holes(self.img)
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
            self.status_var.set(f"实际识别并通过排列校验：{len(self.boxes)} 个齿孔")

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
                              pad=0, radius=0.25)
            base = apply_white(self.img, mask)

        disp = cv2.resize(base, (dw, dh), interpolation=cv2.INTER_AREA)
        for x, y, bw, bh in self.boxes:
            p1 = (int(x * self.scale), int(y * self.scale))
            p2 = (int((x + bw) * self.scale), int((y + bh) * self.scale))
            cv2.rectangle(disp, p1, p2, (0, 80, 255), 1)
            # 绿色实心点标记由齿孔边缘匹配得到的中心，便于人工检查定位偏差。
            center = (int(round((x + bw / 2.0) * self.scale)),
                      int(round((y + bh / 2.0) * self.scale)))
            cv2.circle(disp, center, 5, (0, 0, 0), -1)
            cv2.circle(disp, center, 3, (0, 255, 0), -1)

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
            msg += "\\n" + "\\n".join(os.path.basename(x) for x in failed[:15])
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
