# -*- coding: utf-8 -*-
"""
胶片齿孔修复工具
流程：照片/胶片方向定位 -> 原图齿孔候选识别 -> 尺寸/周期校验 -> 实际中心定位 -> 固定比例掩膜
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


def _box_contrast_map(gray, box_w, box_h):
    """
    不使用齿孔模板。计算标准孔框内部与外围片基环带的亮度差，
    并以局部噪声尺度归一化。返回双极性对比度图。
    """
    box_w, box_h = max(8, int(box_w)), max(8, int(box_h))
    inner = cv2.boxFilter(gray.astype(np.float32), -1, (box_w, box_h),
                          normalize=True, borderType=cv2.BORDER_REPLICATE)
    outer_w, outer_h = int(box_w * 1.55), int(box_h * 1.55)
    outer = cv2.boxFilter(gray.astype(np.float32), -1, (outer_w, outer_h),
                          normalize=True, borderType=cv2.BORDER_REPLICATE)
    contrast = np.abs(inner - outer)
    local_noise = cv2.GaussianBlur(np.abs(gray.astype(np.float32) - outer),
                                   (0, 0), sigmaX=max(2.0, box_w * 0.12))
    score = contrast / (local_noise + 2.0)
    return score, inner - outer


def _find_row_candidates(gray, center_min, center_max, box_w, box_h, max_candidates=36):
    """在靠近照片边界的窄片基带内找局部反差峰，不使用固定矩形模板。"""
    score, signed = _box_contrast_map(gray, box_w, box_h)
    y0 = max(box_h // 2, int(center_min))
    y1 = min(gray.shape[0] - box_h // 2, int(center_max))
    if y1 <= y0:
        return []
    region = score[y0:y1 + 1, :]
    # 局部峰值抑制，避免同一齿孔产生大量相邻候选。
    radius_x = max(5, box_w // 3)
    radius_y = max(5, box_h // 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (radius_x * 2 + 1, radius_y * 2 + 1))
    peaks = cv2.dilate(region, kernel)
    vals = region[(region > 0) & np.isfinite(region)]
    if vals.size == 0:
        return []
    # 采用该片基窄带自身的分布定阈值，避免全图文字/照片控制动态范围。
    threshold = max(float(np.percentile(vals, 99.5)), 0.22)
    yy, xx = np.where((region >= peaks - 1e-5) & (region >= threshold))
    found = []
    for y, x in zip(yy, xx):
        found.append((float(score[y + y0, x]), float(x), float(y + y0),
                      float(signed[y + y0, x])))
    found.sort(key=lambda p: p[0], reverse=True)
    selected = []
    for p in found:
        if all(np.hypot((p[1] - q[1]) / max(1, box_w),
                        (p[2] - q[2]) / max(1, box_h)) > 0.72 for q in selected):
            selected.append(p)
        if len(selected) >= max_candidates:
            break
    return selected


def _component_tracks(gray, y0, y1, threshold=None):
    """
    从黑色片基中提取微弱的亮点/短划痕连通域。
    不预设齿孔轮廓；只保留尺寸很小的局部反差点供后续排列分析。
    """
    y0 = max(0, int(y0))
    y1 = min(gray.shape[0], int(y1))
    if y1 <= y0:
        return []
    roi = gray[y0:y1, :]
    if threshold is None:
        median = float(np.median(roi))
        mad = float(np.median(np.abs(roi.astype(np.float32) - median)))
        threshold = max(1.0, median + max(0.8, 2.5 * 1.4826 * mad))
    binary = (roi > threshold).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
    components = []
    for i in range(1, count):
        x, y, width, height, area = stats[i]
        if 2 <= width <= 14 and 4 <= height <= 22 and area >= 8:
            components.append((
                float(centers[i][0]),
                float(centers[i][1] + y0),
                int(area), int(width), int(height)
            ))
    return components


def _cluster_components_by_y(components, tolerance=12.0):
    """按纵向位置聚类，区分同一排齿孔留下的上下边缘亮痕。"""
    groups = []
    for component in sorted(components, key=lambda item: item[1]):
        if not groups:
            groups.append([component])
            continue
        center_y = float(np.median([item[1] for item in groups[-1]]))
        if abs(component[1] - center_y) <= tolerance:
            groups[-1].append(component)
        else:
            groups.append([component])
    return groups


def _periodic_component_row(points, pitch_min, pitch_max):
    """只接受真实连通域中心；周期拟合用于剔除文字/灰尘，不生成缺失孔位。"""
    if len(points) < 4:
        return []
    points = sorted(points, key=lambda item: item[1])
    filtered = _filter_row_points(points, max(4.0, np.ptp([p[2] for p in points]) * 0.20 + 2.0))
    if len(filtered) < 4:
        return []
    fitted = _fit_regular_sequence(filtered, pitch_min, pitch_max, 0.10)
    if fitted is None:
        return []
    inliers, pitch, keys, residual = fitted
    if len(inliers) < 4 or residual > 0.075:
        return []
    return sorted(inliers, key=lambda item: item[1])


def _detect_horizontal_film(img_bgr, bounds=None):
    """
    利用这类翻拍图中真实齿孔留下的微弱边缘亮痕：
    - 上下片基分别检测，不把一侧坐标复制到另一侧；
    - 下侧若出现同一 x 位置、相隔约 45-90px 的两条边缘亮痕，
      将其视为同一孔的双边证据；
    - 横向节距只用于验证实际候选，不插值、不补造任何孔位。
    """
    h, w = img_bgr.shape[:2]
    long_edge = float(max(h, w))
    # 横向胶片：孔的长轴沿 x 方向。
    standard_w = max(12, int(round(long_edge * 0.0732)))
    standard_h = max(12, int(round(long_edge * 0.0527)))
    if bounds is None:
        return []
    _, photo_top, _, photo_bottom = bounds
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 先做多尺度背景校正与局部对比度增强；组件定位仍回到原图坐标。
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(gray)
    sigma = max(5.0, standard_h * 0.20)
    background = cv2.GaussianBlur(clahe, (0, 0), sigmaX=sigma, sigmaY=sigma)
    high_pass = cv2.addWeighted(clahe, 1.0, background, -1.0, 128)
    enhanced = cv2.normalize(high_pass, None, 0, 255, cv2.NORM_MINMAX)
    # 与原图低亮度微弱细节并联：增强图负责找局部结构，原图负责保真定位。
    enhanced_gray = cv2.cvtColor(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR),
                                 cv2.COLOR_BGR2GRAY)

    pitch_min = standard_w * 1.55
    pitch_max = standard_w * 1.80
    half_h = standard_h // 2

    # 避开顶部印字和底部条码：只搜索紧邻照片边界的片基带。
    top_y0 = max(60, photo_top - int(standard_h * 1.65))
    top_y1 = max(top_y0 + 1, photo_top - 1)
    bottom_y0 = min(h - 1, photo_bottom + 1)
    bottom_y1 = min(h, photo_bottom + int(standard_h * 1.10))

    # 原图的微弱亮痕在极暗片基上可能只有 1-3 灰阶；
    # 使用原图连通域保留实际证据，增强图用于辅助阈值候选复核。
    top_raw_components = _component_tracks(gray, top_y0, top_y1)
    # CLAHE + 背景高通会把黑色片基上 1-2 灰阶的痕迹拉开；
    # 只把增强图用于候选发现，最终中心仍回到原图对应坐标。
    top_enhanced_components = _component_tracks(enhanced_gray, top_y0, top_y1)
    bottom_components = _component_tracks(gray, bottom_y0, bottom_y1)

    enhanced_groups = _cluster_components_by_y(top_enhanced_components, 12.0)
    raw_groups = _cluster_components_by_y(top_raw_components, 12.0)
    enhanced_group = max(enhanced_groups, key=len) if enhanced_groups else []
    raw_group = max(raw_groups, key=len) if raw_groups else []
    top_group = enhanced_group if len(enhanced_group) >= 4 else raw_group
    top_points = [(float(c[2]), c[0], c[1]) for c in top_group]
    top_points = _periodic_component_row(top_points, pitch_min, pitch_max)

    bottom_groups = _cluster_components_by_y(bottom_components, 12.0)
    bottom_points = []
    best_pair_score = -1
    # 找两条纵向分离的平行亮痕轨道；每个 x 必须有真实的上下边缘证据。
    for upper in bottom_groups:
        for lower in bottom_groups:
            delta_y = float(np.median([c[1] for c in lower]) -
                            np.median([c[1] for c in upper]))
            if not (45.0 <= delta_y <= 90.0):
                continue
            if len(upper) < 4 or len(lower) < 4:
                continue
            matches = []
            used = set()
            for a in upper:
                options = [(abs(a[0] - b[0]), j, b)
                           for j, b in enumerate(lower) if j not in used]
                if not options:
                    continue
                distance, j, b = min(options, key=lambda item: item[0])
                if distance <= 12.0:
                    used.add(j)
                    matches.append((
                        float(min(a[2], b[2])),
                        float((a[0] + b[0]) / 2.0),
                        float((a[1] + b[1]) / 2.0)
                    ))
            if len(matches) >= 4 and len(matches) > best_pair_score:
                best_pair_score = len(matches)
                bottom_points = matches

    if not bottom_points:
        # 低质量扫描可能只保留一条边缘亮痕；仍要求至少四个周期性真实候选。
        largest = max(bottom_groups, key=len) if bottom_groups else []
        bottom_points = [(float(c[2]), c[0], c[1]) for c in largest]
    bottom_points = _periodic_component_row(bottom_points, pitch_min, pitch_max)

    boxes = []
    for points in (top_points, bottom_points):
        for _score, cx, cy in points:
            boxes.append([
                float(cx) - standard_w / 2.0,
                float(cy) - standard_h / 2.0,
                float(standard_w), float(standard_h)
            ])
    return boxes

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
        root.title("胶片齿孔修复工具")
        root.configure(bg="#202020")
        root.resizable(False, False)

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
        self._build_ui()

    # ---- UI ----
    def _build_ui(self):
        top = tk.Frame(self.root, bg="#202020")
        top.pack(fill="x", padx=8, pady=6)

        tk.Button(top, text="选择照片（可多选）", command=self.open_image,
                  width=16).pack(side="left", padx=3)
        tk.Button(top, text="重新检测", command=self.redetect,
                  width=10).pack(side="left", padx=3)
        tk.Button(top, text="保存结果", command=self.save,
                  width=10).pack(side="left", padx=3)
        tk.Button(top, text="撤销", command=self.undo_edit,
                  width=8).pack(side="left", padx=3)

        self.var_preview = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text="预览白孔", variable=self.var_preview,
                       command=self.refresh, bg="#202020", fg="white",
                       selectcolor="#404040", activebackground="#202020",
                       activeforeground="white").pack(side="left", padx=10)

        tk.Label(top, text="模式:", bg="#202020", fg="white").pack(side="left", padx=(14, 2))
        self.mode = tk.StringVar(value="view")
        for txt, val in (("浏览", "view"), ("手动点孔", "add"), ("删孔", "del")):
            tk.Radiobutton(top, text=txt, value=val, variable=self.mode,
                           bg="#202020", fg="white", selectcolor="#404040",
                           activebackground="#202020",
                           activeforeground="white").pack(side="left")

        self.canvas = tk.Canvas(self.root, width=CANVAS_W, height=CANVAS_H,
                                bg="#111111", highlightthickness=0)
        self.canvas.pack(padx=8, pady=4)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        self.status_var = tk.StringVar(value="就绪：可选择单张或多张照片；单张支持手动校正")
        tk.Label(self.root, textvariable=self.status_var, bg="#181818",
                 fg="#eeeeee", anchor="w", padx=8,
                 font=("Arial", 11)).pack(fill="x")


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
