import numpy as np

from main import _boxes_from_detected_pairs, _fit_regular_sequence, build_mask, apply_white


def test_sequence_filter_never_invents_missing_holes():
    # 原图只识别到 100、200、400、500；300 缺失时不得补造。
    points = [
        (0.98, 100.0, 20.0, 480.0),
        (0.97, 200.0, 21.0, 481.0),
        (0.96, 400.0, 22.0, 482.0),
        (0.99, 500.0, 23.0, 483.0),
    ]
    actual, pitch, keys, residual = _fit_regular_sequence(
        points, pitch_min=90, pitch_max=110, tolerance=0.10
    )
    detected_x = [p[1] for p in actual]
    assert detected_x == [100.0, 200.0, 400.0, 500.0]
    assert 300.0 not in detected_x
    assert len(actual) == 4
    assert abs(pitch - 100.0) < 1e-6
    assert residual <= 0.075


def test_standard_size_is_placed_at_real_centers():
    pairs = [
        (0.99, 123.0, 120.0, 30.0, 126.0, 470.0),
        (0.98, 321.0, 318.0, 31.0, 324.0, 471.0),
    ]
    boxes = _boxes_from_detected_pairs(pairs, standard_w=108, standard_h=150)
    assert len(boxes) == 4
    # 上下排各自保留原图测得的 X 中心，不使用两排平均位置。
    assert boxes[0] == [66.0, -45.0, 108.0, 150.0]
    assert boxes[1] == [72.0, 395.0, 108.0, 150.0]
    assert boxes[2] == [264.0, -44.0, 108.0, 150.0]
    assert boxes[3] == [270.0, 396.0, 108.0, 150.0]


def test_fill_changes_only_masked_pixels():
    source = np.full((40, 40, 3), 37, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:20, 12:25] = 255
    result = apply_white(source, mask)
    assert np.all(result[mask > 0] == 255)
    assert np.array_equal(result[mask == 0], source[mask == 0])



def test_row_geometry_checks_linearity_and_uniform_spacing():
    from main import _validate_row_geometry

    regular = [(0.9, 100.0 + i * 100.0, 200.0 + i * 0.4) for i in range(8)]
    ok, metrics = _validate_row_geometry(regular, standard_h=150)
    assert ok
    assert metrics["spacing_rms"] < 1e-4
    assert metrics["line_rms"] < 1e-3

    off_line = list(regular)
    off_line[4] = (0.9, off_line[4][1], 218.0)
    ok, info = _validate_row_geometry(off_line, standard_h=150)
    assert not ok
    assert "直线" in info["reason"]

    uneven = list(regular)
    uneven[4] = (0.9, 100.0 + 4 * 100.0 + 18.0, 200.0 + 4 * 0.4)
    ok, info = _validate_row_geometry(uneven, standard_h=150)
    assert not ok
    assert "间距" in info["reason"]


def test_detector_uses_rectangular_hole_edges_before_geometry_validation():
    import cv2
    from main import detect_holes, _rounded_rect_ring

    height, width = 1843, 2048
    image = np.zeros((height, width, 3), dtype=np.uint8)
    rng = np.random.default_rng(17)
    texture = rng.integers(25, 220, size=(1329, 1928, 3), dtype=np.uint8)
    image[272:1601, 60:1988] = texture

    # 用圆角矩形边缘构造 8×2 个齿孔；中心坐标是已知真值。
    ring = _rounded_rect_ring(108, 150, 27, 3)
    expected_top, expected_bottom = [], []
    for i in range(8):
        x = int(round(173 + i * 247.0))
        for y, row in ((190, expected_top), (1680, expected_bottom)):
            x0, y0 = x - 54, y - 75
            patch = image[y0:y0 + 150, x0:x0 + 108]
            patch[ring > 0] = (245, 245, 245)
            row.append((x, y))

    boxes = detect_holes(image)
    assert len(boxes) == 16
    centers = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in boxes])
    top, bottom = centers[0::2], centers[1::2]
    assert np.max(np.abs(top - np.asarray(expected_top))) <= 3.0
    assert np.max(np.abs(bottom - np.asarray(expected_bottom))) <= 3.0


def test_reference_mapping_rejects_incomplete_reference_detection():
    from main import map_reference_boxes

    reference = np.zeros((300, 500, 3), dtype=np.uint8)
    target = np.zeros((300, 500, 3), dtype=np.uint8)
    mapped, info = map_reference_boxes(reference, target, [[10, 10, 20, 12]] * 15)
    assert mapped == []
    assert "16" in info["reason"]


def _make_reference_frame(width=1000, height=900, base=(0, 130, 255), photo=(20, 30, 40)):
    import cv2
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = base
    image[130:770, 40:960] = photo
    for i in range(8):
        cx = 100 + i * 110
        for cy in (76, 824):
            cv2.rectangle(image, (cx - 26, cy - 36), (cx + 26, cy + 36),
                          (255, 255, 255), -1, lineType=cv2.LINE_AA)
    return image


def test_reference_photo_detects_white_holes_without_color_cast_removal():
    from main import detect_reference_white_holes

    reference = _make_reference_frame()
    boxes, info = detect_reference_white_holes(reference)
    assert len(boxes) == 16
    assert np.max(np.abs(np.asarray(info["photo_bounds"]) - np.asarray((40, 130, 960, 770)))) <= 2
    centers = np.asarray([[x + w / 2, y + h / 2] for x, y, w, h in boxes])
    assert np.all(np.diff(centers[0::2, 0]) > 0)
    assert np.all(np.diff(centers[1::2, 0]) > 0)


def test_reference_mapping_uses_photo_bounds_not_scene_features():
    import cv2
    from main import detect_reference_white_holes, map_reference_boxes

    reference = _make_reference_frame()
    target_small = _make_reference_frame(base=(15, 90, 170), photo=(35, 45, 55))
    target = cv2.resize(target_small, (1200, 1080), interpolation=cv2.INTER_LINEAR)
    boxes, _ = detect_reference_white_holes(reference)
    mapped, info = map_reference_boxes(reference, target, boxes)

    assert len(mapped) == 16
    assert info["method"] == "photo_frame_bounds"
    assert abs(info["scale_x"] - 1.2) < 0.02
    assert abs(info["scale_y"] - 1.2) < 0.02
    assert np.allclose(np.asarray(mapped), np.asarray(boxes) * 1.2, atol=3.0)


def test_reference_white_holes_are_copied_pixel_for_pixel_without_mapping():
    import cv2
    from main import copy_reference_white_holes

    reference = np.zeros((900, 1000, 3), dtype=np.uint8)
    reference[:] = (0, 120, 240)
    for row_y in (70, 830):
        for i in range(8):
            cx = 100 + i * 110
            cv2.rectangle(reference, (cx - 26, row_y - 36),
                          (cx + 26, row_y + 36), (255, 255, 255), -1)

    target = np.full_like(reference, (30, 40, 50))
    mask, boxes, reason = copy_reference_white_holes(reference, target)
    assert mask is not None, reason
    assert len(boxes) == 16
    expected = (cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY) >= 220).astype(np.uint8) * 255
    assert np.array_equal(mask, expected)
    result = target.copy()
    result[mask > 0] = 255
    assert np.all(result[mask > 0] == 255)
    assert np.array_equal(result[mask == 0], target[mask == 0])


def test_reference_white_hole_copy_rejects_different_image_dimensions():
    from main import copy_reference_white_holes

    reference = np.zeros((900, 1000, 3), dtype=np.uint8)
    target = np.zeros((901, 1000, 3), dtype=np.uint8)
    mask, boxes, reason = copy_reference_white_holes(reference, target)
    assert mask is None
    assert "dimensions differ" in reason
