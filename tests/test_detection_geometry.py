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



def test_contrast_detector_requires_two_rows_of_eight_real_signals():
    import cv2
    from main import detect_holes

    height, width = 1843, 2048
    image = np.zeros((height, width, 3), dtype=np.uint8)
    rng = np.random.default_rng(17)
    # 中央照片区域带有纹理，帮助 find_photo_bounds 定位主体边界。
    texture = rng.integers(25, 220, size=(1329, 1928, 3), dtype=np.uint8)
    image[272:1601, 60:1988] = texture

    # 两排各 8 个弱信号：上排蓝紫色微弱痕迹，下排黄绿色微弱痕迹。
    for i in range(8):
        x = int(round(173 + i * 247.0))
        cv2.line(image, (x - 2, 194), (x + 2, 197), (48, 38, 62), 1)
        cv2.line(image, (x - 2, 1603 + (i % 3)), (x + 2, 1606 + (i % 3)),
                 (65, 70, 35), 1)

    # 上方型号字样、下方条码样式干扰均远离孔轨道。
    cv2.putText(image, "FUJI 400", (420, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (180, 180, 180), 2)
    for x in range(180, 1900, 35):
        cv2.rectangle(image, (x, 1700), (x + 8, 1780), (180, 180, 180), -1)

    boxes = detect_holes(image)
    assert len(boxes) == 16
    centers = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in boxes])
    top = centers[0::2]
    bottom = centers[1::2]
    assert len(top) == 8 and len(bottom) == 8
    assert np.all(np.diff(top[:, 0]) > 0)
    assert np.all(np.diff(bottom[:, 0]) > 0)
    assert np.std(np.diff(top[:, 0])) < 4.0
    assert np.std(np.diff(bottom[:, 0])) < 4.0
    assert np.std(top[:, 1]) < 4.0
    assert np.std(bottom[:, 1]) < 5.0



def test_reference_mapping_rejects_incomplete_reference_detection():
    from main import map_reference_boxes

    reference = np.zeros((300, 500, 3), dtype=np.uint8)
    target = np.zeros((300, 500, 3), dtype=np.uint8)
    mapped, info = map_reference_boxes(reference, target, [[10, 10, 20, 12]] * 15)
    assert mapped == []
    assert "16" in info["reason"]
