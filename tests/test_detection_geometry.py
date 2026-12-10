import numpy as np

from main import (_boxes_from_detected_pairs, _fit_regular_sequence, _row_is_consistent, _filter_row_points,
                  _enhance_film_edges, build_mask, apply_white)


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



def test_row_consistency_rejects_vertical_outlier():
    regular = [
        (0.9, 100.0, 20.0),
        (0.9, 250.0, 21.0),
        (0.9, 400.0, 20.5),
        (0.9, 550.0, 22.0),
    ]
    assert _row_is_consistent(regular, max_residual=8.0)

    with_outlier = regular + [(0.95, 700.0, 85.0)]
    assert _row_is_consistent(with_outlier, max_residual=8.0)
    filtered = _filter_row_points(with_outlier, max_residual=8.0)
    assert len(filtered) == 4
    assert all(point[1] != 700.0 for point in filtered)


def test_contrast_enhancement_returns_image_sized_edges():
    import cv2
    source = np.zeros((240, 480), dtype=np.uint8)
    # Low-contrast rounded-rectangle-like marks on a dark, slowly varying base.
    for x in (60, 150, 240, 330, 420):
        cv2.rectangle(source, (x - 12, 20), (x + 12, 52), 18, -1)
    enhanced, edges = _enhance_film_edges(source)
    assert enhanced.shape == source.shape
    assert edges.shape == source.shape
    assert enhanced.dtype == np.uint8
    assert edges.dtype == np.uint8
    assert np.count_nonzero(edges) > 0



def test_local_contrast_map_detects_weak_marks_without_template():
    import cv2
    from main import _box_contrast_map, _find_row_candidates

    rng = np.random.default_rng(4)
    source = np.zeros((260, 1000), dtype=np.uint8)
    expected = [100, 155, 210, 265, 320, 375, 430, 485,
                540, 595, 650, 705, 760, 815, 870, 925]
    for x in expected:
        cv2.rectangle(source, (x - 12, 64), (x + 12, 96), 8, -1)
    gradient = np.linspace(0, 3, source.shape[1], dtype=np.float32)[None, :]
    noise = rng.normal(0, 1.2, source.shape).astype(np.float32)
    source = np.clip(source.astype(np.float32) + gradient + noise, 0, 255).astype(np.uint8)

    score, signed = _box_contrast_map(source, 24, 32)
    assert score.shape == source.shape
    assert signed.shape == source.shape
    candidates = _find_row_candidates(source, 55, 105, 24, 32)
    candidate_x = [p[1] for p in candidates]
    matched = sum(any(abs(x - cx) <= 4 for cx in candidate_x) for x in expected)
    assert matched >= 12


def test_contrast_candidates_do_not_depend_on_mark_polarity():
    import cv2
    from main import _find_row_candidates

    for polarity in (18, -18):
        source = np.full((220, 900), 90, dtype=np.uint8)
        for x in (100, 190, 280, 370, 460, 550, 640, 730, 820):
            cv2.rectangle(source, (x - 12, 65), (x + 12, 97),
                          int(np.clip(90 + polarity, 0, 255)), -1)
        candidates = _find_row_candidates(source, 50, 110, 24, 32)
        assert len(candidates) >= 6



def test_component_track_detection_keeps_only_real_periodic_marks():
    import cv2
    from main import _component_tracks, _cluster_components_by_y, _periodic_component_row

    source = np.zeros((320, 2048), dtype=np.uint8)
    expected = [172, 420, 665, 913, 1158, 1403, 1654, 1900]
    for x in expected:
        cv2.rectangle(source, (x - 3, 194), (x + 3, 200), 4, -1)
    # Add isolated lettering-like marks that do not share the repeated row.
    cv2.rectangle(source, (410, 235), (420, 239), 9, -1)
    components = _component_tracks(source, 90, 270)
    groups = _cluster_components_by_y(components, 12.0)
    row = max(groups, key=len)
    points = [(float(c[2]), c[0], c[1]) for c in row]
    detected = _periodic_component_row(points, 150 * 1.55, 150 * 1.80)
    detected_x = [round(p[1]) for p in detected]
    assert detected_x == expected



def test_horizontal_detector_uses_both_edge_tracks_and_keeps_actual_centers():
    import cv2
    from main import _detect_horizontal_film

    image = np.zeros((1843, 2048, 3), dtype=np.uint8)
    image[272:1601, 60:1988] = 110
    expected_x = [172, 420, 665, 913, 1158, 1403, 1654, 1900]

    # 上边缘：增强后才清晰可见的微弱单轨亮痕。
    for x in expected_x:
        cv2.rectangle(image, (x - 3, 193), (x + 3, 200), (4, 4, 4), -1)

    # 下边缘：每个孔的上下边缘各留下一个微弱短划痕。
    for x in expected_x:
        cv2.rectangle(image, (x - 3, 1602), (x + 3, 1610), (5, 5, 5), -1)
        cv2.rectangle(image, (x - 3, 1667), (x + 3, 1675), (5, 5, 5), -1)

    boxes = _detect_horizontal_film(image, (60, 272, 1988, 1601))
    assert len(boxes) == 16
    centers = sorted((round(b[0] + b[2] / 2), round(b[1] + b[3] / 2))
                     for b in boxes)
    top = [x for x, y in centers if y < 500]
    bottom = [x for x, y in centers if y > 1000]
    assert top == expected_x
    assert bottom == expected_x



def test_standard_hole_size_follows_film_orientation():
    from main import _standard_hole_size

    # Landscape: long side runs horizontally; portrait: long side runs vertically.
    assert _standard_hole_size((1843, 2048)) == (150, 108)
    assert _standard_hole_size((2048, 1843)) == (108, 150)
