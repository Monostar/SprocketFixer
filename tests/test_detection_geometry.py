import numpy as np

from main import (_boxes_from_detected_pairs, _fit_regular_sequence, _row_is_consistent, _filter_row_points,\n                  _enhance_film_edges, build_mask, apply_white)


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
