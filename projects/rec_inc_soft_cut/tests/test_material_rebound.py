import cv2
import numpy as np

from src.analysis.material_rebound import independent_pairs, rubber_interior, turning_points, verify_tile


def test_onset_is_the_turn_and_not_the_later_confirmation():
    frames = np.arange(100, 145)
    displacement = np.minimum(np.arange(45), 21) * .14 - np.maximum(np.arange(45) - 21, 0) * .18
    tracks = np.zeros((45, 12, 2))
    tracks[:, :, 1] = np.arange(12)[None, :] + displacement[:, None]
    event = turning_points(frames, tracks)[0]
    assert 122 <= event['frame'] <= 124
    assert abs(event['compression_peak_frame'] - 121) <= 1
    assert abs(turning_points(frames, tracks, marker='peak')[0]['frame'] - 121) <= 1
    assert event['trough'] > event['frame'] + 3
    assert event['up_fraction'] == 1
    assert not turning_points(frames, tracks[:, :7])
    tracks[:, :, 1] = np.arange(45)[:, None] * .1
    tracks[22:, 0, 1] -= 8
    assert not turning_points(frames, tracks)
    tracks[:, :, 1] = -np.arange(45)[:, None] * .1
    assert not turning_points(frames, tracks)


def test_flat_interval_is_not_backdated_as_visible_rebound():
    frames = np.arange(69)
    compression = np.minimum(frames, 19) * .18
    release = np.maximum(frames - 45, 0) * .15
    xy = np.zeros((len(frames), 10, 2))
    xy[:, :, 1] = (compression - release)[:, None]
    legacy = turning_points(frames, xy, marker='peak')[0]
    visible = turning_points(frames, xy)[0]
    assert legacy['frame'] < 22
    assert visible['frame'] == 47
    assert visible['persistence_frame'] == 55


def test_two_distinct_tiles_in_one_time_window_are_required():
    a = dict(x=0, y=0, frame=100, trough=114, amplitude_px=1.5)
    late = dict(a, x=64, frame=107)
    same_material = dict(a, x=32)
    other = dict(a, y=64, frame=106, trough=119, amplitude_px=.85)
    unrelated = [late, a, same_material]
    assert not list(independent_pairs(unrelated, 99, 120))
    assert next(independent_pairs([a, other], 99, 120)) == (a, other)
    assert not list(independent_pairs([a, other], 99, 118))
    assert not list(independent_pairs([a, other], 99, 120, threshold=1))


def test_reseeded_tracks_on_native_images_and_on_empty_rubber():
    shape = (112, 176)
    rng = np.random.default_rng(173)
    base = cv2.GaussianBlur(rng.integers(0, 255, shape, dtype=np.uint8), (3, 3), .75)
    frames = np.arange(72)
    dy = np.minimum(frames, 38) * .18 - np.maximum(frames - 38, 0) * .24
    gray = np.stack([cv2.warpAffine(base, np.float32([[1, 0, 0], [0, 1, v]]),
                                    (shape[1], shape[0]), borderMode=cv2.BORDER_REFLECT) for v in dy])
    labels = np.ones(shape, dtype=np.uint8)
    labels[:10] = 2
    grid = np.zeros(shape, dtype=bool)
    grid[:, 83] = True
    rubber = rubber_interior(labels, grid)
    assert not rubber[:13].any() and not rubber[:, 83].any()
    events = []
    for x in (12, 88):
        hit = verify_tile(gray, lambda _: rubber, 36, 59, (x, 24))
        assert hit is not None
        peaks, native_frames, tracks = hit
        assert tracks.shape[0] == len(native_frames) and tracks.shape[1] >= 8
        events.extend(dict(e, x=x, y=24) for e in peaks)
    assert not list(independent_pairs(events, 20, 61))
    a, b = next(independent_pairs(events, 20, 71))
    assert 38 <= a['frame'] <= 42 and 38 <= b['frame'] <= 42
    assert not verify_tile(gray, lambda _: np.zeros(shape, np.uint8), 36, 59, (12, 24))
