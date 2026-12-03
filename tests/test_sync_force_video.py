"""Independent clocks, noisy instruments and a rigid blade moving before contact."""
import csv
import hashlib
import json

import numpy as np
import pytest

from tools.sync_force_video import main, resample_loading, sync_files


CONTACT, HOLD, RETRACT, DROP = .8, 3.2, 4.2, 2.
VIDEO_START, FORCE_START, FIRST_FRAME = 30., 6.2, 4200


def frame(seconds):
    return FIRST_FRAME + round(200 * seconds)


def write_trace(path, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sources(tmp_path, *, hold=True, scale=1.0015, cue="contact_visible",
            rebound=DROP, crack=True, video_id="S01", gap=False, z_up=True):
    rng = np.random.default_rng(57)
    tf = np.arange(2601) / 500
    tv = np.arange(1041) / 200
    if gap:
        tf = tf[(tf < 1.4) | (tf > 1.55)]
        tv = tv[(tv < 1.1) | (tv > 1.2)]
    reversal = RETRACT if hold else HOLD
    # Blade approaches for 0.65 s before it touches rubber.
    depth = .2 * np.clip(tv - .15, 0., HOLD - .15) - .28 * np.maximum(tv - reversal, 0.)
    blade = (7. - depth if z_up else depth - 7.) + rng.normal(0., .00002, len(tv))
    force = .51 + 4 * np.clip(tf - CONTACT, 0., HOLD - CONTACT)
    if crack:
        force -= 3.5 * (tf >= DROP)
    if hold:
        force -= .35 * np.maximum(tf - HOLD, 0.)
    force[tf >= reversal] = .51
    force += rng.normal(0., .006, len(tf))
    force_path = tmp_path / "Commercial S01.csv"
    video_path = tmp_path / "Original blade trajectory.csv"
    ids = FIRST_FRAME + np.rint(200 * tv).astype(int)
    f = dict(time_s=FORCE_START + scale*tf, force_z_n=force, trial_id=["S01"]*len(tf))
    v = dict(frame_id=ids, time_s=VIDEO_START + tv, blade_z_mm=blade, case_id=[video_id]*len(tv))
    if cue == "contact_visible":
        v[cue] = (tv >= CONTACT).astype(int)
    elif cue == "contact_gap_mm":
        v[cue] = .2 * (CONTACT - tv)
    if rebound is not None:
        v["rebound_green"] = ((tv >= rebound) & (tv < rebound+.08)).astype(int)
    write_trace(force_path, f)
    write_trace(video_path, v)
    return force_path, video_path, f, v


@pytest.mark.parametrize("with_hold,cue,z_up", [(True, "contact_visible", True),
                                                 (False, "contact_gap_mm", False)])
def test_detects_native_anchors_and_writes_traceable_intact_prefix(tmp_path, with_hold, cue, z_up):
    scale = 1.0015
    fp, vp, force, video = sources(tmp_path, hold=with_hold, cue=cue, z_up=z_up, scale=scale)
    sha = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (fp, vp)}
    out = tmp_path / "derived"
    audit = sync_files(fp, vp, out, depth_step_mm=.015, z_positive="up" if z_up else "down")
    assert audit == json.loads((out/"sync_audit.json").read_text(encoding="utf-8"))
    assert audit["trial_id"] == "S01"
    for path, key, unit in ((fp, "force", "N"), (vp, "video_trace", "mm")):
        source = audit["sources"][key]
        assert (source["filename"], source["sha256"], source["value_unit"]) == (path.name, sha[path], unit)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha[path]
    for entry in audit["outputs"]:
        assert hashlib.sha256((out/entry["filename"]).read_bytes()).hexdigest() == entry["sha256"]

    anchors = audit["anchors"]
    reversal = RETRACT if with_hold else HOLD
    assert anchors["retract"]["video"]["frame_id"] == frame(reversal)
    assert anchors["retract"]["force"]["time_s"] == pytest.approx(FORCE_START+scale*reversal, abs=.003)
    assert anchors["contact"]["video"]["frame_id"] == frame(CONTACT)
    assert anchors["contact"]["video"]["method"] == cue
    assert anchors["contact"]["force"]["time_s"] == pytest.approx(FORCE_START+scale*CONTACT, abs=.008)
    if with_hold:
        assert anchors["hold"]["video"]["frame_id"] == frame(HOLD)
        assert anchors["hold"]["force"]["time_s"] == pytest.approx(FORCE_START+scale*HOLD, abs=.012)
        assert audit["clock"]["duration_checks"]["hold"]["within_resolution"]
    else:
        assert anchors["hold"] == {"force": None, "video": None}
    clock = audit["clock"]
    assert clock["offset_s"] == pytest.approx(FORCE_START-VIDEO_START+(scale-1)*reversal, abs=.003)
    drift = clock["duration_checks"]["contact"]
    assert drift["video_duration_s"] == pytest.approx(reversal-CONTACT)
    assert drift["difference_ms"] == pytest.approx(1000*(scale-1)*(reversal-CONTACT), abs=4.)
    assert clock["independent_contact_check_passed"]
    assert clock["depth_uncertainty_mm"] == pytest.approx(.2*clock["estimated_error_ms"]/1000)
    fracture = audit["fracture"]
    assert fracture["status"] == "corroborated"
    assert fracture["first_force_drop"]["time_s"] == pytest.approx(FORCE_START+scale*DROP, abs=.003)
    assert fracture["video_rebound"]["frame_id"] == frame(DROP)
    assert fracture["exclusive_safe_end_force_s"] < FORCE_START+scale*DROP

    with np.load(out/"aligned.npz", allow_pickle=False) as result:
        for key, expected in (("source_force_time_s", force["time_s"]), ("source_force_z_n", force["force_z_n"]),
                              ("source_video_time_s", video["time_s"]), ("source_frame_id", video["frame_id"]),
                              ("source_blade_z_mm", video["blade_z_mm"])):
            np.testing.assert_array_equal(result[key], expected)
        np.testing.assert_allclose(result["force_time_s"], result["video_time_s"]+clock["offset_s"])
        np.testing.assert_allclose(result["force_z_n"], np.interp(result["force_time_s"], force["time_s"], force["force_z_n"]))
        assert min(result["force_time_s"]) >= min(force["time_s"])
        assert max(result["force_time_s"]) <= max(force["time_s"])
        used = result["intact_for_fit"]
        assert 150 < used.sum() == audit["rows"]["intact"] == len(read_rows(out/"intact.csv"))
        assert np.all(result["force_right_time_s"][used] < fracture["exclusive_safe_end_force_s"])
        assert np.all(result["force_left_time_s"][used] >= anchors["contact"]["force"]["time_s"])
        assert np.all(result["phase"][used] == "loading")
        assert np.all(result["depth_mm"][result["frame_id"] == frame(CONTACT)] == 0.)
    grid = read_rows(out/"intact_depth.csv")
    assert len(grid) >= 12
    np.testing.assert_allclose(np.diff([float(row["depth_mm"]) for row in grid]), .015)
    assert all(row["trial_id"] == "S01" and int(row["right_frame_id"]) < frame(DROP) for row in grid)


def test_reviewed_anchors_expose_clock_drift_and_fingerprint_acquisitions(tmp_path, capsys):
    scale = 1.003
    fp, vp, _, _ = sources(tmp_path, scale=scale, cue=None, rebound=None)
    source_video = tmp_path/"Camera original.avi"
    source_force = tmp_path/"Gauge export.txt"
    source_flow = tmp_path/"Flow original.npz"
    source_video.write_bytes(b"test camera recording")
    source_force.write_bytes(b"test force acquisition")
    np.savez(source_flow, rebound_frame=frame(DROP))
    out = tmp_path/"reviewed"
    args = ["--force", str(fp), "--video", str(vp), "--out", str(out), "--trial-id", "S01",
            "--source-video", str(source_video), "--source-force", str(source_force),
            "--source-flow", str(source_flow)]
    for name, s in (("contact", CONTACT), ("hold", HOLD), ("retract", RETRACT), ("drop", DROP)):
        args.extend([f"--force-{name}-s", str(FORCE_START+scale*s)])
        key = "rebound" if name == "drop" else name
        args.extend([f"--video-{key}-frame", str(frame(s))])
    main(args)
    assert "S01" in capsys.readouterr().out
    audit = json.loads((out/"sync_audit.json").read_text(encoding="utf-8"))
    for pair in audit["anchors"].values():
        assert pair["video"]["method"] == "reviewed_video_frame"
        assert pair["force"]["method"] == "reviewed_force_time"
    check = audit["clock"]["duration_checks"]["contact"]
    assert check["apparent_drift_ppm"] == pytest.approx(3000)
    assert check["difference_ms"] == pytest.approx(1000*.003*(RETRACT-CONTACT))
    assert not check["within_resolution"]
    assert not audit["clock"]["fit_clock_checks_passed"]
    assert audit["rows"]["intact"] == 0
    for key, path in (("original_video", source_video), ("original_force_export", source_force),
                      ("original_optical_flow", source_flow)):
        assert audit["sources"][key] == dict(filename=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("cue,rebound,crack,status", [
    (None, DROP, True, "corroborated"),
    ("contact_visible", None, True, "missing_paired_evidence"),
    ("contact_visible", DROP, False, "missing_paired_evidence"),
    ("contact_visible", DROP+.25, True, "discordant"),
])
def test_missing_or_conflicting_evidence_excludes_calibration(tmp_path, cue, rebound, crack, status):
    fp, vp, _, _ = sources(tmp_path, cue=cue, rebound=rebound, crack=crack)
    out = tmp_path/"derived"
    audit = sync_files(fp, vp, out, depth_step_mm=.01)
    assert audit["fracture"]["status"] == status
    assert audit["rows"]["aligned"] > 900
    assert audit["rows"]["intact"] == 0
    assert not read_rows(out/"intact.csv") and not read_rows(out/"intact_depth.csv")
    if cue is None:
        assert audit["depth_origin"]["source"] == "mapped_force_contact"
        assert audit["anchors"]["contact"]["video"] is None
        assert audit["clock"]["duration_checks"]["contact"] is None


def test_missing_samples_are_not_bridged_on_either_axis(tmp_path):
    fp, vp, _, _ = sources(tmp_path, gap=True)
    out = tmp_path/"gaps"
    audit = sync_files(fp, vp, out, depth_step_mm=.005)
    assert audit["rows"]["unsupported_force"] > 20
    with np.load(out/"aligned.npz", allow_pickle=False) as data:
        unsupported = ~np.isfinite(data["force_z_n"])
        assert not data["intact_for_fit"][unsupported].any()
    for row in read_rows(out/"intact_depth.csv"):
        left, right = int(row["left_frame_id"]), int(row["right_frame_id"])
        assert right-left in (0, 1)
        assert not frame(1.41) <= right <= frame(1.54)
        assert not frame(1.11) <= right <= frame(1.19)


def test_depth_resampling_preserves_hold_and_first_crossing_semantics():
    columns = dict(frame_id=np.arange(10), video_time_s=np.arange(10)*.005,
                   force_time_s=np.arange(10)*.005+3., force_z_n=np.arange(10, dtype=float),
                   depth_mm=np.array([0.,.10,.09,.15,.2,.2,.2,.18,.13,.10]),
                   phase=np.array(["loading"]*5+["hold"]*2+["unloading"]*3),
                   force_segment_id=np.zeros(10, dtype=int),
                   intact_for_fit=np.ones(10,dtype=bool))
    grid = resample_loading(columns, .025)
    np.testing.assert_allclose(grid["depth_mm"], np.arange(9)*.025)
    assert max(grid["right_frame_id"]) == 4
    assert grid["left_frame_id"][5] == 2 and grid["right_frame_id"][5] == 3
    assert grid["force_z_n"][5] == pytest.approx(2+(.125-.09)/(.15-.09))
    # A force acquisition hole can lie entirely between adjacent video frames.
    columns["force_segment_id"][3:] = 1
    grid = resample_loading(columns, .025)
    assert not np.any(np.isclose(grid["depth_mm"], .125))


def test_trial_identity_manual_review_and_output_protection(tmp_path):
    fp, vp, f, v = sources(tmp_path, video_id="other")
    out = tmp_path/"run"
    with pytest.raises(ValueError, match="different trials"):
        sync_files(fp, vp, out)
    with pytest.raises(ValueError, match="trial identity"):
        sync_files(fp, vp, out, trial_id="S01")
    v.pop("case_id")
    f.pop("trial_id")
    write_trace(vp, v)
    write_trace(fp, f)
    with pytest.raises(ValueError, match="trial identity"):
        sync_files(fp, vp, out)
    for overrides, reason in ((dict(video_contact_frame=1), "absent"),
                              (dict(force_retract_s=100.), "outside"),
                              (dict(video_hold_frame=frame(.5)), "order")):
        with pytest.raises(ValueError, match=reason):
            sync_files(fp, vp, out, trial_id="verified", **overrides)
    assert not out.exists()
    audit = sync_files(fp, vp, out, trial_id="verified")
    assert audit["trial_id"] == "verified"
    original = (out/"aligned.csv").read_bytes()
    with pytest.raises(FileExistsError):
        sync_files(fp, vp, out, trial_id="verified")
    assert (out/"aligned.csv").read_bytes() == original
    v["time_s"][3] = v["time_s"][1]
    write_trace(vp, v)
    with pytest.raises(ValueError, match="strictly increase"):
        sync_files(fp, vp, out, trial_id="verified")
