"""Generate one read-only-source optical exchange. Run from the vision project root."""
import argparse
import csv
from dataclasses import asdict
import importlib.util
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

from src.analysis.optical_events import rebound, split_observation
from src.analysis.source_clock import read_clock
from src.tracking.qualified_flow import QualityConfig
from src.workflows.blade_cycle import shaft_run
from src.workflows.material_cycle import material_run
from src.workflows.qualification_report import write_rows
from src.workflows.vision_source import Trial, ZONES, digest, load_arrays, read_json, write_json


def sync_module(root):
    path=Path(root).resolve()/"tools/sync_force_video.py"
    spec=importlib.util.spec_from_file_location("rubber_vision_sync_reader",path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod,path


def native_clock(trial,burn):
    nominal=trial.source/trial.fps
    delta=burn-np.rint(nominal*1000).astype(int)
    read=burn>=0
    conflict=read&(np.abs(delta)>5)
    time=np.where(read,burn*.001,nominal)
    time[conflict]=np.nan
    if np.any(np.diff(time[np.isfinite(time)])<=0):
        raise ValueError("Recorded times conflict beyond the quarantined samples")
    return time,conflict


def gap_flags(gap):
    flag=np.full(len(gap),np.nan)
    flag[gap>=4]=0
    near=(gap<=1)
    edges=np.flatnonzero(np.diff(np.r_[False,near,False]))
    for a,b in zip(edges[::2],edges[1::2]):
        if b-a>=3:
            flag[a:b]=1
    return flag


def fixed_package(trial,out,material,shaft,times,rows,cal,floor,confirmed):
    p=material["positions"][rows]
    state=material["status"][rows]
    good=state==1
    endpoint=good&good[0]
    continuous=np.logical_and.accumulate(good,axis=0)
    f=p-p[0]
    f[~endpoint]=np.nan
    origin=np.asarray(trial.metadata["coordinates"]["image_origin_source_px"],np.float32)
    to_mm=np.array([trial.mm,-trial.mm],np.float32)
    radial=np.full(len(trial.ids),np.nan,np.float32)
    for i,zone in enumerate(ZONES):
        radial[trial.region==i]=np.hypot(cal[zone]["empirical_radial_p95_px"],floor)
    uncertainty=np.where(good,np.maximum(radial[None,:],np.nan_to_num(material["fb_error_px"][rows])),np.nan)
    depth=(shaft["shift_px"][rows,1]-shaft["shift_px"][trial.contact,1])*trial.mm
    step=np.vstack((np.zeros((1,len(trial.ids)),bool),good[1:]&good[:-1]))
    np.savez_compressed(out/"material_displacements.npz",source_frames=rows,avi_source_frames=trial.source[rows],
        frame_id=trial.source[rows],clip_frames=np.arange(len(rows)),time_s=times[rows],
        capture_time_from_contact_s=times[rows]-times[trial.contact],indentation_estimate_mm=depth,
        point_ids=trial.ids,seed_points_source_px=trial.seed,region=trial.region,depth_layer=trial.layer,
        initial_surface_s_px=trial.address,positions_source_px=p,contact_positions_source_px=p[0],
        image_origin_source_px=origin,image_xright_yup_mm=(p-origin)*to_mm,
        contact_image_xright_yup_mm=(p[0]-origin)*to_mm,scale_um_per_px=trial.mm*1000,
        displacement_from_contact_px=f,displacement_from_contact_xright_yup_mm=f*to_mm,
        measurement_supported=good,valid=good,tracker_supported=good,tracker_inferred=np.zeros_like(good),
        tracker_blade_occluded=state==2,tracker_ambiguous=state==3,tracker_position_kind=state,
        tracker_cycle_error=material["fb_error_px"][rows],fb_error_px=material["fb_error_px"][rows],
        tracker_correlation=material["correlation"][rows],position_uncertainty_px=uncertainty,
        displacement_endpoint_supported=endpoint,all_intermediate_measurement_supported=continuous,
        all_clip_common_id=continuous[-1],measurement_motion_step_valid=step,tracker_motion_step_valid=step,
        tracker_motion_reference="original fixed material ID",intact_for_fit=confirmed[rows],
        cycle_material_frame_id=trial.source[material["local"]],cycle_material_status=material["status"],
        cycle_material_positions_px=material["positions"],cycle_material_fb_error_px=material["fb_error_px"])
    return int(continuous[-1].sum()),float(depth[-1])


def export(trial,out,work,qualification,consumer,cleft,force=None,config=None):
    shaft=load_arrays(work/"shaft.npz")
    mat=load_arrays(work/"material_evidence.npz")
    burn=load_arrays(work/"clock.npz")["burn_ms"]
    times,conflict=native_clock(trial,burn)
    cal=read_json(qualification/"uncertainty.json")
    spec=read_json(qualification/"protocol.json")
    if spec["case"]!=trial.case or spec["source_sha256"]!=trial.manifest["output_sha256"]:
        raise ValueError("Uncertainty calibration belongs to a different video texture")
    noise=read_json(work/"static_noise.json")
    floor_region="background" if noise["background"]["p95_px"] is not None else "remote_precontact_rubber"
    floor=noise[floor_region]["p95_px"]
    if floor is None:
        raise ValueError("No measured local static uncertainty floor")
    sync,sync_path=sync_module(consumer)
    z=-(shaft["shift_px"][:,1]-shaft["shift_px"][0,1])*trial.mm
    visible=gap_flags(shaft["gap_px"])
    # The consumer requires finite measured displacements. The frame ledger retains every imported image.
    qualified=np.isfinite(z)&np.isfinite(times)
    for k in ("positions","fb_error_px","correlation"):
        mat[k][conflict[mat["local"]]]=np.nan
    mat["status"][conflict[mat["local"]]]=0
    def blade_table(flags):
        rows=[]
        for i in np.flatnonzero(qualified):
            gap=shaft["gap_px"][i]
            rows.append(dict(trial_id=trial.case,frame_id=int(trial.source[i]),time_s=times[i],
                blade_z_mm=z[i],blade_y_shift_px=shaft["shift_px"][i,1],contact_visible=visible[i],
                rebound_green=flags[i],contact_gap_mm=gap*trial.mm if np.isfinite(visible[i]) else np.nan))
        return rows
    flags=np.full(len(times),np.nan)
    preview=work/"video_input.csv"
    write_rows(preview,blade_table(flags))
    trace=sync._read_trace(preview,"blade_z_mm",trial.case)
    retract,hold=sync._motion_events(trace,-trace.value,max(.04,3*np.median(np.diff(trace.time))))
    if retract is None:
        raise ValueError("Official consumer cannot identify a withdrawal on the measured shaft")
    reversal=int(np.flatnonzero(trial.source==retract["frame_id"])[0])
    local=mat["local"]
    frac,coverage,rebound_flags,thresholds,tile_counts=rebound(trial,mat["positions"],mat["status"],times[local],
        min(reversal,len(local)),floor)
    flags[local]=rebound_flags
    flags[conflict]=np.nan
    write_rows(out/"blade_track.csv",blade_table(flags))
    trace=sync._read_trace(out/"blade_track.csv","blade_z_mm",trial.case)
    confirmed=np.zeros(len(times),bool)
    if force is not None:
        from subprocess import run
        run([sys.executable,"-m","tools.sync_force_video","--force",str(Path(force).resolve()),
             "--video",str((out/"blade_track.csv").resolve()),"--out",str((out/"sync").resolve()),
             "--trial-id",trial.case],cwd=consumer,check=True)
        with (out/"sync/intact.csv").open(encoding="utf-8-sig",newline="") as stream:
            ids=[int(row["frame_id"]) for row in csv.DictReader(stream)]
        confirmed=np.isin(trial.source,ids)
    contact_cue=sync._video_cue(trace,"contact_visible",before=retract["time_s"])
    rebound_cue=sync._video_cue(trace,"rebound_green",before=retract["time_s"],
                               after=contact_cue["time_s"] if contact_cue else times[trial.contact])
    end=int(trial.metadata["source_last_frame"])
    if np.any(flags==1):
        end=min(end,int(np.flatnonzero(flags==1)[0])-1)
    rows=np.arange(trial.contact,end+1)
    if not len(rows) or not qualified[rows].all():
        raise ValueError("Unresolved time or blade gaps in native comparison window")
    common,endpoint_depth=fixed_package(trial,out,mat,shaft,times,rows,cal,floor,confirmed)
    witness=np.array([int(p.stem[1:]) for p in sorted(trial.masks.glob("f*.png"))])
    witness=witness[(witness>=len(times)-28)&qualified[witness]]
    split,candidates=split_observation(trial,witness,cleft,
        float(max(cal["center"]["empirical_radial_p95_px"],floor)+1.5)) if len(witness)>=3 else (
        dict(conditional_projected_delta_s_mm=None,reason="insufficient terminal masks",recovered_ids=[]),{})
    np.savez_compressed(out/"split_witnesses.npz",**candidates)
    full=[]
    for i in range(len(times)):
        valid_time=np.isfinite(times[i])
        phase=("clock_conflict" if not valid_time else "approach" if i<trial.contact else
               "withdrawal" if i>=reversal else "hold" if hold and times[i]>=hold["time_s"] else "loading")
        full.append(dict(trial_id=trial.case,frame_id=int(trial.source[i]),local_frame=i,time_s=times[i],
           nominal_source_time_s=trial.source[i]/trial.fps,camera_burn_ms=int(burn[i]) if burn[i]>=0 else "",
           clock_kind="conflict" if not valid_time else "burn_in" if burn[i]>=0 else "source_index_200hz",
           blade_z_mm=z[i] if qualified[i] else np.nan,shaft_shift_y_px=shaft["shift_px"][i,1] if qualified[i] else np.nan,
           shaft_min_ncc=shaft["score"][i],independent_bands=int(shaft["bands"][i]),shaft_agreement_px=shaft["agreement_px"][i],
           observed_gap_px=shaft["gap_px"][i],contact_visible=visible[i] if valid_time else np.nan,
           rebound_green=flags[i],up_area_fraction_left=frac[i,0] if i<len(local) else np.nan,
           up_area_fraction_right=frac[i,1] if i<len(local) else np.nan,
           area_coverage_left=coverage[i,0] if i<len(local) else np.nan,area_coverage_right=coverage[i,1] if i<len(local) else np.nan,
           material_supported=int((mat["status"][i]==1).sum()) if i<len(local) else "",
           phase=phase,legacy_zero=int(i==trial.contact),material_packet=int(trial.contact<=i<=end),intact_for_fit=int(confirmed[i])))
    write_rows(out/"frames.csv",full)
    from src.workflows.tracking import mask_fingerprint
    sha_paths=[trial.movie,trial.norm,trial.import_path,trial.map_path,trial.track/"queries.npz",
               trial.track/"frame_mapping.npz",trial.track/"geometry.npz",trial.track/"original_surface_reference.npz",
               trial.old/"metadata.json",trial.old/"contact_zero_audit.json",qualification/"uncertainty.json",sync_path]
    params=asdict(config or QualityConfig())
    record=dict(case_id=trial.case,source_fingerprints={str(f.resolve()):digest(f) for f in sha_paths},
        material_masks_sha256=mask_fingerprint(trial.masks,sorted(set(local.tolist()+witness.tolist()))),
        source_video=str(trial.movie),historical_avi_identity=trial.manifest["source"],avi_sha256=None,
        fps=trial.fps,saved_images=len(times),saved_source_indices="frame_id in frames.csv",playback_fps=trial.manifest["fps"],
        clock=dict(stamp_readable=int((burn>=0).sum()),index_only=int((burn<0).sum()),
                   quarantined_source_ids=trial.source[conflict].tolist(),one_tick_differences=int((abs(burn-trial.source*5)==5).sum()),
                   camera_nominal_tick_s=1/trial.fps,
                   method="legible camera ms; source frame / 200 otherwise; discrepancies >1 clock tick excluded"),
        scale_um_per_px=trial.mm*1000,scale_status=trial.metadata["scale_status"],
        coordinates={**trial.metadata["coordinates"],"point_video_image_offset_px":[0,0]},blade_coordinate="z up, zero first measured shaft position",
        native_size_px=trial.metadata["native_image_size_px"],material_config=params,
        quality_semantics={"0":"missing","1":"tracked","2":"occluded","3":"rejected"},
        observation="no inferred coordinates in valid data; invalid positions NaN; cycle_material arrays use their own explicit frame IDs",
        uncertainty={"radial_px":"max(FB, hypot(conditional zone 95th percentile, static floor)); outside 2 mm unknown",
                     "regional_validation":cal,"static_noise":noise,"floor_region":floor_region,"floor_px":floor},
        source_first_frame=trial.contact,source_last_frame=end,contact_frame_id=int(trial.source[trial.contact]),
        zero_method=trial.metadata["contact_zero_method"],original_material_window_end=int(trial.metadata["source_last_frame"]),
        independent_visible_closure=contact_cue,video_withdrawal=retract,video_hold=hold,video_rebound=rebound_cue,
        rebound_method=dict(tile_pitch_mm=.125,side_extent_mm=1,depth_extent_mm=.5,
              tile_counts=tile_counts,lag_retained_frames=4,minimum_side_coverage=.60,minimum_supported_cells=4,
              high_side_fraction=.35,low_side_fraction=.15,min_samples=3,persistence_s=.035,
              positive_speed_threshold_px_s=thresholds,baseline_quantile=.995),
        material_local_last=int(local[-1]),material_id_count=len(trial.ids),common_window_ids=common,
        window_end_conditional_mm=endpoint_depth,confirmed_intact_rows=int(confirmed.sum()),split=split,
        sync=dict(reader_sha256=digest(sync_path),readable_rows=len(trace.time),z_positive="up",
                  force_status="same-trial timed force unavailable" if force is None else "provided"))
    from src.workflows.vision_review import render_review
    render_review(trial,out,record,full,mat,shaft)
    source_root=Path(__file__).resolve().parents[2]
    code=("analysis/source_clock","analysis/optical_events","analysis/rigid_blade_reference",
          "tracking/qualified_flow","tracking/material_patch_tracker","workflows/blade_cycle","workflows/material_cycle",
          "workflows/optical_qualification","workflows/qualification_report","workflows/run_trial","workflows/vision_source",
          "workflows/vision_review")
    record["software_sha256"]={f"src/{s}.py":digest(source_root/"src"/(s+".py")) for s in code}
    record["runtime"]=dict(python=sys.version.split()[0],opencv=cv2.__version__,numpy=np.__version__)
    record["output_sha256"]={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!="metadata.json"}
    write_json(out/"metadata.json",record)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True)
    p.add_argument("--case",required=True)
    p.add_argument("--qualification",required=True,type=Path)
    p.add_argument("--consumer-root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--force",type=Path)
    p.add_argument("--blade-margin-px",type=int,default=4)
    p.add_argument("--reviewed-cleft-x-px",nargs=2,type=float,metavar=("MIN","MAX"))
    a=p.parse_args()
    if a.blade_margin_px<0 or a.reviewed_cleft_x_px and a.reviewed_cleft_x_px[0]>=a.reviewed_cleft_x_px[1]:
        p.error("Invalid image-space margins")
    certified=read_json(a.qualification/"qualified_config.json")
    if a.blade_margin_px!=certified["blade_margin_px"]:
        p.error("Use a qualification produced with the same blade margin")
    trial=Trial(a.archive,a.case)
    cv2.setNumThreads(2)
    dest=a.output.resolve()
    if dest.exists() or Path(a.archive).resolve() in dest.parents:
        p.error("Use a new output directory outside the source archive")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".optical-") as tmp:
        work=Path(tmp)
        stage=work/"bundle"
        stage.mkdir()
        shaft_run(trial,work)
        np.savez_compressed(work/"clock.npz",burn_ms=read_clock(trial.movie,len(trial.source)))
        config=QualityConfig(blade_margin_px=a.blade_margin_px)
        material_run(trial,work,config)
        export(trial,stage,work,a.qualification,a.consumer_root,a.reviewed_cleft_x_px,a.force,config)
        os.rename(stage,dest)
    print(dest)


if __name__=="__main__":
    main()
