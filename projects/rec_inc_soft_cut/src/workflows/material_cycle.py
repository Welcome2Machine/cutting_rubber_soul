"""Measure the archived fixed identities through the extent of registered normalized material images."""
from pathlib import Path
import cv2
import numpy as np
from src.tracking.qualified_flow import QualifiedFlow
from src.workflows.vision_source import gray, load_arrays


def material_run(trial, output, config=None):
    mapping = load_arrays(trial.track/"frame_mapping.npz")
    local = mapping["frame_indices"]
    if not np.array_equal(local,np.arange(len(local))) or not np.array_equal(mapping["source_indices"],trial.source[local]):
        raise ValueError("Normalized material movie has a different source frame map")
    cap = cv2.VideoCapture(str(trial.norm))
    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(local):
        raise ValueError("Normalized material image count mismatch")
    n = len(trial.ids)
    pos = np.full((len(local),n,2),np.nan,np.float32)
    fb = np.full((len(local),n),np.nan,np.float32)
    corr = np.full_like(fb,np.nan)
    state = np.zeros(fb.shape,np.uint8)
    grid = trial.grid.mask()
    for k in local:
        ok,im = cap.read()
        if not ok:
            raise ValueError(f"Material EOF at {k}")
        labels = trial.labels(k)
        if labels is None:
            raise ValueError(f"No registered material mask at {k}")
        mat,blade = (labels==1)&~grid, labels==2
        if k==0:
            engine = QualifiedFlow(gray(im),mat,trial.seed,blade,config)
            good = engine.initial_valid
            pos[k,good],state[k,good] = trial.seed[good],1
        else:
            row = engine.step(gray(im),mat,blade)
            pos[k],fb[k],corr[k],state[k] = row["positions"],row["fb"],row["correlation"],row["status"]
        if k%250==0:
            print(trial.case,"material",k,len(local),"supported",int((state[k]==1).sum()),flush=True)
    cap.release()
    np.savez_compressed(Path(output)/"material_evidence.npz",positions=pos,status=state,
                        correlation=corr,fb_error_px=fb,local=local)
