"""Measured-area rebound and post-withdrawal, initial-coordinate particle-side brackets."""
import warnings
import cv2
import numpy as np
from src.tracking.qualified_flow import Image, QualityConfig, compare, affine_fit
from src.workflows.vision_source import gray


def rebound(trial, positions, state, time, retract, static_floor):
    # Equal reference-area tiles. One highly sampled patch cannot outweigh an entire side.
    tangent = trial.tangent
    inward = np.array([-tangent[1],tangent[0]])
    normal = ((trial.seed-trial.center)@inward)*trial.mm
    s = trial.address*trial.mm
    lag=4
    tiles=[]
    good=state==1
    for side in (-1,1):
        cells=[]
        for a in range(8):
            for b in range(4):
                selected=(side*s>=a*.125)&(side*s<(a+1)*.125)&(normal>=b*.125)&(normal<(b+1)*.125)
                if not selected.any():
                    continue
                p=positions[:,selected,1]
                g=good[:,selected]
                duration=time[lag:]-time[:-lag]
                valid=np.logical_and.reduce([g[i:i+len(g)-lag] for i in range(lag+1)])
                speed=np.full_like(p,np.nan)
                speed[lag:]=np.where(valid&(duration[:,None]>.025)&(duration[:,None]<.08),
                                     (p[:-lag]-p[lag:])/duration[:,None],np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    cells.append(np.nanmedian(speed,axis=1))
        tiles.append(np.column_stack(cells) if cells else np.empty((len(time),0)))
    frac=np.full((len(time),2),np.nan)
    coverage=np.zeros_like(frac)
    thresholds=[]
    for side,cells in enumerate(tiles):
        base=cells[lag:max(lag+1,trial.contact//2)]
        vals=base[np.isfinite(base)]
        if not len(vals) or not cells.shape[1]:
            thresholds.append(None)
            continue
        threshold=max(float(np.quantile(vals,.995)),2*static_floor/.05)
        thresholds.append(threshold)
        count=np.isfinite(cells).sum(axis=1)
        coverage[:,side]=count/cells.shape[1]
        keep=(count>=4)&(coverage[:,side]>=.60)
        frac[keep,side]=(cells[keep]>threshold).sum(axis=1)/count[keep]
    observed=np.all(np.isfinite(frac),axis=1) & np.isfinite(time)
    raw=observed & (frac.max(axis=1)>=.35)&(frac.min(axis=1)>=.15)
    raw[:trial.contact+1]=False
    raw[retract:]=False
    flag=np.full(len(time),np.nan)
    # Threshold qualification needs the whole persistence window; a future gap cannot supply negative evidence.
    flag[observed]=0
    flag[retract:]=np.nan
    edges=np.flatnonzero(np.diff(np.r_[False,raw,False]))
    for i,j in zip(edges[::2],edges[1::2]):
        if j-i>=3 and time[j-1]-time[i]>=.035:
            flag[i:j]=1
        elif j<len(raw) and not observed[j]:
            flag[i:j]=np.nan
    return frac,coverage,flag,thresholds,[c.shape[1] for c in tiles]


def search_patch(a,b,p,center):
    dx=np.arange(-16,17,1.0,dtype=np.float32)
    off=np.stack(np.meshgrid(dx,dx),axis=-1).reshape(-1,2)
    q=center+off
    cor,ok=compare(a,b,np.broadcast_to(p,q.shape),q)
    score=np.where(ok,cor,-2)
    j=int(np.argmax(score))
    others=np.linalg.norm(q-q[j],axis=1)>=3
    margin=score[j]-score[others].max()
    if score[j]<.92 or margin<.045 or np.any(abs(off[j])>=16):
        return None
    start=q[j:j+1].copy()
    ans,_,r,usable=affine_fit(a,b,p[None,:],start,np.eye(2,dtype=np.float32)[None,:,:])
    if not usable[0] or r[0]<.92 or np.linalg.norm(ans-start)>2:
        return None
    return ans[0]


def bracket(address, left, right, error_px, mm):
    if not left.any() or not right.any():
        return None,"one or both material sides missing"
    a,b=float(address[left].max()),float(address[right].min())
    if a>=b:
        return None,"initial material side order overlaps"
    return [(a-error_px)*mm,(b+error_px)*mm],"two-sided conditional bracket"


def split_observation(trial, source_rows, cleft, error_px):
    top=np.flatnonzero(trial.layer==0)
    cap=cv2.VideoCapture(str(trial.movie))
    grid=trial.grid.mask()
    def read(index):
        labels=trial.labels(index)
        if labels is None:
            raise ValueError("Split review requires an observed semantic mask")
        cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,frame=cap.read()
        if not ok:
            raise ValueError("Cannot decode reviewed image")
        return Image(gray(trial.grid(frame)),(labels==1)&~grid,labels==2,QualityConfig())
    first=read(0)
    observations=np.full((len(source_rows),len(top),2),np.nan,np.float32)
    for k,i in enumerate(source_rows):
        last=read(int(i))
        for t,j in enumerate(top):
            p=trial.seed[j]
            q=search_patch(first,last,p,p)
            if q is None:
                continue
            back=search_patch(last,first,q,p)
            if back is not None and np.linalg.norm(back-p)<=.5:
                observations[k,t]=q
    cap.release()
    seen=np.all(np.isfinite(observations[:,:,0]),axis=0)
    seen &= np.ptp(np.nan_to_num(observations[:,:,0]),axis=0)<=2.0
    left=right=np.zeros(len(top),bool)
    interval=None
    reason="no independently resolved post-cut cleft at the upper surface"
    if cleft is not None and len(source_rows)>=3:
        left=seen & np.all(observations[:,:,0]<cleft[0]-error_px,axis=0)
        right=seen & np.all(observations[:,:,0]>cleft[1]+error_px,axis=0)
        interval,reason=bracket(trial.address[top],left,right,error_px,trial.mm)
    info=dict(source_frame_ids=trial.source[source_rows].tolist(),reviewed_cleft_x_px=cleft,
              surface_proxy_depth_px=1.5,per_side_position_allowance_px=error_px,
              recovered_ids=trial.ids[top][seen].tolist(),left_ids=trial.ids[top][left].tolist(),
              right_ids=trial.ids[top][right].tolist(),conditional_projected_delta_s_mm=interval,
              reason=reason,surface_delta_status="conditional_near_surface_projection" if interval else "missing")
    return info,dict(frame_id=trial.source[source_rows],point_ids=trial.ids[top],positions_source_px=observations,
                     reidentified=np.isfinite(observations[:,:,0]),initial_s_px=trial.address[top])
