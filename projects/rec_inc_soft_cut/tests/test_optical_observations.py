"""Guard image-only identity, camera time and nonunique material-side brackets."""
from types import SimpleNamespace
import numpy as np
import cv2

from src.analysis.optical_events import bracket, rebound
from src.tracking.qualified_flow import QualifiedFlow
from src.workflows.run_trial import native_clock
from src.workflows.blade_cycle import static_rois
from src.tracking.fixed_grid import FixedGridProcessor, grid_0915_config


def test_core_margin_and_lost_identity_have_distinct_states():
    rng=np.random.default_rng(30)
    frame=rng.integers(10,220,(80,80),dtype=np.uint8)
    points=np.float32([[32,32],[40,32],[58,58]])
    free=np.ones(frame.shape,bool)
    steel=np.zeros(frame.shape,bool)
    engine=QualifiedFlow(frame,free,points,steel)
    steel[16:47,28:38]=True
    obscured=frame.copy()
    obscured[steel]=255
    row=engine.step(obscured,~steel,steel)
    assert row["status"].tolist()==[2,3,1]
    assert np.isnan(row["positions"][:2]).all()
    for _ in range(12):
        row=engine.step(obscured,~steel,steel)
    assert row["status"][0]==0
    row=engine.step(frame,free,np.zeros_like(steel))
    assert row["status"][0]==0 and np.isnan(row["positions"][0]).all()


def test_clock_preserves_native_ids_and_quarantines_displaced_content():
    source=np.array([0,3,5,8,10])
    trial=SimpleNamespace(source=source,fps=200.)
    time,bad=native_clock(trial,np.array([0,-1,6430,45,50]))
    assert bad.tolist()==[False,False,True,False,False]
    np.testing.assert_allclose(time[[0,1,3,4]],[0,.015,.045,.05])
    assert np.isnan(time[2])


def test_camera_overlay_cannot_supply_stationary_background_fiducials():
    grid=FixedGridProcessor(grid_0915_config())
    frame=np.zeros((768,1024),np.uint8)
    frame[grid.mask()]=180
    cv2.putText(frame,"200 fps",(924,84),cv2.FONT_HERSHEY_SIMPLEX,.55,255,2)
    labels=np.zeros_like(frame)
    labels[410:]=1
    trial=SimpleNamespace(grid=grid,center=np.array([490,190]),mm=.0065,labels=lambda index:labels)
    pts,photo=static_rois(trial,grid(frame))
    assert not len(pts[0])
    assert photo.any() and not photo[:121,890:].any()
    assert not (photo & cv2.dilate(grid.mask().astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)).any()


def test_material_side_bracket_widens_and_refuses_overlapping_order():
    s=np.array([-9.,-3.,4.,12.])
    l=np.array([1,1,0,0],bool)
    r=~l
    np.testing.assert_allclose(bracket(s,l,r,1,.01)[0],[-.04,.05])
    assert bracket(s,l,np.array([1,0,0,1],bool),1,.01)[0] is None
    assert bracket(s,l,np.zeros(4,bool),1,.01)[0] is None


def test_upward_area_needs_spatial_coverage_and_continuous_evidence():
    points=np.array([(x,y) for x in np.r_[-93.75:-5:12.5,6.25:94:12.5] for y in [6.25,18.75,31.25,43.75]],np.float32)
    trial=SimpleNamespace(tangent=np.array([1,0]),seed=points,center=np.zeros(2),mm=.01,address=points[:,0],contact=12)
    time=np.arange(38)*.0125
    p=np.repeat(points[None,:,:],len(time),axis=0)
    p[16:23,:,1]-=np.arange(7)[:,None]*.4
    p[23:,:,1]-=2.4
    state=np.ones(p.shape[:2],np.uint8)
    state[28:32,points[:,0]<0]=0
    frac,cov,flags,_,_=rebound(trial,p,state,time,35,.05)
    assert np.nanmax(frac[17:23])==1 and (flags[17:23]==1).any()
    assert cov[30,0]==0 and np.isnan(flags[30])
    assert np.isnan(flags[35:]).all()
