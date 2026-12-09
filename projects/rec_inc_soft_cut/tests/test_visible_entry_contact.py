import numpy as np

from src.analysis.visible_entry_contact import entry_material_address, measured_skin, near_skin_path
from src.analysis.visible_entry_geometry import OpticalBlade, exposed_apex, visible_entry, TOP, RADIUS, BOTTOM


def test_observed_skin_requires_bracketing_and_keeps_occlusion_gaps():
    station_s = np.arange(-48., 49., 6.)
    boundary = np.column_stack((station_s, np.full(len(station_s),40.)))
    ref = dict(boundary_xy=boundary, surface_s_px=station_s, inward_normal=np.array([0.,1.]))
    stations = np.repeat(np.arange(len(station_s)),4)
    layers = np.tile(np.arange(4),len(station_s))
    seeds = boundary[stations] + np.column_stack((np.zeros(len(stations)),1.5+6*layers))
    now = seeds+[7.,3.]
    seen = np.ones(len(seeds),bool)
    skin = measured_skin(ref,seeds,stations,layers,now,seen)
    np.testing.assert_allclose(skin,boundary+[7.,3.],atol=1.e-10)
    point = np.array([9.,43.])
    assert abs(near_skin_path(skin,station_s,point)["address"]-2.)<1.e-10
    estimate = entry_material_address(ref,seeds,now,seen,point)
    assert abs(estimate["address"]-2.)<1.e-8
    assert entry_material_address(ref,seeds,now,seen,point+[0,15]) is None
    assert near_skin_path(skin,station_s,point+[0,19]) is None
    seen[stations==len(station_s)//2]=False
    broken=measured_skin(ref,seeds,stations,layers,now,seen)
    assert near_skin_path(broken,station_s,point) is None


def test_exposed_blade_and_an_occluding_rubber_surface_are_distinct():
    y,x=np.mgrid[-TOP:BOTTOM+1,-RADIUS:RADIUS+1]
    radius = np.clip((-y+2)*.28,0,13)
    intensity=110*(1+0.15*np.sin(y/8.))
    template=3.+np.where(y<-2.,intensity/(1+np.exp(np.clip((abs(x)-radius)/.9,-50,50))),0.)
    blade=OpticalBlade(template)
    pose=np.array([float(RADIUS),float(TOP)])
    raw=np.uint8(np.clip(template,0,255))
    assert visible_entry(raw,pose,blade) is None
    assert exposed_apex(np.full_like(raw,8),pose) is None
    assert np.isnan(blade.pose(np.full_like(raw,8),pose)).all()
    height=-23.
    x0=np.interp(TOP+height,np.flatnonzero(np.isfinite(blade.flank)),blade.flank[np.isfinite(blade.flank)])
    rubber=55+6*np.cos(.6*x+.2*y)
    cut=np.where(y>=height+.45*(x-x0),rubber,raw).astype(np.uint8)
    obs=visible_entry(cut,pose,blade)
    assert obs is not None
    assert np.linalg.norm(obs[0]-(pose+[x0,height]))<4
    assert np.linalg.norm(obs[0]-pose)>17
