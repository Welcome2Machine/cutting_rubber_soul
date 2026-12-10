import numpy as np

from src.analysis.reference_slip_check import reference_distances, estimate_skin, split_address, SplitSurfaceMap
from src.analysis.local_opening_check import opening_gauge, consistent_opening, persistent_cell_recoil
from src.analysis.bracketed_material_transport import bracketed_addresses, cross_anchor_intervals, verified_addresses


def test_reference_arc_chord_projection_and_holes():
    boundary = np.array([[0., 0.], [3., 4.], [6., 0.], [12., 0.]])
    s = boundary[:, 0]
    arc, chord = reference_distances(s,boundary,3.,[0.,3.,6.,12.,14.],3.)
    np.testing.assert_allclose(arc, [-5.,0.,5.,np.nan,np.nan], equal_nan=True)
    np.testing.assert_allclose(chord, [5.,0.,5.,np.nan,np.nan], equal_nan=True)
    arc,chord = reference_distances(s,boundary,0.,[6.],3.)
    np.testing.assert_allclose([arc[0],chord[0]],[10.,6.])


def test_split_inverse_follows_material_under_rigid_motion_and_rejects_occlusion():
    s = np.arange(15.)*6.
    angle=.55
    rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    d = np.tile([1.5,7.5,13.5],(len(s),1))
    t = np.stack((np.broadcast_to(s[:,None],d.shape),d),axis=2)@rot+[18.,13.]
    skin=estimate_skin(t,d)
    for label in (33.,51.):
        tip=np.array([label,0.])@rot+[18.,13.]
        est=split_address(s,skin,tip,6.)
        np.testing.assert_allclose(est,[label,0.,0.],atol=1e-10)
    hidden=skin.copy();hidden[::2]=np.nan
    assert split_address(s,hidden,tip,6.) is None
    assert split_address(s,skin,tip+[0.,15.],6.) is None


def test_split_inverse_declines_two_material_branches_at_the_apex():
    s=np.arange(13.)*6.
    x=np.array([0,6,12,18,24,30,36,30,24,18,12,6,0])
    skin=np.column_stack([x,np.zeros_like(x)])
    assert split_address(s,skin,[16.,0.],6.) is None


def test_opening_gauge_distinguishes_a_step_from_continuous_strain():
    x,y=np.meshgrid(np.arange(-34.,36.,4.),np.arange(-10.,11.,4.))
    p=np.column_stack([x.ravel(),y.ravel()]); x,y=p.T
    folds=(np.indices((6,18)).sum(axis=0)%2).ravel()
    ok=np.ones(len(x),bool)
    u=.8+.013*x-.008*y+.0005*x*y+.0002*x*x
    for jump,expected in [(0.,False),(1.2,True),(-1.2,False)]:
        end=p.copy();end[:,0]+=u+jump*(x>0);end[:,1]+=2.
        result=opening_gauge(p,end,ok,folds,[0.,0.]); assert result is not None
        np.testing.assert_allclose(result[0],jump,atol=.002)
        assert bool(consistent_opening(result,.4))==expected
    assert opening_gauge(p,end,x<0,folds,[0.,0.]) is None


def test_hidden_outer_layer_and_whole_column_material_round_trip():
    s=np.arange(19.)*6;boundary=np.column_stack([s,s*0]);cols=np.repeat(np.arange(len(s)),5);layers=np.tile(np.arange(5),len(s))
    seeds=boundary[cols]+np.column_stack([cols*0,1.5+layers*6]);H=np.array([[1.1,.12],[-.25,.92]]);shift=[7.,15.]
    mapper=SplitSurfaceMap(seeds,cols,layers,dict(surface_s_px=s,boundary_xy=boundary,tangent=[1.,0.],inward_normal=[0.,1.],station_pitch_px=6.))
    current=seeds@H.T+shift;support=layers>0;target=np.array([51.,0.])@H.T+shift
    for mode in ('split','withhold_station'):
        observed=mapper.address(current,support,target,visible=True,validate_by=mode)
        assert observed is not None
        np.testing.assert_allclose(observed[:3],[51.,0.,0.],atol=1e-10)
        heldout=mapper.address(current,layers>=0,np.array([48.,7.5])@H.T+shift,visible=True,layer_depth=7.5,exclude_station=8,validate_by=mode)
        assert heldout is not None and abs(heldout[0]-48)<1e-8
        assert mapper.address(current,support,target,visible=False,validate_by=mode) is None
        assert mapper.address(current,support,target-[0.,20.],visible=True,validate_by=mode) is None


def test_recoil_times_first_visible_rise_after_a_compressive_plateau():
    frames=np.arange(90);x,y=np.meshgrid([0.,5.,10.,15.],[0.,5.,10.]);seed=np.column_stack([x.ravel(),y.ravel()]);xy=np.tile(seed,(90,1,1))
    xy[:,:,1]+=np.minimum(frames,35)[:,None]*.05
    assert persistent_cell_recoil(frames,xy,40) is None
    xy[:,:,1]-=np.clip(frames-44,0,15)[:,None]*.13
    seen,confirmed,peak,amount=persistent_cell_recoil(frames,xy,40)
    assert seen==46 and peak<=44 and confirmed>seen and amount>=.5
    assert persistent_cell_recoil(frames,xy[:,:5],40) is None


def test_cross_channel_transport_respects_holes_conflicting_anchors_and_horizon():
    t=np.arange(7)*.04;truth=2*t+2*t*t;rate=2+4*t
    anchors=np.full((2,7),np.nan);cache=np.vstack([rate,rate]);ok=np.ones(7,bool)
    anchors[0,[0,4,6]]=truth[[0,4,6]];anchors[1,[1,5]]=truth[[1,5]]
    def estimate(q=anchors,v=cache,permitted=ok,times=t):return bracketed_addresses(times,q,v,permitted)['address_px']
    np.testing.assert_allclose(estimate()[2:4],truth[2:4],atol=1e-10)
    occluded=ok.copy();occluded[3]=False;assert np.isnan(estimate(permitted=occluded)[2])
    broken=cache.copy();broken[0,4]=np.nan;assert np.isnan(estimate(v=broken)[2])
    changed=anchors.copy();changed[0,4]+=3.;assert np.isnan(estimate(q=changed)[2])
    jumped=t.copy();jumped[3:]+=.06;assert np.isnan(estimate(times=jumped)[2])


def test_mixed_method_endpoints_require_two_velocities_and_bounded_support():
    times = np.arange(6) * .04
    true_address = 20 + 7 * times
    anchors = np.full((2, len(times)), np.nan)
    anchors[0, 1], anchors[1, 4] = true_address[1], true_address[4]
    rates = np.full_like(anchors, 7.)
    ok = np.ones(len(times), dtype=bool)
    result = verified_addresses(times, anchors, rates, ok)
    np.testing.assert_allclose(result['address_px'][1:5], true_address[1:5])
    assert np.isnan(result['address_px'][[0, 5]]).all()
    assert (result['variant'][1:5] == 'mixed_endpoints').all()
    assert (result['left_index'][1:5] == 1).all() and (result['right_index'][1:5] == 4).all()
    rates[1, 3] = np.nan
    assert np.isnan(cross_anchor_intervals(times, anchors, rates, ok)['address_px']).all()
    rates[1] = 85.
    assert np.isnan(cross_anchor_intervals(times, anchors, rates, ok)['address_px']).all()
    rates[1] = 7.
    ok[3] = False
    assert np.isnan(cross_anchor_intervals(times, anchors, rates, ok)['address_px']).all()
    ok[3] = True
    anchors[0, 4] = anchors[1, 4] + 3.
    assert np.isnan(verified_addresses(times, anchors, rates, ok)['address_px']).all()
