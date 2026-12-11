"""Stage 2 controls. Verify full-domain reflection and independent fixed-metric stress."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from mechanics.finite_strain import Material, response
from prototype.geometry import GeometryOptions, intact_mesh
from prototype.model_config import FEMConfig
from tools.verify_intact_numerics import stored_stress


def test_reflected_p1_connectivity_and_boundary():
    config = replace(FEMConfig(), length_mm=5., height_mm=1., drop_s_mm=2.5, inclination_deg=0., max_indentation_mm=.5)
    options = GeometryOptions(mesh_grading='graded', refinement_mm=.25, surface_spacing_mm=.05, mirror_mesh=True)
    mesh, boundary = intact_mesh(config, options, fine_halfwidth_mm=.4)
    sn, tri = mesh.local_sn, mesh.triangles
    reflected = sn.copy()
    reflected[:,0] = config.length_mm-sn[:,0]
    errors, partner = cKDTree(sn).query(reflected)
    assert errors.max() < 1e-12
    assert set(map(tuple,np.sort(tri,axis=1))) == set(map(tuple,np.sort(partner[tri],axis=1)))
    assert set(map(tuple,np.sort(boundary,axis=1))) == set(map(tuple,np.sort(partner[boundary],axis=1)))
    assert set(mesh.bottom_nodes) == set(partner[mesh.bottom_nodes])
    area = mesh.bulk_data[0]
    assert area.min() > 0
    assert area.sum() == pytest.approx(5.)
    with pytest.raises(ValueError,match='centered graded P1'):
        intact_mesh(replace(config,drop_s_mm=1.5),options)
    with pytest.raises(ValueError,match='centered graded P1'):
        intact_mesh(config,options,element='q4')


@pytest.mark.parametrize('ge_alpha,gv_alpha,gv',[(2.,2.,0.),(2.,2.,.3),(4.,2.,.3),(3.,1.5,.3)])
def test_stored_ogden_stress_from_committed_energy(ge_alpha,gv_alpha,gv):
    ge,bulk=.2,14.
    F=np.array([[[1.12,.32],[-.14,.86]],[[.76,-.41],[.22,1.29]]])
    rotated=np.array([[.8,-.6,0.],[.6,.8,0.],[0.,0.,1.]])
    A=np.stack((rotated@np.diag([1.3,1/1.3,1.])@rotated.T,np.diag([.8,1.,1.25])))
    def energy(arg):
        f=np.repeat(np.eye(3)[None],len(arg),axis=0)
        f[:,:2,:2]=arg
        J=np.linalg.det(f)
        w=bulk*(J-1)**2/2
        for shear,a,material_metric in [(ge,ge_alpha,np.eye(3)),(gv,gv_alpha,A)]:
            values=np.linalg.eigvalsh(f@material_metric@f.transpose(0,2,1))
            stretches=np.sqrt(values)/np.cbrt(J)[:,None]
            w+=2*shear/a**2*(np.sum(stretches**a,axis=1)-3)
        return w
    P=stored_stress(F,A,ge,gv,bulk,ge_alpha,gv_alpha)
    for i,j in np.ndindex(2,2):
        delta=np.zeros((2,2));delta[i,j]=1e-6
        np.testing.assert_allclose(P[:,i,j],(energy(F+delta)-energy(F-delta))/(2e-6),atol=2e-8)
    nu=(3*bulk-2*ge)/(2*(3*bulk+ge))
    material=Material((2*ge/ge_alpha,),(ge_alpha,),(2*gv/gv_alpha,) if gv else (),
                      (gv_alpha,) if gv else (),nu,1.7 if gv else None,viscous_flow='isochoric_maxwell')
    q=response(F,A if gv else np.broadcast_to(np.eye(3),A.shape),.0125,material,kinematics='plane_strain')
    np.testing.assert_allclose(q['P'],stored_stress(F,q['metric'],ge,gv,bulk,ge_alpha,gv_alpha),atol=2e-9)
    if not gv:
        np.testing.assert_array_equal(q['metric'],np.broadcast_to(np.eye(3),A.shape))
        np.testing.assert_array_equal(q['equilibrium_energy'],q['incremental_potential'])
        assert not np.any(q['viscous_rate']) and not np.any(q['overstress_energy'])


@pytest.mark.parametrize('alpha,gv',[(2.,0.),(4.,.2),(4.,0.)])
def test_replay_fields_match_incremental_material(alpha,gv):
    from workbench.results import saved_state_fields, _case_label
    X=np.array([[0.,0.],[1.,0.],[0.,1.]])
    F=np.array([[[1.13,.26],[-.23,.87]]])
    ge=.18
    m=Material((2*ge/alpha,),(alpha,),(gv,) if gv else (),(2.,) if gv else (),
               .48,1.7 if gv else None,viscous_flow='isochoric_maxwell')
    title=_case_label(dict(signature=dict(material=m.to_dict())))
    assert f'G∞/Gv=0.18/{gv:g} MPa' in title
    q=response(F,np.eye(3)[None],.02,m,kinematics='plane_strain')
    f,w,_=saved_state_fields(X,X@F[0].T,[[0,1,2]],q['metric'],m.to_dict(),include_mechanics=True)
    np.testing.assert_allclose(w,q['energy'],atol=2e-12)
    np.testing.assert_allclose(f['cauchy_MPa'][:,:2,:2],q['P']@F.transpose(0,2,1)/q['J'][:,None,None],atol=1e-10)
    np.testing.assert_allclose(f['equilibrium_density_MPa'],q['equilibrium_energy'],atol=2e-12)
    np.testing.assert_allclose(f['nonequilibrium_density_MPa'],q['overstress_energy'],atol=2e-12)


def test_matched_factors_require_same_geometry_and_audited_depths():
    from tools.summarize_intact_mechanisms import Case, comparisons, slopes, window, sa_pair
    spec=dict(angle_deg=33,condition='DRY',ratio=1,group='control',target_mm=.9)
    dry=Case('dry',spec,forces={0.:(.1,0.),.25:(1.1,.3),.7:(3.35,.5)})
    wet=Case('wet',dict(spec,condition='LUB'),forces={0.:(.2,0.),.25:(1.,.1)})
    fine=Case('fine_wet',dict(spec,condition='LUB',surface_um=2.5))
    assert [(k,a.id,b.id) for k,a,b in comparisons([dry,wet,fine])]==[
        ('dry_minus_lub','dry','wet'),('finer_h_minus_coarser_h','fine_wet','wet')]
    assert slopes(dry)['rk']==pytest.approx(1.25)
    assert slopes(wet)['k2_N_per_mm'] is None
    pair=window(dry,wet,.0025,.25,.70)
    assert pair['common_nodes']==1 and pair['expected_nodes']==181 and not pair['window_complete']
    assert sa_pair(dry,wet,.25,'primary')['a_nose_offset_intervals_mm'] is None
    dry.observations[.25,'primary']=dict(pole_status='unique',pole_offset_mm=.02,pole_candidates_mm=[.02],
        nose_status='connected',nose_offset_intervals_mm=[[.015,.023]])
    wet.observations[.25,'primary']=dict(pole_status='no_tip_contact',pole_offset_mm=None,pole_candidates_mm=[],
        nose_status='no_nose_contact',nose_offset_intervals_mm=[])
    result=sa_pair(dry,wet,.25,'primary')
    assert result['empty_nonempty_changed'] and result['nose_Hausdorff_mm'] is None and result['delta_unique_pole_mm'] is None


def test_plotted_addresses_preserve_gaps_ties_and_separate_intervals():
    from tools.plot_intact_fy_sa import observation, sa_coordinates
    zero = observation('unique', 0., [0.], 'no_nose_contact', [])
    absent = observation('no_tip_contact', None, [], 'no_nose_contact', [])
    tied = observation('ambiguous', None, [-.007, .009], 'disconnected',
                       [[-.008, -.006], [.008, .011]])
    starts, points, branches = sa_coordinates([.1,.2,.3], [zero,absent,tied])
    assert points == [(.1,0.)]
    assert branches == [(.3,-7.),(.3,9.)]
    assert starts == [((.3,-8.),(.3,-6.)), ((.3,8.),(.3,11.))]
    with pytest.raises(ValueError):
        observation('ambiguous', -.007, [-.007,.009], 'no_nose_contact', [])
    with pytest.raises(ValueError):
        observation('no_tip_contact', 0., [], 'no_nose_contact', [])


def test_force_footprint_keeps_nodal_components_and_does_not_invent_a_pole():
    import json
    from tools.replay_intact_drivers import footprint_stats
    terms = [dict(body_edge=[1,2], edge_alpha=.5, fn_N=2., S_minus_S0_mm=.15),
             dict(body_edge=[4,5], edge_alpha=1., fn_N=1., S_minus_S0_mm=.5)]
    ranks = {i:i for i in range(6)}
    bounds = np.array([0,.05,.15,.25,.35,.45,.5])
    result = footprint_stats(terms,ranks,bounds)
    assert result['center_mm'] == pytest.approx(.8/3)
    assert result['point_span_mm'] == pytest.approx(.35)
    assert result['component_count']==2 and result['active_nodes']==3
    assert result['width_mm']==pytest.approx(.25)
    np.testing.assert_allclose(json.loads(result['components']),[[.05,.25,2,.15],[.45,.5,1,.5]])
    empty = footprint_stats([],ranks,bounds)
    assert empty['center_mm'] is None and empty['width_mm']==0


def test_disk_clipping_handles_circle_inside_triangle_and_half_disk_on_edge():
    from tools.intact_surface_fields import disk_areas
    triangle = np.array([[[-3.,-3.],[3.,-3.],[0.,4.]]])
    np.testing.assert_allclose(disk_areas(triangle,np.zeros(2),1),np.pi)
    mesh = np.array([[[-2.,0.],[2.,0.],[2.,-2.]],[[-2.,0.],[2.,-2.],[-2.,-2.]]])
    for x in (-.4,0,.4):
        for radius in (.01,.3,1.):
            np.testing.assert_allclose(disk_areas(mesh,np.array([x,0]),radius).sum(),np.pi*radius**2/2,rtol=2e-13)
    np.testing.assert_allclose(disk_areas(mesh,np.array([0.,1.]),1.),0.,atol=2e-15)


def test_cut_surface_preserves_tied_peak_positions_and_event_brackets():
    from tools.intact_surface_fields import flank_intervals,peak_summary,sample_requests
    from tools.summarize_intact_drivers import interval_shifts
    import json
    offsets=np.array([[0.,1.],[1.,2.],[2.,3.]])
    x=np.array([[-2.,-1.],[-1.,1.],[1.,2.]])
    sides=flank_intervals(offsets,x)
    values=np.array([2.,1.,2.])
    assert peak_summary(values,*sides['all'])==(2.,[[0.,1.],[2.,3.]])
    assert peak_summary(values,*sides['left'])==(2.,[[0.,1.]])
    np.testing.assert_allclose(sides['right'][0][1],1.5)
    shifts=json.loads(interval_shifts([[0.,1.],[4.,5.]],[[1.,2.]]))
    assert shifts==[[-2.,0.],[2.,4.]]
    requests=sample_requests(np.array([0.,.7,.72,.7225]),33,.9)
    assert ('lub_event',.7205,'lower',2) in requests and ('lub_event',.7205,'upper',3) in requests
    assert ('dry_event',.769,'outside',None) in requests


def test_physical_radius_surface_mean_uses_partial_reference_edges():
    from tools.intact_surface_fields import reference_surface_mean
    edges=np.array([[-.08,-.01],[-.01,.02],[.02,.09]])
    lam=np.array([1.2,2.,3.])
    measured=reference_surface_mean(edges,lam,.005,.025)
    assert measured==pytest.approx((.01*1.2+.03*2+.01*3)/.05)
    fine=np.array([[-.08,-.01],[-.01,.005],[.005,.02],[.02,.09]])
    assert reference_surface_mean(fine,np.array([1.2,2.,2.,3.]),.005,.025)==pytest.approx(measured)
    with pytest.raises(AssertionError):
        reference_surface_mean(edges,lam,0.,.1)


def test_queue_requires_explicit_event_in_the_accepted_path(tmp_path):
    import json
    from tools.run_material_queue import summarize_case
    job=dict(target_mm=.005,angle=33,mu=.1,extra_depths_mm=[.003])
    (tmp_path/'states').mkdir()
    def summarize(depths):
        steps=[dict(depth_mm=d,reaction_fz_n=d,residual_n=1e-5,min_j=.99,minimum_distance_mm=.001) for d in depths]
        for i in range(len(steps)):
            (tmp_path/'states'/f'{i:04d}.npz').touch()
        report=dict(steps=steps,force_tolerance_n=1e-4,signature=dict(config=dict(inclination_deg=33,friction_coefficient=.1)),
                    settings=dict(increment=.0025),status='completed',target_mm=.005,completed=True)
        (tmp_path/'result.json').write_text(json.dumps(report))
        (tmp_path/'audit.json').write_text(json.dumps(dict(passed=True,states=len(steps),rows=[dict(passed=True)]*len(steps))))
        return summarize_case(tmp_path,job,0)
    assert not summarize([0,.0025,.005])['full_target_coverage_passed']
    assert summarize([0,.0025,.003,.005])['mechanics_completed']
