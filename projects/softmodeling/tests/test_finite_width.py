import numpy as np
import pytest
from types import SimpleNamespace

from mechanics.finite_strain import Material, response, spatial_response
from prototype.finite_width import WidthProblem, determinant_fraction, extrude_solid
from run_support import save_npz, write_json
from tools.run_finite_width import compare, digest, marker_difference, read, sa_difference, section_interpolation


MAT = Material((.1064,), (2.,), (.9424,), (2.,), poisson=.497724234,
               relaxation_s=1.7, volumetric='quadratic_j', viscous_flow='isochoric_maxwell')


def test_spatial_tangent_energy_and_material_frame_rotation():
    F = np.array([np.eye(3),np.diag([1.02,1.02,.98]),
                  [[1.03,.13,-.09],[.02,.99,.04],[.07,-.11,.98]]])
    A = np.tile(np.eye(3),(len(F),1,1))
    A[-1] = np.array([[1,.15,0],[0,1,.02],[0,0,1]])
    A[-1] = A[-1] @ A[-1].T
    dt = .0125
    result = spatial_response(F,A,dt,MAT)
    for j,E in enumerate(np.eye(9).reshape(-1,3,3)):
        eps = 1e-6
        minus,plus = [spatial_response(F+sign*eps*E,A,dt,MAT,tangent=False) for sign in (-1,1)]
        np.testing.assert_allclose(((plus['P']-minus['P'])/(2*eps)).reshape(-1,9),
                                   result['tangent'][:,:,j],atol=8e-8)
        np.testing.assert_allclose((plus['incremental_potential']-minus['incremental_potential'])/(2*eps),
                                   result['P'].reshape(-1,9)[:,j],atol=2e-8)
    angle = .37
    rot = np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
    turned = spatial_response(rot@F,A,dt,MAT,tangent=False)
    np.testing.assert_allclose(turned['P'],rot@result['P'],atol=2e-12)
    np.testing.assert_allclose(turned['metric'],result['metric'],atol=2e-12)
    np.testing.assert_allclose(np.linalg.det(result['metric']),1.,atol=3e-12)
    assert result['viscous_rate'].min() >= 0


def test_tied_kinematics_reproduces_archived_constitutive_path():
    metric = np.eye(3)[None]
    baseline_metric = metric.copy()
    for F2,dt in [(np.array([[1.02,.11],[-.03,.99]]),.025),
                  (np.array([[.98,-.05],[.03,1.03]]),.0125)]:
        F = np.eye(3)[None]
        F[0,:2,:2] = F2
        three = spatial_response(F,metric,dt,MAT)
        two = response(F[:,:2,:2],baseline_metric,dt,MAT,kinematics='plane_strain')
        np.testing.assert_allclose(three['P'][:,:2,:2],two['P'],atol=1e-10)
        np.testing.assert_allclose(three['metric'],two['metric'],atol=1e-11)
        indices = [0,1,3,4]
        np.testing.assert_allclose(three['tangent'][:,indices][:,:,indices],two['tangent'],atol=1e-8)
        metric,baseline_metric = three['metric'],two['metric']


def test_width_traction_release_recovers_incremental_poisson_expansion():
    from scipy.optimize import brentq
    # Hold x fixed, compress z, then solve for zero traction on the w face.
    dt,compression = .0125,2.e-6
    def stress(width_strain):
        F = np.diag([1.,1.-compression,1.+width_strain])[None]
        return spatial_response(F,np.eye(3)[None],dt,MAT,tangent=False)['P'][0]
    G,K = MAT.moduli()
    G += MAT.moduli(True)[0]/(1.+dt/MAT.relaxation_s)
    lam = K-2*G/3
    expansion = brentq(lambda e:stress(e)[2,2],0.,2*compression,xtol=1e-15)
    assert expansion/compression == pytest.approx(lam/(lam+2*G),rel=4e-5)
    tied,free = stress(0.),stress(expansion)
    assert tied[1,1] < free[1,1] < 0. and tied[2,2] < 0.
    assert abs(free[2,2]) < 2e-13


def test_extruded_volume_surface_virtual_work_and_markers():
    sn = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    tri = np.array([[0,1,2],[0,2,3]])
    X,cells,g,V,skin = extrude_solid(sn,tri,[-1.,0.,1.])
    assert V.sum() == pytest.approx(2.)
    assert len(skin) == 20
    # Each singly incident face lies on one of the six exterior planes.
    assert np.all(np.any(np.ptp(X[skin],axis=1)<1e-12,axis=1))
    p = object.__new__(WidthProblem)
    p.nbody,p.cells,p.grad,p.volumes = len(X),cells,g,V
    p.material = MAT
    p.material_metric = np.tile(np.eye(3),(len(cells),1,1))
    p.previous_material_metric = p.material_metric
    p.material_dt = .0125
    for tied in (False,True):
        p.node_map = np.tile(np.arange(4),3) if tied else np.arange(len(X))
        p.dofs = (3*p.node_map[cells,None]+np.arange(3)).reshape(-1,12)
        p.total = 3*(p.node_map.max()+1)
        rng = np.random.default_rng(257)
        y = rng.normal(size=(p.total//3,3))*.013
        if tied:
            y[:,2] = 0
        direction = rng.normal(size=y.shape)
        if tied:
            direction[:,2] = 0
        F = p.deformation(y)
        assert np.linalg.det(F).min() > .8
        if tied:
            np.testing.assert_allclose(F[:,:,2],np.tile([0.,0.,1.],(len(cells),1)),atol=2e-15)
        force,k,_ = p.bulk(y,True)
        eps = 1e-6
        minus,plus = [p.bulk(y+sign*eps*direction,False) for sign in (-1,1)]
        assert (plus[2]['potential']-minus[2]['potential'])/(2*eps) == pytest.approx(force@direction.ravel(),abs=2e-8)
        action = np.einsum('eij,ej->ei',k,direction.ravel()[p.dofs])
        target = np.bincount(p.dofs.ravel(),weights=action.ravel(),minlength=p.total)
        np.testing.assert_allclose((plus[0]-minus[0])/(2*eps),target,atol=1e-7)
    points = np.array([[.2,.75],[.6,.45],[.3,.3]])
    nodes,weights = section_interpolation(sn,tri,points)
    np.testing.assert_allclose(np.einsum('pa,pac->pc',weights,sn[nodes]),points,atol=1e-15)


def test_positive_endpoints_can_hide_interior_inversion_and_missing_observations():
    F = np.eye(3)[None]
    end = np.diag([-3.,-1.,1.])[None]
    assert np.linalg.det(end)[0] > 0
    frac = determinant_fraction(F,end-F)
    assert 0 < frac < .25
    assert determinant_fraction(F,np.zeros_like(F)) == 1
    def sa(intervals):
        return dict(nose_offset_intervals_mm=intervals,pole_status='no_tip_contact',pole_offset_mm=None)
    assert sa_difference(sa([]),sa([[0.,.001]]))['hausdorff_um'] is None
    assert not sa_difference(sa([]),sa([[0.,.001]]))['same_existence']
    assert sa_difference(sa([[0.,.001],[.003,.004]]),sa([[0.,.004]]))['hausdorff_um'] == pytest.approx(1.)
    dif = marker_difference(np.array([[.003,.004],[0.,0.]]),np.zeros((2,2)),[1,3])
    assert dif == pytest.approx(dict(weighted_rms_um=2.5,maximum_um=5.))


def test_compare_pairs_exact_native_depths_and_preserves_missing_sa(tmp_path):
    def populate(mode, depths):
        folder = tmp_path/mode
        (folder/'states').mkdir(parents=True)
        save_npz(folder/'reference.npz',marker_weights_mm2=[1.,3.])
        manifest = dict(mode=mode,source_commit='test',source_sha256={},source_references={},
                        section_level=5,width_refinements=0,target_mm=.0025,
                        increment_mm=.0025,minimum_increment_mm=.00015625,observer={})
        write_json(folder/'manifest.json',manifest)
        forces = [1.,2.,0.] if mode=='free' else [.75,1.5,0.]
        obs = dict(sa={k:dict(nose_offset_intervals_mm=[],pole_status='no_tip_contact',pole_offset_mm=None)
                        for k in ('minus','middle','plus')},
                   bulge={k:dict(max_outward_um=0.) for k in ('minus','plus')},
                   old_plane_strain={k:dict(delta_Fx_Fz_n=[0.,0.]) for k in ('A33_Q1_2mm','A33_Q2_2mm')})
        accepted = []
        for i,d in enumerate(depths):
            path = folder/'states'/f'{i:04d}.npz'
            save_npz(path,marker_displacements_xzw_mm=np.zeros((3,2,3)))
            accepted.append(dict(depth_mm=d,checkpoint_sha256=digest(path),observations=obs,reaction_xzw_n=forces))
        write_json(folder/'status.json',dict(status='completed',last_depth_mm=depths[-1],accepted=accepted,
                                            physical_mesh_sha256='same'))
        return folder
    args = SimpleNamespace(free=populate('free',[0.,.00125,.0025]),tied=populate('tied',[0.,.0025]),
                           output=tmp_path/'analysis')
    compare(args)
    report = read(args.output/'comparison.json')
    assert report['common_nominal'] == 2
    last = report['rows'][-1]
    assert last['delta_Fx_Fz_n'] == pytest.approx([.25,.5])
    assert not last['same_loading_depths']
    assert last['sa']['middle']['hausdorff_um'] is None
