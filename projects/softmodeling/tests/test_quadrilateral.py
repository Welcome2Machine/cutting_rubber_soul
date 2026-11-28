import numpy as np
import pytest

from prototype.geometry import GeometryOptions, intact_mesh, mesh_boundary
from prototype.ipc_reference import determinant_step
from prototype.material import bulk
from prototype.model_config import FEMConfig, FEMMesh
from prototype.quadrilateral import CORNERS, GAUSS, interpolation_weights, shape, view_triangles


def one_cell(x):
    cells = np.arange(4)[None]
    empty = np.array([],int)
    return FEMMesh(x,x,view_triangles(cells),empty,empty,empty,empty,empty,quadrilaterals=cells)


def test_graded_conformity_and_patch():
    cfg = FEMConfig(mesh_size_mm=1.25, inclination_deg=57.)
    geom = GeometryOptions(surface_spacing_mm=1.25/3**4, mesh_grading='graded',contact_layer_depth_mm=.03)
    mesh,_ = intact_mesh(cfg,geom,element='q4',fine_halfwidth_mm=.3)
    boundary = mesh_boundary(mesh.cells)
    xy = mesh.local_sn[boundary]
    exterior = np.zeros(len(xy),bool)
    for axis,end in [(0,30.),(1,5.)]:
        for edge in (0.,end):
            exterior |= np.isclose(xy[:,:,axis],edge).all(axis=1)
    assert exterior.all()
    edges = np.sort(np.stack((mesh.cells,np.roll(mesh.cells,-1,axis=1)),axis=-1).reshape(-1,2),axis=1)
    _, multiplicity = np.unique(edges,axis=0,return_counts=True)
    assert max(multiplicity) == 2
    assert len(mesh.local_sn)-len(multiplicity)+len(mesh.cells) == 1
    assert min(mesh.bulk_data[0]) > 0
    assert mesh.bulk_data[0].sum() == pytest.approx(150.)
    F = np.array([[1.03,.02],[-.08,.98]])
    u = mesh.reference_xy @ (F-np.eye(2)).T
    for at_corners in (False,True):
        assert np.max(abs(np.eye(2)+mesh.displacement_gradients(u,corners=at_corners)-F)) < 2e-12
    corners = mesh.local_sn[mesh.cells]
    weights = shape(np.array([[.25,-.57]]))[0][0]
    points = weights @ corners
    np.testing.assert_allclose(interpolation_weights(corners,points),np.tile(weights,(len(corners),1)),atol=2e-12)


def test_bilinear_mode_and_corner_path():
    mesh = one_cell(CORNERS.copy())
    u = np.zeros((4,2))
    u[2,1] = -2.2
    D = mesh.displacement_gradients(u)
    assert np.linalg.det(np.eye(2)+D).min() > 0
    corner_D = mesh.displacement_gradients(u,corners=True)
    assert np.linalg.det(np.eye(2)+corner_D).min() < 0
    assert determinant_step(np.broadcast_to(np.eye(2),corner_D.shape),corner_D) < 1
    # The gradient of this xy mode varies inside the cell.
    assert len(np.unique(np.round(D[:,1,0],6))) == 2
    assert mesh.integration_nodes.shape == (len(GAUSS),4)


def test_distorted_q4_energy_force_and_consistent_tangent():
    mesh=one_cell(np.array([[0.,0.],[1.3,.1],[.9,1.],[.1,.9]]))
    config=FEMConfig(ogden_alpha=2.)
    u=np.array([[0.,0.],[.01,-.02],[.04,.07],[-.015,.02]]).ravel()
    v=np.array([0.,0.,-.1,.2,.3,-.2,.12,.3])
    r,k,dofs,_,_=bulk(mesh,u,config)
    assert dofs.tolist() == [list(range(8))]
    h=1e-6
    rp,_,_,ep,_=bulk(mesh,u+h*v,config,with_tangent=False)
    rm,_,_,em,_=bulk(mesh,u-h*v,config,with_tangent=False)
    np.testing.assert_allclose((ep-em)/(2*h),r[0]@v,rtol=1e-7)
    np.testing.assert_allclose((rp-rm)[0]/(2*h),k[0]@v,rtol=2e-7,atol=1e-8)
