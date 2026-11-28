"""Conforming graded squares and isoparametric four-node plane-strain geometry."""
import numpy as np

# Counterclockwise from lower left. Gauss history order is identical in every cell.
CORNERS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
GAUSS = CORNERS / np.sqrt(3.)


def shape(points):
    xi, eta = np.asarray(points).T
    a, b = CORNERS.T
    x = 1 + xi[:, None]*a
    y = 1 + eta[:, None]*b
    return .25*x*y, .25*np.stack((a*y, b*x), axis=-1)


def reference_data(corners, samples):
    """Reference area weights and physical shape gradients, cell then sample."""
    _, natural = shape(samples)
    maps = np.einsum('eai,qaJ->eqiJ', corners-corners[:, :1], natural)
    weights = np.linalg.det(maps)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Non-positive quadrilateral reference Jacobian')
    gradients = natural[None] @ np.linalg.inv(maps)
    return weights.ravel(), gradients.reshape(-1, 4, 2)


def interpolation_weights(corners, positions):
    """Invert the bilinear material map for points already located in convex cells."""
    coords = np.zeros((len(corners), 2))
    offsets = corners - corners[:, :1]
    target = positions - corners[:, 0]
    for _ in range(12):
        values, natural = shape(coords)
        error = np.einsum('pa,pai->pi', values, offsets) - target
        if np.max(np.abs(error), initial=0.) < 1e-13:
            break
        jac = offsets.transpose(0, 2, 1) @ natural
        coords -= np.linalg.solve(jac, error[..., None])[..., 0]
    values, _ = shape(coords)
    if np.max(np.abs(coords), initial=0.) > 1+1e-9 or not np.allclose(
            np.einsum('pa,pai->pi', values, offsets), target, atol=1e-12, rtol=0):
        raise ValueError('Failed to locate material point in its reference quadrilateral')
    return values


def view_triangles(cells):
    """The two triangles per cell are solely a drawing and point-location index."""
    return cells[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def _transition_patch(a, b, c, d):
    """Three boundary segments on ab connect to one on cd via four convex quads."""
    e, f = (2*a+b)/3, (a+2*b)/3
    g = (e + (2*d+c)/3)/2
    h = (f + (d+2*c)/3)/2
    return [[a, e, g, d], [e, f, h, g], [f, b, c, h], [g, h, c, d]]


def graded_squares(config, options, halfwidth):
    """Triply subdivided square patches with conforming 3:1 transition cells.

    Integer leaf coordinates make adjacency exact. A leaf meeting a finer neighbor
    has three segments on that side; the rotated transition preserves those nodes.
    Multiple split sides use the same stencil around a single interior square.
    """
    coarse, tip = config.mesh_size_mm, options.surface_spacing_mm
    dims = np.array([config.length_mm, config.height_mm])
    roots = np.rint(dims/coarse).astype(int)
    levels = round(np.log(coarse/tip)/np.log(3))
    if (levels < 0 or not np.isclose(coarse, tip*3**levels, rtol=1e-10, atol=0)
            or np.any(roots < 1) or not np.allclose(roots*coarse, dims, rtol=0, atol=1e-10)):
        raise ValueError('Square grid requires exact specimen tiling and coarse/tip = 3**levels')
    if options.reference_layout is not None:
        raise ValueError('A triangular reference layout is incompatible with Q4 connectivity')
    root = 3**levels
    sizes = [3**i for i in range(levels+1)]
    leaves = set()
    pending = [(i*root, j*root, root) for i in range(roots[0]) for j in range(roots[1])]

    def children(x, y, width):
        h = width//3
        return [(x+i*h, y+j*h, h) for i in range(3) for j in range(3)]

    while pending:
        x, y, h = pending.pop()
        # Closest point of the leaf to the dense rectangular material patch.
        left, right = x*tip, (x+h)*tip
        lateral = max(config.drop_s_mm-halfwidth-right, left-config.drop_s_mm-halfwidth, 0.)
        below = max(config.height_mm-options.contact_layer_depth_mm-(y+h)*tip, 0.)
        target = tip + options.size_gradient*max(lateral, below)
        if h > 1 and h*tip > target*(1+1e-10):
            pending.extend(children(x, y, h))
        else:
            leaves.add((x, y, h))

    def neighbors(x, y, h):
        mid = h//2
        for px, py in ((x+mid, y-1), (x+h, y+mid), (x+mid, y+h), (x-1, y+mid)):
            leaf = next(((px//k*k, py//k*k, k) for k in sizes if (px//k*k, py//k*k, k) in leaves), None)
            yield leaf

    while True:
        split = {neighbor for x,y,h in leaves for neighbor in neighbors(x,y,h)
                 if neighbor is not None and neighbor[2] > 3*h}
        if not split:
            break
        for leaf in split:
            leaves.remove(leaf)
            leaves.update(children(*leaf))

    vertices, cells = {}, []
    for x,y,h in sorted(leaves):
        outer = np.array([[x,y], [x+h,y], [x+h,y+h], [x,y+h]], dtype=float)
        finer = [i for i,nb in enumerate(neighbors(x,y,h)) if nb is not None and nb[2] < h]
        if not finer:
            patch = [outer]
        elif len(finer) == 1:
            patch = _transition_patch(*np.roll(outer, -finer[0], axis=0))
        else:
            inner = (outer + outer.mean(axis=0))/2
            patch = [inner]
            for i in range(4):
                j = (i+1)%4
                strip = [outer[i], outer[j], inner[j], inner[i]]
                patch.extend(_transition_patch(*strip) if i in finer else [strip])
        for quad in patch:
            # All stencil vertices are multiples of 1/24 in finest lattice units.
            keys = np.rint(np.array(quad)*24).astype(int)
            cells.append([vertices.setdefault(tuple(point),len(vertices)) for point in keys])
    return np.array(list(vertices), dtype=float)*(tip/24), np.array(cells, dtype=int)
