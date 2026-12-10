"""Geometric checks in the original free-surface material coordinates (pixels)."""
import numpy as np

from .contact_material_mapping import fit_local


def reference_distances(stations, boundary, origin, address, pitch):
    """Signed polyline arclength and unsigned chord. Reject holes and extrapolation."""
    stations = np.asarray(stations, float)
    boundary = np.asarray(boundary, float)
    address = np.atleast_1d(np.asarray(address, float))
    if not (len(stations) >= 2 and boundary.shape == (len(stations), 2)
            and np.isfinite(boundary).all() and np.all(np.diff(stations) > 0)):
        raise ValueError('Expected a finite ordered original surface')
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(boundary, axis=0), axis=1))]
    valid = (np.isfinite(address) & (address >= stations[0]) & (address <= stations[-1])
             & (stations[0] <= origin <= stations[-1]))
    lo, hi = np.minimum(address, origin), np.maximum(address, origin)
    for i in np.flatnonzero(np.diff(stations) > 1.05 * pitch):
        valid &= ~((lo < stations[i+1]) & (hi > stations[i]))
    signed = np.interp(address, stations, arc) - np.interp(origin, stations, arc)
    offsets = [np.interp(address, stations, v) - np.interp(origin, stations, v) for v in boundary.T]
    return np.where(valid, signed, np.nan), np.where(valid, np.hypot(*offsets), np.nan)


def estimate_skin(positions, depths):
    """Extrapolate three locations of one material station to original normal depth zero."""
    p, d = np.asarray(positions, float), np.asarray(depths, float)
    # A prediction of the shallowest texture from the other two tests curvature.
    with np.errstate(invalid='ignore', divide='ignore'):
        shallow = p[:, 1] + (p[:, 2]-p[:, 1]) * ((d[:, 0]-d[:, 1])/(d[:, 2]-d[:, 1]))[:, None]
        skin = p[:, 0] - (p[:, 1]-p[:, 0]) * (d[:, 0]/(d[:, 1]-d[:, 0]))[:, None]
    ok = ((d[:, 0] >= 0) & (d[:, 0] <= 3) & (np.diff(d, axis=1) > 0).all(axis=1)
          & (np.linalg.norm(shallow-p[:, 0], axis=1) <= 1.5))
    return np.where(ok[:, None], skin, np.nan)


def split_address(stations, skin, tip, pitch, max_gap=2., agreement=2.):
    """Two disjoint station profiles must bracket the tip and give one common address."""
    stations, skin, tip = np.asarray(stations), np.asarray(skin), np.asarray(tip)
    result = []
    for phase in (0, 1):
        s, xy = stations[phase::2], skin[phase::2]
        delta = np.diff(xy, axis=0)
        length2 = np.sum(delta*delta, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            weight = np.sum((tip-xy[:-1])*delta, axis=1)/length2
        address = s[:-1] + weight*np.diff(s)
        gap = np.linalg.norm(xy[:-1]+weight[:, None]*delta-tip, axis=1)
        good = ((np.diff(s) <= 2.05*pitch) & (length2 >= 1.) & (weight >= 0) & (weight <= 1)
                & (gap <= max_gap))
        if not good.any():
            return None
        # Two distinct material addresses close to the apex can occur after folding.
        if np.ptp(address[good]) > agreement:
            return None
        best = np.argmin(np.where(good, gap, np.inf))
        result.append((address[best], gap[best]))
    if abs(result[0][0]-result[1][0]) > agreement:
        return None
    return float(np.mean([x[0] for x in result])), float(abs(result[0][0]-result[1][0])), float(max(x[1] for x in result))


class SplitSurfaceMap:
    """Invert a local material map twice, using disjoint original station columns.

    The target must be certified as visible by the calling image observer. The
    two fits compare against observed shallow texture on the opposite columns.
    A finite value is an inferred original-surface address, including when the
    outermost texture is missing. No time extrapolation is used.
    """

    def __init__(self, seeds, station_ids, layers, surface):
        self.ref = np.asarray(seeds, float)
        self.station = np.asarray(station_ids, int)
        self.layer = np.asarray(layers, int)
        self.s = np.asarray(surface['surface_s_px'], float)
        self.xy = np.asarray(surface['boundary_xy'], float)
        self.axes = np.column_stack([surface['tangent'], surface['inward_normal']]).astype(float)
        self.pitch = float(surface['station_pitch_px'])
        if (self.ref.shape!=(len(self.station),2) or self.layer.shape!=self.station.shape
                or self.xy.shape!=(len(self.s),2) or len(self.s)<4 or not np.isfinite(self.s).all()
                or not np.isfinite(self.xy).all() or np.any(np.diff(self.s)<=0) or not self.pitch>0):
            raise ValueError('Expected fixed IDs and ordered original surface stations')
        self.core = (self.station >= 0) & (self.station < len(self.s)) & (self.layer >= 0) & (self.layer <= 4)

    def _solve(self, ids, pos, target, layer_depth, center, radius, max_gap, agreement):
        use = ids[np.abs(self.s[self.station[ids]]-self.s[center]) <= radius]
        if len(use) < 16:
            return None
        addresses, gaps, errors = [], [], []
        for phase in (0,1):
            train = use[self.station[use]%2 == phase]
            test = use[(self.station[use]%2 != phase) & (self.layer[use] <= 1)]
            if (len(train) < 8 or len(np.unique(self.station[train]))<3 or len(np.unique(self.layer[train]))<2
                    or not np.any(self.layer[train] <= 1) or len(np.unique(self.station[test]))<2):
                return None
            weights = np.exp(-np.sum((pos[train]-target)**2,axis=1)/(2*24.**2))
            model = fit_local(self.ref[train],pos[train],weights,self.xy[center],self.axes)
            if not model['valid'] or model['rms'] > 1.5:
                return None
            F = model['F']; at = model['xy']; origin = self.xy[center]
            predicted = at+(self.ref[test]-origin)@F.T
            error = np.quantile(np.linalg.norm(predicted-pos[test],axis=1),.90)
            if error > 1.5:
                return None
            a,b = self.station[train].min(),self.station[train].max()
            curve = at+(self.xy[a:b+1]+layer_depth*self.axes[:,1]-origin)@F.T
            ds = np.diff(self.s[a:b+1]); delta = np.diff(curve,axis=0)
            den = np.einsum('ij,ij->i',delta,delta)
            with np.errstate(invalid='ignore',divide='ignore'):
                frac=np.sum((target-curve[:-1])*delta,axis=1)/den
            dist=np.linalg.norm(curve[:-1]+frac[:,None]*delta-target,axis=1)
            possible=(frac>=0)&(frac<=1)&(den>=1.)&(ds<=1.05*self.pitch)&(dist<=max_gap)
            if not possible.any():
                return None
            roots=self.s[a:b]+frac*ds
            if np.ptp(roots[possible])>agreement:
                return None
            best=int(np.argmin(np.where(possible,dist,np.inf))); root=roots[best]
            shallow=self.s[self.station[train[self.layer[train]<=1]]]
            # Donors on either side bound the tangential coordinate. Limit the
            # nearest shallow support on each side to two and a half pitches.
            if not (np.any((root-shallow>=0)&(root-shallow<=2.5*self.pitch)) and
                    np.any((shallow-root>=0)&(shallow-root<=2.5*self.pitch))):
                return None
            addresses.append(float(root));gaps.append(float(dist[best]));errors.append(float(error))
        if np.ptp(addresses)>agreement:
            return None
        return float(np.mean(addresses)),float(np.ptp(addresses)),max(gaps),max(errors)

    def _leave_column_out(self,ids,pos,target,depth,center,radius,max_gap,agreement):
        use=ids[np.abs(self.s[self.station[ids]]-self.s[center])<=radius]
        cols=self.station[use];shallow=self.layer[use]<=1
        if len(use)<10 or len(np.unique(cols))<4 or len(np.unique(cols[shallow]))<3:
            return None
        origin=self.xy[center];a,b=cols.min(),cols.max()
        path=self.xy[a:b+1]+depth*self.axes[:,1];s=self.s[a:b+1];ds=np.diff(s)
        def fit(keep):
            sub=use[keep]
            if len(sub)<7 or len(np.unique(self.layer[sub]))<2:return None
            weights=np.exp(-np.sum((pos[sub]-target)**2,axis=1)/(2*24.**2))
            model=fit_local(self.ref[sub],pos[sub],weights,origin,self.axes)
            if not model['valid'] or model['rms']>1.5:return None
            F,at=model['F'],model['xy'];curve=at+(path-origin)@F.T;delta=np.diff(curve,axis=0);den=np.sum(delta*delta,axis=1)
            with np.errstate(invalid='ignore',divide='ignore'):
                frac=np.sum((target-curve[:-1])*delta,axis=1)/den
            roots=s[:-1]+frac*ds;gaps=np.linalg.norm(curve[:-1]+frac[:,None]*delta-target,axis=1)
            good=(den>=1.)&(frac>=0)&(frac<=1)&(ds<=1.05*self.pitch)&(gaps<=max_gap)
            if not good.any() or np.ptp(roots[good])>agreement:return None
            k=np.argmin(np.where(good,gaps,np.inf))
            return float(roots[k]),float(gaps[k]),F,at
        base=fit(np.ones(len(use),bool))
        if base is None:return None
        root=base[0];close=np.unique(cols[shallow & (np.abs(self.s[cols]-root)<=2.5*self.pitch)])
        if len(close)<3 or not (self.s[close].min()<=root<=self.s[close].max()):return None
        roots=[root];gaps=[base[1]];errors=[]
        for col in close:
            withheld=cols==col;redo=fit(~withheld)
            if redo is None:return None
            fs,dist,F,at=redo;test=use[withheld & shallow]
            miss=np.linalg.norm(at+(self.ref[test]-origin)@F.T-pos[test],axis=1)
            if miss.max()>1.5:return None
            roots.append(fs);gaps.append(dist);errors.extend(miss)
        if np.ptp(roots)>agreement:return None
        return root,float(np.ptp(roots)),max(gaps),float(np.quantile(errors,.90))

    def address(self, positions, valid, target, *, visible, layer_depth=0., exclude_station=None,
                max_gap=2., agreement=2., validate_by='split'):
        """Use valid same-branch donors; a withheld station is removed at every depth."""
        if validate_by not in ('split','withhold_station'):raise ValueError('Unknown material validation method')
        solve=self._solve if validate_by=='split' else self._leave_column_out
        pos=np.asarray(positions,float);target=np.asarray(target,float)
        if not visible or not np.isfinite(target).all():
            return None
        use=self.core & np.asarray(valid,bool) & (np.linalg.norm(pos-target,axis=1)<=43.)
        if exclude_station is not None:
            use &= self.station != exclude_station
        ids=np.flatnonzero(use)
        shallow=ids[self.layer[ids]<=1]
        if not len(shallow):
            return None
        # Search every locally plausible station neighborhood. Incompatible
        # roots, including those on a folded profile, invalidate the estimate.
        centers=np.unique(self.station[shallow[np.linalg.norm(pos[shallow]-target,axis=1)<=15.]])
        if np.any(np.diff(self.s[centers])>4.1*self.pitch):return None
        fits=[]
        for center in centers:
            res=solve(ids,pos,target,layer_depth,center,4.1*self.pitch,max_gap,agreement)
            if res is not None:
                fits.append(res)
        if not fits or np.ptp([v[0] for v in fits])>agreement:
            return None
        return min(fits,key=lambda v:(v[3],v[2]))
