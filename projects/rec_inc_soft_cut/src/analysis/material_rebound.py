"""Image evidence for the first downward-to-upward turn of visible rubber, in camera pixels.

The two-patch rule uses the full-field November protocol. Image y increases
downward. Peak and subsequent confirmation are separate source exposures.
"""
import cv2
import numpy as np
from scipy.ndimage import median_filter


def rubber_interior(labels, overlay):
    rubber = cv2.erode((labels == 1).astype('uint8'), np.ones((9,9),np.uint8))
    rubber[overlay] = 0
    return rubber


def _seeds(gray, mask):
    chunks = []
    h,w = gray.shape
    for y in range(0,h,48):
        for x in range(0,w,48):
            tile = np.s_[y:y+48,x:x+48]
            if min(gray[tile].shape) < 6 or mask[tile].sum() < 40:
                continue
            p = cv2.goodFeaturesToTrack(gray[tile],12,.018,6,mask=mask[tile],blockSize=5)
            if p is not None:
                chunks.append(p + np.float32([x,y]))
    return np.concatenate(chunks) if chunks else np.empty((0,1,2),'f')


def _track(before, after, points, mask, *, native=False):
    size,levels = (13,1) if native else (15,2)
    options = dict(winSize=(size,size),maxLevel=levels)
    next_xy,st,err = cv2.calcOpticalFlowPyrLK(before,after,points,None,**options)
    back,st2,_ = cv2.calcOpticalFlowPyrLK(after,before,next_xy,None,**options)
    h,w = after.shape
    xy = np.rint(next_xy[:,0]).astype(int)
    in_bounds = (xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    valid = (st[:,0]>0)&(st2[:,0]>0)&(err[:,0]<13)&(np.linalg.norm(points[:,0]-back[:,0],axis=1)<.55)
    valid &= in_bounds & (mask[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1)]>0)
    return next_xy,valid


def _coarse_hits(positions, alive, first):
    trajectory = np.stack(positions); valid = np.stack(alive)
    for k in range(3,min(15,len(trajectory)-2)):
        for lag in (2,4,7,12):
            if k+lag>=len(trajectory):
                continue
            ids = np.flatnonzero(valid[k+lag])
            if len(ids)<8:
                continue
            p = trajectory[k,ids]
            dy = p[:,1]-trajectory[k+lag,ids,1]
            # A passing tile needs at least 4 points above the median-amplitude threshold.
            if np.count_nonzero(dy>=.75)<4:
                continue
            for shift in (0,32):
                cell = np.floor((p+shift)/64).astype(int)
                key = cell[:,1]*128+cell[:,0]
                for code in np.unique(key[dy>=.75]):
                    take = key==code
                    count = np.count_nonzero(take)
                    if count<8 or np.count_nonzero(dy[take]>.3)<.7*count:
                        continue
                    up = float(np.median(dy[take]))
                    if up>=.75:
                        x,y = cell[np.flatnonzero(take)[0]]*64-shift
                        yield (first+4*k,first+4*(k+lag),int(x),int(y),count,up)


def scan_field(gray, mask_at, start, stop):
    """Scan the complete field every four exposures, including a precontact control."""
    previous = None
    cohorts = []
    hits = []
    last = start+4*((stop-start)//4)
    for frame in range(start,last+1,4):
        image = gray[frame]
        mask = mask_at(frame)
        if cohorts:
            points = np.concatenate([g['p'] for g in cohorts])
            xy,ok = _track(previous,image,points,mask)
            index = 0
            for group in cohorts:
                sl = slice(index,index+len(group['p'])); index = sl.stop
                group['p'] = xy[sl].copy()
                group['xy'].append(xy[sl,0].copy())
                group['valid'].append(group['valid'][-1]&ok[sl])
        if (frame-start)%48==0:
            p = _seeds(image,mask)
            if len(p):
                cohorts.append(dict(p=p,xy=[p[:,0].copy()],valid=[np.ones(len(p),bool)],first=frame))
        active = []
        for group in cohorts:
            if frame-group['first']>=120 or frame==last:
                hits.extend(_coarse_hits(group['xy'],group['valid'],group['first']))
            else:
                active.append(group)
        cohorts = active
        previous = image
    return hits


def turning_points(frames, positions, reference=0, *, marker='motion'):
    """Locate coherent upward motion, or the legacy compressive-peak reference."""
    if marker not in ('motion', 'peak'):
        raise ValueError('Expected motion or peak')
    frames = np.asarray(frames)
    if len(frames)<16 or np.any(np.diff(frames)!=1) or positions.shape[1]<8:
        return []
    relative = positions[:,:,1]-positions[reference,:,1]
    center = median_filter(np.median(relative,axis=1),3,mode='nearest')
    result = []
    for j in range(12,len(frames)-3):
        if center[j]<max(center[j-2:j+3])-.008:
            continue
        h = j+int(np.argmin(center[j:]))
        delta = positions[j,:,1]-positions[h,:,1]
        rise = center[j]-np.median(center[j-12:j-9])
        amplitude = float(np.median(delta))
        fraction = float(np.mean(delta>=.3))
        if (h-j>=3 and rise>=.25 and amplitude>=.75 and fraction>=.7
                and np.count_nonzero(center[j+1:h+1]<center[j]-.25)>=3):
            mark = j
            persistence = h
            if marker == 'motion':
                # A flat compressive plateau can precede the actual image change.
                # Require a resolvable upward displacement and persistence across 40 ms at 200 Hz.
                upward = positions[j, :, 1] - positions[j:, :, 1]
                moved = (np.median(upward, axis=1) >= .25) & (np.mean(upward >= .10, axis=1) >= .7)
                if len(moved) < 9:
                    continue
                onset = np.flatnonzero(moved[:-8] & moved[1:-7] & moved[2:-6] & moved[8:])
                if not len(onset) or j + onset[0] > h:
                    continue
                mark = j + onset[0]
                persistence = mark + 8
            result.append(dict(frame=int(frames[mark]),compression_peak_frame=int(frames[j]),
                               trough=int(frames[h]),persistence_frame=int(frames[persistence]),points=positions.shape[1],
                               amplitude_px=amplitude,prior_down_px=float(rise),up_fraction=fraction))
    return result


def _correlations(image, other, p, q):
    def texture(im,point):
        patch = cv2.getRectSubPix(im,(11,11),tuple(map(float,point))).astype('f')
        patch -= patch.mean()
        return patch.ravel()/max(np.linalg.norm(patch),1e-8)
    return np.array([texture(image,a)@texture(other,b) for a,b in zip(p,q)])


def verify_tile(gray, mask_at, start, end, box, *, marker='motion'):
    """Reseed on native images; keep the same material points throughout the test."""
    extra = 8 if marker == 'motion' else 0
    first,last = start-18,end+4+extra
    if first<0 or last>=len(gray):
        return None
    h,w = gray.shape[1:]
    bx,by = box
    left,right = max(0,bx-24),min(w,bx+88)
    top,bottom = max(0,by-24),min(h,by+88)
    crop = np.s_[top:bottom,left:right]
    images = [gray[f][crop] for f in range(first,last+1)]
    masks = [mask_at(f)[crop] for f in range(first,last+1)]
    k = start-first
    seed_mask = np.zeros_like(masks[k])
    region = np.s_[max(0,by-top):min(bottom-top,by+64-top),max(0,bx-left):min(right-left,bx+64-left)]
    seed_mask[region] = masks[k][region]
    points = cv2.goodFeaturesToTrack(images[k],72,.016,5,mask=seed_mask,blockSize=5)
    if points is None or len(points)<8:
        return None
    xy = np.empty((len(images),len(points),2),'f'); xy[k] = points[:,0]
    alive = np.ones(len(points),bool)
    for step,limit in [(-1,-1),(1,len(images))]:
        p = points
        for j in range(k+step,limit,step):
            p,ok = _track(images[j-step],images[j],p,masks[j],native=True)
            alive &= ok
            if alive.sum()<8:
                return None
            xy[j] = p[:,0]
    for j in (k-12,end-first):
        ids = np.flatnonzero(alive)
        alive[ids] &= _correlations(images[k],images[j],xy[k,ids],xy[j,ids])>=.85
    if alive.sum()<8 or np.min(np.ptp(xy[k,alive],axis=0))<10:
        return None
    frames = np.arange(start-16,end+3+extra)
    seen = xy[frames-first][:,alive]+np.float32([left,top])
    events = turning_points(frames,seen,reference=16,marker=marker)
    if not events:
        return None
    return events,frames,seen


def independent_pairs(events, min_frame, max_frame, *, threshold=.75):
    """Yield pairs in onset order; two overlapping views cannot confirm each other."""
    accepted = sorted((v for v in events if min_frame<=v['frame'] and max(v['trough'],v.get('persistence_frame',v['trough']))<=max_frame
                       and v['amplitude_px']>=threshold),key=lambda v:(v['frame'],-v['amplitude_px']))
    for i,a in enumerate(accepted):
        for b in accepted[i+1:]:
            if b['frame']-a['frame']>6:
                break
            if abs(b['x']-a['x'])>=64 or abs(b['y']-a['y'])>=64:
                yield a,b
