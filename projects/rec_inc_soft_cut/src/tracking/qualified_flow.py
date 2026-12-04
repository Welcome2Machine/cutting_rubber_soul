"""Native-pixel, image-gated material coordinates. Invalid output positions are always NaN."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    blade_margin_px: int = 4
    glare_level: int = 246
    fb_limit_px: float = .50
    min_correlation: float = .81
    anchor_interval: int = 6
    max_gap: int = 10
    max_anchor_age: int = 30


OFFSETS = np.stack(np.meshgrid(np.arange(-8,9,2),np.arange(-8,9,2)),axis=-1).reshape(-1,2).astype(np.float32)


def sample(image, coords, interp=cv2.INTER_LINEAR):
    x,y = np.moveaxis(coords.astype(np.float32), -1, 0)
    return cv2.remap(image,x,y,interp,borderMode=cv2.BORDER_CONSTANT)


def centers(mask, points):
    xy = np.rint(points).astype(int)
    ok = (xy[:,0]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]>=0)&(xy[:,1]<mask.shape[0])
    out = np.zeros(len(points),bool)
    out[ok] = mask[xy[ok,1],xy[ok,0]] != 0
    return out


class Image:
    def __init__(self, frame, rubber, blade, cfg):
        self.raw = frame if frame.ndim==2 else cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        k = 2*cfg.blade_margin_px+1
        self.blade_core = blade.astype(np.uint8)
        self.blade = cv2.dilate(self.blade_core,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        self.glare = cv2.dilate(((self.raw>=cfg.glare_level)&rubber).astype(np.uint8),np.ones((3,3),np.uint8))
        self.mask = (rubber & (self.blade==0) & (self.glare==0)).astype(np.uint8)
        # Exclude foreign intensities before LK. Fill the window halo with local rubber intensity.
        weights = cv2.boxFilter(self.mask,cv2.CV_32F,(21,21),normalize=False)
        amounts = cv2.boxFilter(self.raw*self.mask,cv2.CV_32F,(21,21),normalize=False)
        self.flow = np.where(self.mask,self.raw,amounts/np.maximum(weights,1)).astype(np.uint8)
        self.gradient = None

    def derivatives(self):
        if self.gradient is None:
            self.gradient = [cv2.Sobel(self.flow,cv2.CV_32F,dx,dy,ksize=3,scale=.125)
                             for dx,dy in ((1,0),(0,1))]
        return self.gradient


def compare(a,b,p,q):
    ca,cb = p[:,None,:]+OFFSETS,q[:,None,:]+OFFSETS
    va,vb = sample(a.raw,ca).astype(np.float32),sample(b.raw,cb).astype(np.float32)
    w = (sample(a.mask,ca,cv2.INTER_NEAREST)*sample(b.mask,cb,cv2.INTER_NEAREST)).astype(np.float32)
    n = np.maximum(1,w.sum(axis=1))
    va = (va-(w*va).sum(axis=1)[:,None]/n[:,None])*w
    vb = (vb-(w*vb).sum(axis=1)[:,None]/n[:,None])*w
    aa,bb = (va*va).sum(axis=1),(vb*vb).sum(axis=1)
    corr = (va*vb).sum(axis=1)/np.sqrt(np.maximum(aa*bb,1))
    evidence = (n>=.34*len(OFFSETS)) & (np.minimum(aa,bb)>=n*3.5**2)
    return corr,evidence


def match(ref,cur,p,guess,level):
    opts = dict(winSize=(19,19),maxLevel=level,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.012),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=8e-5)
    q,ok,_ = cv2.calcOpticalFlowPyrLK(ref.flow,cur.flow,p,guess.copy(),**opts)
    back,ok2,_ = cv2.calcOpticalFlowPyrLK(cur.flow,ref.flow,q,p.copy(),**opts)
    fb = np.linalg.norm(back-p,axis=1)
    corr,evidence = compare(ref,cur,p,q)
    usable = ok.ravel().astype(bool)&ok2.ravel().astype(bool)&evidence & ~centers(cur.blade|cur.glare,q)
    return q,fb,corr,usable


def affine_fit(ref,cur,p,q,linear):
    """Translation and four local shape derivatives, with masked photometric gain and bias."""
    source_xy = p[:,None,:]+OFFSETS
    reference = sample(ref.raw,source_xy).astype(np.float32)
    source_ok = sample(ref.mask,source_xy,cv2.INTER_NEAREST)
    center, a = q.copy(), linear.copy()
    eye = np.eye(6,dtype=np.float32)[None,:,:]
    for _ in range(5):
        xy = center[:,None,:] + OFFSETS[None,:,:] @ a.transpose(0,2,1)
        w = (source_ok * sample(cur.mask,xy,cv2.INTER_NEAREST)).astype(np.float32)
        n = np.maximum(w.sum(axis=1,keepdims=True),1)
        intensity = sample(cur.raw,xy).astype(np.float32)
        v0 = (reference-(w*reference).sum(axis=1,keepdims=True)/n)*w
        v1 = (intensity-(w*intensity).sum(axis=1,keepdims=True)/n)*w
        aa,bb = np.sum(v0*v0,axis=1),np.sum(v1*v1,axis=1)
        gain = np.clip(np.sqrt(aa/np.maximum(bb,1)),.5,2)[:,None]
        residual = v0-gain*v1
        gx,gy = (sample(grad,xy)*gain for grad in cur.derivatives())
        dx,dy = OFFSETS.T/8
        j = np.stack((gx,gy,gx*dx,gx*dy,gy*dx,gy*dy),axis=-1)
        j -= (j*w[:,:,None]).sum(axis=1,keepdims=True)/n[:,:,None]
        wt = w / np.maximum(1.,np.abs(residual)/10)
        jt = (j*wt[:,:,None]).transpose(0,2,1)
        h = jt@j
        delta = np.linalg.solve(h+eye*(1+.004*np.trace(h,axis1=1,axis2=2))[:,None,None],
                                jt@residual[:,:,None])[:,:,0]
        center += np.clip(delta[:,:2],-.8,.8)
        a += np.clip(delta[:,2:].reshape(-1,2,2),-.75,.75)/8
        if np.max(np.abs(delta)) < .03:
            break
    xy = center[:,None,:]+OFFSETS[None,:,:]@a.transpose(0,2,1)
    w = source_ok*sample(cur.mask,xy,cv2.INTER_NEAREST)
    n = np.maximum(1,w.sum(axis=1,keepdims=True))
    obs = sample(cur.raw,xy).astype(np.float32)
    v0 = (reference-(reference*w).sum(axis=1,keepdims=True)/n)*w
    v1 = (obs-(obs*w).sum(axis=1,keepdims=True)/n)*w
    aa,bb = (v0*v0).sum(axis=1),(v1*v1).sum(axis=1)
    score = (v0*v1).sum(axis=1)/np.maximum(1,np.sqrt(aa*bb))
    ok = (n[:,0]>=.34*len(OFFSETS)) & (np.minimum(aa,bb)>=n[:,0]*3.5**2)
    ok &= (np.linalg.det(a)>.55)&(np.linalg.det(a)<1.8)&(np.linalg.norm(a-np.eye(2),axis=(1,2))<1.)
    return center,a,score,ok


class QualifiedFlow:
    def __init__(self,frame,material,points,blade,config=None):
        self.cfg = config or QualityConfig()
        self.first = self.prev = self.key = Image(frame,material,blade,self.cfg)
        self.seed = np.ascontiguousarray(points,dtype=np.float32)
        self.last = self.seed.copy()
        self.velocity = np.zeros_like(self.last)
        _, evidence = compare(self.first,self.first,self.last,self.last)
        self.initial_valid = evidence & ~centers(self.first.blade|self.first.glare,self.last)
        self.keypos = self.seed.copy()
        self.linear = np.repeat(np.eye(2,dtype=np.float32)[None,:,:],len(self.seed),axis=0)
        self.keyvalid = self.initial_valid.copy()
        self.gap = np.where(self.initial_valid,0,self.cfg.max_gap+1)
        self.age = np.zeros(len(points),np.int32)
        self.i = 0

    def step(self,frame,material,blade):
        c = self.cfg
        self.i += 1
        cur = Image(frame,material,blade,c)
        guess = np.ascontiguousarray(self.last + self.velocity*np.minimum(self.gap+1,3)[:,None],dtype=np.float32)
        pos = guess.copy()
        fb = np.full(len(pos),np.nan,np.float32)
        corr = np.full_like(fb,np.nan)
        valid = np.zeros(len(pos),bool)
        live = np.flatnonzero((self.gap==0)&self.initial_valid)
        if len(live):
            q,b,r,ok = match(self.prev,cur,self.last[live],guess[live],2)
            fb[live],corr[live] = b,r
            accept = ok & (b<=c.fb_limit_px)&(r>=c.min_correlation)&(np.linalg.norm(q-self.last[live],axis=1)<=9)
            j = live[accept]
            pos[j],valid[j] = q[accept],True

        # Refresh only from measured correspondences. A gap needs the immutable reference.
        due = self.i%c.anchor_interval==0
        ids = np.flatnonzero(self.initial_valid & (self.gap<=c.max_gap) &
                             (due | ((self.gap==0)&~valid)))
        self.age += 1
        if len(ids):
            q,a,r,ok = affine_fit(self.first,cur,self.seed[ids],pos[ids],self.linear[ids])
            inverse = np.repeat(np.eye(2,dtype=np.float32)[None,:,:],len(ids),axis=0)
            inverse[ok] = np.linalg.inv(a[ok])
            back,_,rs,reverse = affine_fit(cur,self.first,q,self.seed[ids],inverse)
            b = np.linalg.norm(back-self.seed[ids],axis=1)
            ok &= reverse & (rs>=.85)
            delta = np.linalg.norm(q-pos[ids],axis=1)
            ok &= (b<=c.fb_limit_px)&(r>=np.where(self.gap[ids]>0,.92,.86))
            ok &= delta <= np.where(self.gap[ids]>0,3.0,2.0)
            accepted = ids[ok]
            self.linear[accepted] = a[ok]
            pos[accepted],fb[accepted],corr[accepted],valid[accepted],self.age[accepted] = q[ok],b[ok],r[ok],True,0
            remaining = ids[~ok & (self.gap[ids]==0) & self.keyvalid[ids] & (self.key is not self.first)]
            if len(remaining):
                q,b,r,ok = match(self.key,cur,self.keypos[remaining],pos[remaining],1)
                ok &= (b<=c.fb_limit_px)&(r>=.87)&(np.linalg.norm(q-pos[remaining],axis=1)<=1.6)
                j = remaining[ok]
                pos[j],fb[j],corr[j],valid[j],self.age[j] = q[ok],b[ok],r[ok],True,0
        valid &= self.age<=c.max_anchor_age
        # An opaque/saturated predicted footprint cannot cross into a new material identity.
        opaque = centers(cur.blade,pos) | centers(cur.blade,guess)
        glare = centers(cur.glare,pos) | centers(cur.glare,guess)
        valid &= ~(opaque|glare)
        hidden = centers(cur.blade_core,guess) & (self.gap<=2) & self.initial_valid
        status = np.where(hidden,2,np.where((self.gap>c.max_gap)|~self.initial_valid,0,3)).astype(np.uint8)
        status[valid] = 1
        self.velocity[valid] = np.clip((pos[valid]-self.last[valid])/(self.gap[valid,None]+1),-3,3)
        self.last[valid] = pos[valid]
        self.gap = np.where(valid,0,self.gap+1)
        if self.i%18==0:
            self.key,self.keypos,self.keyvalid = cur,self.last.copy(),valid & (self.age<c.anchor_interval)
        self.prev = cur
        pos[~valid] = np.nan
        return dict(positions=pos,status=status,fb=fb,correlation=corr)
