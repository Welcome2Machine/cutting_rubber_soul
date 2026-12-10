// Optional near-contact model for the native-frame rapid_dic registration engine.
// Input samples and thresholds are inherited from the frozen translation kernel.
// q + (I + H) u maps a template offset u into the second exposure.
struct LocalWarp {
    Point q;
    float a, b, c, d;
};

__device__ bool affine_step(float h[6][6], float rhs[6]) {
    // Cholesky on similarly scaled parameters (translation and edge displacement).
    float diag=0;
    for(int i=0;i<6;++i) diag=fmaxf(diag,h[i][i]);
    if(diag<=0) return false;
    for(int i=0;i<6;++i) {
        for(int j=0;j<=i;++j) {
            float s=h[i][j];
            for(int k=0;k<j;++k) s-=h[i][k]*h[j][k];
            if(i==j) {
                if(!(s>1e-5f*diag)) return false;
                h[i][j]=sqrtf(s);
            } else h[i][j]=s/h[j][j];
        }
    }
    for(int i=0;i<6;++i) {
        for(int k=0;k<i;++k) rhs[i]-=h[i][k]*rhs[k];
        rhs[i]/=h[i][i];
    }
    for(int i=5;i>=0;--i) {
        for(int k=i+1;k<6;++k) rhs[i]-=h[k][i]*rhs[k];
        rhs[i]/=h[i][i];
    }
    return true;
}

__device__ Fit affine_align(Field ref,Field target,Point p,Point initial,int radius,LocalWarp& w) {
    w={initial,1,0,0,1};
    if(!center(ref,p)||!center(target,initial)) return Fit{initial,-1,false};
    for(int it=0;it<=6;++it) {
        float h[6][6]={}, sg[6]={}, gr[6]={}, gt[6]={};
        float sr=0,st=0,rr=0,tt=0,rt=0;
        int n=0;
        for(int v=-radius;v<=radius;v+=3) for(int u=-radius;u<=radius;u+=3) {
            float x=p.x+u,y=p.y+v,X=w.q.x+w.a*u+w.b*v,Y=w.q.y+w.c*u+w.d*v;
            if(!patch_pixel(ref,x,y)||!patch_pixel(target,X,Y)) continue;
            // A saturated/steel/grid pixel may not enter the affine image gradient.
            if(!patch_pixel(target,X+1,Y)||!patch_pixel(target,X-1,Y)||
               !patch_pixel(target,X,Y+1)||!patch_pixel(target,X,Y-1)) continue;
            float r=bilinear(ref,x,y),t=bilinear(target,X,Y);
            float gx=.5f*(bilinear(target,X+1,Y)-bilinear(target,X-1,Y));
            float gy=.5f*(bilinear(target,X,Y+1)-bilinear(target,X,Y-1));
            float g[6]={gx,gy,gx*u/radius,gx*v/radius,gy*u/radius,gy*v/radius};
            ++n;sr+=r;st+=t;rr+=r*r;tt+=t*t;rt+=r*t;
            for(int i=0;i<6;++i) {
                sg[i]+=g[i];gr[i]+=g[i]*r;gt[i]+=g[i]*t;
                for(int j=0;j<=i;++j) h[i][j]+=g[i]*g[j];
            }
        }
        if(n<(radius==9?18:41)) return Fit{w.q,-1,false};
        float inv=1.f/n, vr=rr-sr*sr*inv, vt=tt-st*st*inv;
        if(vr<12.25f*n||vt<12.25f*n) return Fit{w.q,-1,false};
        float gain=sqrtf(vt/vr),cc=(rt-sr*st*inv)*rsqrtf(vr*vt);
        float rhs[6];
        for(int i=0;i<6;++i) {
            rhs[i]=gain*(gr[i]-sg[i]*sr*inv)-(gt[i]-sg[i]*st*inv);
            for(int j=0;j<=i;++j) h[i][j]-=sg[i]*sg[j]*inv;
        }
        if(!affine_step(h,rhs)) return Fit{w.q,-1,false};
        float edge=0;
        for(int i=0;i<6;++i) edge=fmaxf(edge,fabsf(rhs[i]));
        if(it==6||edge<.05f)
            return Fit{w.q,cc,cc>=.82f&&center(target,w.q)&&distance2(w.q,initial)<=9};
        if(!(edge<3.f)) return Fit{w.q,-1,false};
        float step=fminf(1.f,1.2f/fmaxf(edge,1e-6f));
        w.q.x+=step*rhs[0];w.q.y+=step*rhs[1];
        w.a+=step*rhs[2]/radius;w.b+=step*rhs[3]/radius;
        w.c+=step*rhs[4]/radius;w.d+=step*rhs[5]/radius;
        float det=w.a*w.d-w.b*w.c;
        if(!center(target,w.q)||det<.5f||det>2.f) return Fit{w.q,-1,false};
    }
    return Fit{w.q,-1,false};
}

__device__ Fit near_checked(Field a,Field b,Point p,Point guess,int radius=9) {
    int point=(blockIdx.x*blockDim.x+threadIdx.x)%near_cohort_length;
    if(!near_cohort[point]) return checked(a,b,p,guess,radius);
    LocalWarp forward,back;
    Fit f=affine_align(a,b,p,guess,radius,forward);
    if(!f.ok) return f;
    Fit r=affine_align(b,a,f.p,p,radius,back);
    float e00=back.a*forward.a+back.b*forward.c-1, e01=back.a*forward.b+back.b*forward.d;
    float e10=back.c*forward.a+back.d*forward.c, e11=back.c*forward.b+back.d*forward.d-1;
    float edge2=fmaxf(e00*e00+e10*e10,e01*e01+e11*e11)*radius*radius;
    f.ok=r.ok&&distance2(r.p,p)<=.36f&&edge2<=1.f;
    f.score=fminf(f.score,r.score);
    return f;
}
