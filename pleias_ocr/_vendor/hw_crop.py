# Baseline-guided handwriting line cropping helper.
import math
import numpy as np
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
H128 = 128
TH = 0.3

def smooth(v,s):
    s=max(1.0,s); r=int(3*s); k=np.exp(-0.5*(np.arange(-r,r+1)/s)**2); k/=k.sum()
    return np.convolve(np.pad(v,r,mode="edge"),k,mode="valid")

def peaks(v,mind,thr):
    idx=[i for i in range(1,len(v)-1) if v[i]>=v[i-1] and v[i]>v[i+1] and v[i]>thr]
    idx.sort(key=lambda i:-v[i]); keep=[]
    for i in idx:
        if all(abs(i-j)>=mind for j in keep): keep.append(i)
    return sorted(keep)

def pitch(prof):
    p=prof-prof.mean(); n=len(p)
    if n<100 or p.std()==0: return None
    ac=np.correlate(p,p,"full")[n-1:]; ac/=ac[0]
    lo,hi=15,min(400,n//3)
    if hi<=lo: return None
    seg=ac[lo:hi]; i=int(np.argmax(seg))+lo
    # first clear local max
    for j in range(lo+1,hi-1):
        if ac[j]>ac[j-1] and ac[j]>=ac[j+1] and ac[j]>0.15: return j
    return i if ac[i]>0.1 else None

def columns(M):
    H,W=M.shape; v=M.mean(0); vs=smooth(v,W/120)
    xs=np.where(vs>0.01)[0]
    if len(xs)==0: return []
    x0,x1=xs[0],xs[-1]
    a,b=int(x0+0.3*(x1-x0)),int(x0+0.7*(x1-x0))
    if b-a>10:
        g=a+int(np.argmin(vs[a:b])); med=np.median(vs[x0:x1+1][vs[x0:x1+1]>0.01])
        left=v[x0:g].sum(); right=v[g:x1+1].sum(); tot=left+right
        if vs[g]<0.12*med and left>0.2*tot and right>0.2*tot:
            return [(x0,g),(g,x1+1)]
    return [(x0,x1+1)]

def lines_in_col(M,x0,x1):
    sub=M[:,x0:x1]; H,W=sub.shape
    p=pitch(smooth(sub.mean(1),2))
    if not p: return [],None
    nst=max(1,int(round(W/max(4*p,150)))); sw=W/nst
    stripes=[]
    for k in range(nst):
        a,b=int(k*sw),int((k+1)*sw); prof=smooth(sub[:,a:b].mean(1),p/6)
        mx=prof.max()
        stripes.append(((a+b)/2, peaks(prof,0.6*p,max(0.02,0.2*mx)) if mx>0.01 else []))
    L=[]  # each: list of (x,y)
    for xc,pk in stripes:
        used=set(); cands=[]
        for li,l in enumerate(L):
            (xl,yl)=l[-1]
            if xc-xl>2.5*sw+1: continue
            slope=(l[-1][1]-l[-2][1])/(l[-1][0]-l[-2][0]) if len(l)>1 else 0.0
            yp=yl+slope*(xc-xl)
            for y in pk: cands.append((abs(y-yp),li,y))
        cands.sort(); taken=set()
        for d,li,y in cands:
            if d<0.4*p and li not in used and y not in taken: L[li].append((xc,y)); used.add(li); taken.add(y)
        for y in pk:
            if y not in taken: L.append([(xc,y)])
    out=[]
    for l in L:
        xsl=np.array([q[0] for q in l]); ysl=np.array([q[1] for q in l],float)
        # x extent from ink in band
        xa=max(0,int(xsl.min()-sw/2)); xb=min(W,int(xsl.max()+sw/2))
        xx=np.arange(xa,xb); yy=np.interp(xx,xsl,ysl)
        ink=np.array([sub[max(0,int(y-0.3*p)):int(y+0.3*p)+1,x].mean() for x,y in zip(xx[::4],yy[::4])])
        on=np.where(ink>0.05)[0]
        if len(on)==0: continue
        xa2=xa+on[0]*4; xb2=xa+on[-1]*4+4
        if xb2-xa2<0.5*p: continue
        out.append({"xs":(xsl+x0).tolist(),"ys":ysl.tolist(),"x0":xa2+x0,"x1":xb2+x0,"ym":float(ysl.mean())})
    out.sort(key=lambda d:d["ym"])
    return out,p

def detect(P):
    M=(P>TH*255).astype(np.float32)
    res=[]
    for (a,b) in columns(M):
        ls,p=lines_in_col(M,a,b)
        for l in ls: l["p"]=p; l["col"]=(a,b)
        res+=ls
    return res

def crop_line(G,d,sc,Dsorted):
    # native coordinates
    p=d["p"]/sc; xs=np.array(d["xs"])/sc; ys=np.array(d["ys"])/sc
    x0=int(d["x0"]/sc); x1=int(math.ceil(d["x1"]/sc))
    up=0.6*p; dn=0.55*p
    ca,cb=d["col"][0]/sc,d["col"][1]/sc
    xx=np.linspace(max(ca,x0-0.5*p),min(cb,x1+0.5*p),24); yy=np.interp(xx,xs,ys)
    poly=[(x,y-up) for x,y in zip(xx,yy)]+[(x,y+dn) for x,y in zip(xx[::-1],yy[::-1])]
    Y0=max(0,int(min(q[1] for q in poly))); Y1=min(G.height,int(max(q[1] for q in poly))+1)
    ca,cb=d["col"][0]/sc,d["col"][1]/sc
    X0=max(0,int(max(ca,x0-0.5*p))); X1=min(G.width,int(min(cb,x1+0.5*p)))
    if X1-X0<4 or Y1-Y0<4: return None
    c=G.crop((X0,Y0,X1,Y1)); mk=Image.new("L",c.size,0)
    ImageDraw.Draw(mk).polygon([(x-X0,y-Y0) for x,y in poly],fill=255)
    a=np.asarray(c); mm=np.asarray(mk)>0
    paper=int(np.median(a[~mm])) if (~mm).sum()>50 else int(np.percentile(a,80))
    a=np.where(mm,a,paper).astype(np.uint8)
    return Image.fromarray(a)
