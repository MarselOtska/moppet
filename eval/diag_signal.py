"""Diagnostic: does a photometric feature have its minimum at the true surface? (GT subject, GT cameras; dense z-buffer visibility.)"""
import sys,json,numpy as np,cv2,torch,trimesh
s=int(sys.argv[1]) if len(sys.argv)>1 else 2001
gt=np.load(f'eval/synthetic_gt/gt_{s}/gt_head.npz');g=json.load(open(f'eval/synthetic_gt/gt_{s}/cameras_gt.json'))
names=['03-01-front-head','03-02-45-degree-head','03-03-profile-head'];dev='cuda';H=W=2048
cam={n:[torch.tensor(np.array(g[n][k]),dtype=torch.float32,device=dev) for k in('K','R','t')] for n in names}
imgs={n:cv2.imread(f'eval/synthetic_gt/gt_{s}/refs/{n}.png') for n in names}
m=trimesh.Trimesh(gt['verts'],gt['faces'],process=False);P,fi=trimesh.sample.sample_surface(m,8_000_000,seed=1)
face=(P[:,2]>1.50)&(P[:,2]<1.72)&(P[:,1]<np.median(gt['verts'][gt['verts'][:,2]>1.5][:,1])-0.01)
P=torch.tensor(P,dtype=torch.float32,device=dev);Nn=torch.tensor(m.face_normals[fi],dtype=torch.float32,device=dev);face=torch.tensor(face,device=dev)
def project(X,n):
    K,R,t=cam[n];pc=X@R.T+t;z=pc[:,2];return (pc@K.T)[:,:2]/z[:,None],z
vis={}
for n in names:
    uv,z=project(P,n);x=uv[:,0].long().clamp(0,W-1);y=uv[:,1].long().clamp(0,H-1)
    buf=torch.full((H*W,),float('inf'),device=dev);buf.scatter_reduce_(0,y*W+x,z,reduce='amin')
    cp=-cam[n][1].T@cam[n][2];cos=(Nn*torch.nn.functional.normalize(cp-P,dim=-1)).sum(-1)
    vis[n]=(z<=buf[y*W+x]+0.0008)&(cos>0.5)&(uv[:,0]>60)&(uv[:,0]<W-60)&(uv[:,1]>60)&(uv[:,1]<H-60)
def feat(img,kind):
    gr=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    if kind=='gray_s2':f=cv2.GaussianBlur(gr,(0,0),2)
    elif kind=='gray_s6':f=cv2.GaussianBlur(gr,(0,0),6)
    elif kind=='bp_1.5_4':f=cv2.GaussianBlur(gr,(0,0),1.5)-cv2.GaussianBlur(gr,(0,0),4)
    elif kind=='bp_3_8':f=cv2.GaussianBlur(gr,(0,0),3)-cv2.GaussianBlur(gr,(0,0),8)
    elif kind=='grad_s2':
        b=cv2.GaussianBlur(gr,(0,0),2);f=np.sqrt(cv2.Sobel(b,cv2.CV_32F,1,0)**2+cv2.Sobel(b,cv2.CV_32F,0,1)**2)
    return torch.tensor(f[None,None],device=dev)
def sample(F_,uv):
    gg=torch.stack([(uv[:,0]-.5)/(W-1)*2-1,(uv[:,1]-.5)/(H-1)*2-1],-1)[None,None];return torch.nn.functional.grid_sample(F_,gg,align_corners=True)[0,0,0]
for pair in ((0,1),(0,2),(1,2)):
    a,b=names[pair[0]],names[pair[1]];mk=vis[a]&vis[b]&face;print(f'\npair {a[:5]}-{b[:5]}: mutually visible face samples {int(mk.sum())}')
    for kind in ('gray_s2','gray_s6','bp_1.5_4','bp_3_8','grad_s2'):
        Fa,Fb=feat(imgs[a],kind),feat(imgs[b],kind);row=[]
        for d in (-6,-3,-1.5,-0.75,0,0.75,1.5,3,6):
            X=P[mk]+Nn[mk]*d/1000;ua,_=project(X,a);ub,_=project(X,b)
            va,vb=sample(Fa,ua),sample(Fb,ub);va=(va-va.mean())/(va.std()+1e-6);vb=(vb-vb.mean())/(vb.std()+1e-6)
            row.append(round(float((va*vb).mean()),3))
        print(f'  {kind:9s} corr @ normal offsets mm [-6,-3,-1.5,-.75,0,.75,1.5,3,6]: {row}')
