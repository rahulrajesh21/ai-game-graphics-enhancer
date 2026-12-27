# Learns real-photo light from a game's own frames and from repaints of them made by an image model (repaint.sh).
#   python3 training/train.py check 60    learns without the held-back pictures, then shows how it does on them (training/out)
#   python3 training/train.py full 300    learns from all of them and writes weights/enhancer.pt and weights/enhancer.bin
# The repaint moves small things (signs, people), so only light and colour are compared: blurred at several sizes, plus the spread of tones.
import glob,os,time,sys,torch,torch.nn as nn,torch.nn.functional as F,numpy as np
from PIL import Image
HERE=os.path.dirname(os.path.abspath(__file__))+'/'; WEIGHTS=HERE+'../weights/'; OUT=HERE+'out/'; dev='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(3); Z=8
rd=lambda f:torch.from_numpy(np.asarray(Image.open(f).convert('RGB')).copy()).permute(2,0,1)[None].float()/255
save=lambda t,f:Image.fromarray((t[0].clamp(0,1)*255+.5).byte().permute(1,2,0).cpu().numpy()).save(f,quality=94)
class Ours(nn.Module):
    # the first version's network, but the answer grid is twice as fine: the 1/8 features meet the wide view again before the last layer
    def __init__(s):
        super().__init__(); c=lambda i,o,st:nn.Conv2d(i,o,3,st,1); s.c1,s.c2,s.c3,s.c4,s.l1,s.l2=c(3,16,2),c(16,32,2),c(32,48,2),c(48,64,2),c(64,64,1),c(64,64,1)
        s.g1,s.g2=nn.Conv2d(64,64,1),nn.Conv2d(64,64,1); s.m1=nn.Conv2d(48,64,1); s.m2=c(64,48,1); s.head=nn.Conv2d(48,12*Z,1); nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
    def grid(s,x):
        e=F.avg_pool2d(x,x.shape[2]//160)*2-1; e=F.relu(s.c1(e)); e=F.relu(s.c2(e)); k=F.relu(s.c3(e)); w=F.relu(s.c4(k))
        w=F.relu(s.l2(F.relu(s.l1(w)))+s.g2(F.relu(s.g1(w.mean((2,3),True))))); u=F.interpolate(w,scale_factor=2,mode='nearest')
        return s.head(F.relu(s.m2(F.relu(s.m1(k)+u))))
    def use(s,g,x):
        g=F.interpolate(g,x.shape[-2:],mode='bilinear').unflatten(1,(Z,12)); d=(x*x.new_tensor([.3,.59,.11])[None,:,None,None]).sum(1,True).clamp(0,1).sqrt()*(Z-1)
        w=(1-(d-torch.arange(Z,device=x.device)[None,:,None,None]).abs()).clamp(min=0); A=(g*w[:,:,None]).sum(1).unflatten(1,(3,4)); return x+(A[:,:,:3]*x[:,None]).sum(2)+A[:,:,3]
    def forward(s,x): g=s.grid(x); return s.use(g,x),g
def small(f): return F.interpolate(rd(f),(640,832),mode='bilinear',antialias=True)
lum=lambda x:(x*x.new_tensor([.3,.59,.11])[None,:,None,None]).sum(1,True)
def light(o,t):
    # areas: the same light and colour in the same place, from a few people wide to half a street
    l=0
    for k,w in ((16,.6),(32,1.),(80,1.)): a,b=F.avg_pool2d(o,k,k//2),F.avg_pool2d(t,k,k//2); l=l+w*(F.smooth_l1_loss(a,b,beta=.04)/.04*.04)
    return l
def tones(o,t):
    # the spread from black to white in big tiles, for each colour: contrast without asking for the same details
    l=0; n=4; h,w=640//n,832//n; q=torch.linspace(.02,.98,17,device=o.device)
    f=lambda x:x.unfold(2,h,h).unfold(3,w,w).reshape(3,n*n,-1)[...,::7]
    a,b=f(o).sort(-1).values,f(t).sort(-1).values; i=(q*(a.shape[-1]-1)).long(); return (a[...,i]-b[...,i]).abs().mean()
def tiles(x,n):
    h,w=x.shape[2]//n,x.shape[3]//n; return x[:,:,:h*n,:w*n].unfold(2,h,h).unfold(3,w,w).reshape(x.shape[0],3,n*n,-1)[...,::5].sort(-1).values
def spread(o,t,n):
    a,b=tiles(o,n),tiles(t,n); q=torch.cat([torch.linspace(.02,.96,16),torch.tensor([.985,.995,.999])]).to(o.device); i=(q*(a.shape[-1]-1)).long(); return (a[...,i]-b[...,i]).abs().mean()
net=Ours()
def keep(x,y):
    # the photo's light, with three promises: black stays black, what shines is never dimmed, strong sign colours are never washed out
    L,M=lum(x),lum(y); st=lambda v,a,b:((v-a)/(b-a)).clamp(0,1)**2*(3-2*((v-a)/(b-a)).clamp(0,1)); mx,mn=x.amax(1,True),x.amin(1,True); sat=(mx-mn)/(mx+.02)
    dark=1-st(L,.05,.16); T=M*(1-dark)+torch.minimum(M,L*.92)*dark; hot=torch.maximum(st(mx,.45,.80),st(sat,.45,.75)*st(mx,.12,.35)); T=T*(1-hot)+torch.maximum(T,L*1.07)*hot
    cx=x-L; cy=cx*((((y-M)*cx).sum(1,True)+2e-5)/((cx*cx).sum(1,True)+2e-5)).clamp(.55,1.25); vivid=torch.maximum(st(sat,.30,.60)*st(mx,.08,.25),dark*.7); c=cy*(1-vivid)+cx*1.12*(T/(L+.01)).clamp(.8,1.3)*vivid; return (T+c).clamp(0,1)
def clean(X,Y,sec,push=2.0):
    # one light change per picture, free of moved signs and people: a coarse smooth grid that turns the frame's light into the repaint's
    G=torch.zeros(len(X),12*Z,6,8,device=X.device,requires_grad=True); opt=torch.optim.Adam([G],8e-3); t0=time.time(); k=0
    while time.time()-t0<sec:
        i=torch.randperm(len(X),device='cpu')[:6]; o=net.use(G[i],X[i]); g=G[i].unflatten(1,(Z,12)); l=.7*sum(F.l1_loss(F.avg_pool2d(o,p,p//2),F.avg_pool2d(Y[i],p,p//2)) for p in (48,120))+1.2*spread(o,Y[i],3)+.8*spread(o,Y[i],1)
        l=l+.6*((G[i][:,:,1:]-G[i][:,:,:-1]).abs().mean()+(G[i][...,1:]-G[i][...,:-1]).abs().mean())+.5*(g[:,1:]-g[:,:-1]).abs().mean()+.02*G[i].abs().mean(); opt.zero_grad(); l.backward(); opt.step(); k+=1
        for p in opt.param_groups: p['lr']=8e-3*(1-.9*min(1,(time.time()-t0)/sec))
    with torch.no_grad(): P=net.use(G,X); print('fits',k,round(l.item(),4)); return keep(X,(X+push*(P-X)).clamp(0,1))
def run(names,held,sec):
    every=sorted(set(names)|set(held)); A=torch.cat([small(f'{HERE}pairs/{n}_in.png') for n in every]).to(dev); B=torch.cat([small(f'{HERE}pairs/{n}_t.png') for n in every]).to(dev); C=clean(A,B,22); at={n:q for q,n in enumerate(every)}; ix=torch.tensor([at[n] for n in names]); X,Y=A[ix],C[ix]
    m=Ours().to(dev); opt=torch.optim.Adam(m.parameters(),1.5e-3); t0=time.time(); k=0
    while time.time()-t0<sec:
        i=torch.randint(len(X),(3,)); x,y=X[i],Y[i]; f=(time.time()-t0)/sec
        if torch.rand(1)<.5: x,y=x.flip(3),y.flip(3)
        sh=int(torch.randint(-6,7,(1,)))*8; x,y=x.roll(sh,3),y.roll(sh,3)
        for p in opt.param_groups: p['lr']=1.5e-3*min(1,(k+1)/60)*(1-.95*min(1,f))
        o,G=m(x); l=(o-y).abs().mean()+.5*sum((F.avg_pool2d(o,p)-F.avg_pool2d(y,p)).abs().mean() for p in (16,64)); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),.5); opt.step(); k+=1
        if k%200==0: print(k,round(l.item(),4),flush=True)
    print('steps',k); d=lambda a,b:round(float((a-b).abs().mean()*255),2)
    with torch.no_grad():
        for n in held:
            q=at[n]; x,y,t=A[q:q+1],C[q:q+1],B[q:q+1]; o=m(x)[0].clamp(0,1); print(n,'to learn',d(x,y),'left over',d(o,y),'| tones against the photo: game',round(float(spread(x,t,3))*255,2),'ours',round(float(spread(o,t,3))*255,2)); save(torch.cat([x,o,t],3),f'{OUT}out_{n}.jpg'); save(torch.cat([x,y,t],3),f'{OUT}goal_{n}.jpg')
            a=m(x)[0]; b=m(x.roll(3,3))[0].roll(-3,3); print('   a 3 px shift moves it',d(a[...,9:-9],b[...,9:-9]),'of',d(a,x))
    return m
def pack(m,out):
    w=m.state_dict(); L=[]
    for n in ['c1','c2','c3','c4','l1','l2','g1','g2','m1','m2','head']:
        W=w[n+'.weight'].cpu().numpy(); O,I,K,_=W.shape; Oi,Ii=-(-O//4),-(-I//4); p=np.zeros((Oi*4,Ii*4,K*K)); p[:O,:I]=W.reshape(O,I,K*K); L.append(p.reshape(Oi,4,Ii,4,K*K).transpose(0,2,4,3,1).ravel()); b=np.zeros(Oi*4); b[:O]=w[n+'.bias'].cpu().numpy(); L.append(b)
    a=np.concatenate(L); h=-(-len(a)//4096); f=np.zeros(h*4096); f[:len(a)]=a; f.astype('<f2').tofile(out); print('texels',len(a)//4,'rows',h,'largest',abs(a).max())
if __name__=='__main__':
    if len(sys.argv)<3 or sys.argv[1] not in ('check','full'): sys.exit('usage: train.py check|full SECONDS')
    os.makedirs(OUT,exist_ok=True); names=[os.path.basename(f)[:-6] for f in sorted(glob.glob(HERE+'pairs/*_t.png'))]; held=[n for n in ('d4','s4','T1_narai') if n in names]; mode=sys.argv[1]; sec=float(sys.argv[2])
    m=run([n for n in names if n not in held] if mode=='check' else names+[n for n in names if n[:2]=='T1']*2,held if held else names[:1],sec); torch.save(m.state_dict(),WEIGHTS+'enhancer.pt' if mode=='full' else OUT+'check.pt')
    if mode=='full': pack(m,WEIGHTS+'enhancer.bin')
