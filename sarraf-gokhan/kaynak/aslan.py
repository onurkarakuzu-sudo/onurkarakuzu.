# yürüyen aslan: kendi tasarımımız, yumuşak birleşimli hacim (sağa yürür, baş izleyiciye dönük)
import numpy as np,base64,json
from skimage.measure import marching_cubes
n=(150,120,66);lo=np.array([-1.25,-1.0,-.55]);hi=np.array([1.25,1.0,.55])
X,Y,Z=np.meshgrid(*[np.linspace(lo[i],hi[i],n[i]) for i in range(3)],indexing='ij');P=np.stack([X,Y,Z],-1)
def ell(c,r):
    q=(P-np.array(c));k0=np.linalg.norm(q/np.array(r),axis=-1);k1=np.linalg.norm(q/np.array(r)**2,axis=-1);return k0*(k0-1)/np.maximum(k1,1e-6)
def cap(a,b,ra,rb):
    a,b=np.array(a,float),np.array(b,float);d=b-a;t=np.clip(((P-a)@d)/(d@d),0,1);return np.linalg.norm(P-a-t[...,None]*d,axis=-1)-(ra+(rb-ra)*t)
def su(a,b,k):
    h=np.clip(.5+.5*(b-a)/k,0,1);return b*(1-h)+a*h-k*h*(1-h)
D=ell((-.12,.12,0),(.62,.27,.21))
for c,r,k in[((-.58,.1,0),(.3,.31,.23),.1),((.36,.14,0),(.32,.36,.25),.1),((.05,-.02,0),(.4,.17,.16),.08)]:D=su(D,ell(c,r),k)
def leg(pts,z,k=.07):
    global D
    for (a,ra),(b,rb) in zip(pts,pts[1:]):D=su(D,cap((*a,z),(*b,z),ra,rb),k)
leg([((.46,.0),.16),((.62,-.32),.105),((.7,-.6),.075),((.74,-.75),.07),((.86,-.79),.075)],.13)
leg([((.3,-.02),.15),((.2,-.36),.1),((.13,-.62),.07),((.1,-.76),.068),((.22,-.8),.073)],-.13)
leg([((-.55,.02),.2),((-.5,-.28),.13),((-.66,-.5),.075),((-.6,-.74),.066),((-.47,-.79),.075)],.13)
leg([((-.66,.02),.19),((-.78,-.27),.12),((-.98,-.44),.07),((-1.02,-.71),.062),((-.9,-.77),.072)],-.12)
# kuyruk: yukarı kıvrık S, ucu püsküllü
t=np.linspace(0,1,16);tx=-.82-.24*np.sin(t*3.1)+.18*t;ty=.22+.62*t+.03*np.sin(t*6.3)
for i in range(15):D=su(D,cap((tx[i],ty[i],0),(tx[i+1],ty[i+1],0),.055,.048),.03)
D=su(D,ell((tx[-1]+.05,ty[-1]+.02,0),(.13,.085,.08)),.05)
# yele: gövdeye inen tutamlar
for i in range(26):
    a=i*2.399;r=.13+.24*((i%7)/6);c=(.52+.12*np.cos(a)-.1*((i%5)/4),.36-.42*((i%9)/8),.17*np.sin(a))
    D=su(D,cap(c,(c[0]-.07,c[1]-.2,c[2]*1.35),.085,.03),.035)
v,f,_,_=marching_cubes(D,0,spacing=(hi-lo)/(np.array(n)-1));v+=lo
g=np.gradient(D);from scipy.ndimage import map_coordinates
ix=((v-lo)/(hi-lo)*(np.array(n)-1)).T;N=np.stack([map_coordinates(q,ix,order=1)/s for q,s in zip(g,(hi-lo)/(np.array(n)-1))],1);N/=np.linalg.norm(N,axis=1,keepdims=True)
b=lambda a:base64.b64encode(a.tobytes()).decode()
# köşe birleştirme ile seyreltme
key=np.round(v/.021).astype(int);u,inv=np.unique(key,axis=0,return_inverse=True);inv=inv.ravel();c=np.bincount(inv);V=np.stack([np.bincount(inv,v[:,i])/c for i in range(3)],1);M=np.stack([np.bincount(inv,N[:,i]) for i in range(3)],1);M/=np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-9)
F=inv[f];F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
a,b_,c_=V[F[:,0]],V[F[:,1]],V[F[:,2]];s=(np.cross(b_-a,c_-a)*M[F[:,0]]).sum(1)<0;F[s]=F[s][:,[0,2,1]]
o=json.dumps(dict(p=b(np.round(V*20000).astype(np.int16)),n=b(np.round(M*127).astype(np.int8)),x=b(F.astype(np.uint16).ravel())));open('aslan.json','w').write(o);print(len(V),len(F),len(o)//1024,'KB')
