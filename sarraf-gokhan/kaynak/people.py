import numpy as np,json,base64,io,cv2,os,sys
from PIL import Image
M='/home/claude/mh/makehuman/makehuman/data/';P='/home/claude/mh/d/package/public/data/'
V=[];VT=[];F=[];grp=None
for l in open(M+'3dobjs/base.obj'):
    if l[:2]=='v ':V.append([float(x) for x in l.split()[1:4]])
    elif l[:3]=='vt ':VT.append([float(x) for x in l.split()[1:3]])
    elif l[:2]=='g ':grp=l[2:].strip()
    elif l[:2]=='f ':F.append((grp,[tuple(int(a)-1 for a in t.split('/')[:2]) for t in l.split()[1:]]))
V=np.array(V);VT=np.array(VT)
def tgt(n):
    p=M+'targets/'+n+'.target';a=np.array([[float(x) for x in l.split()] for l in open(p) if l.strip() and l[0]!='#']).reshape(-1,4);return a[:,0].astype(int),a[:,1:4]
_c={}
def shape(ts):
    v=V.copy()
    for n,w in ts:
        if n not in _c:_c[n]=tgt(n)
        i,d=_c[n];v[i]+=d*w
    return v
sk=json.load(open(M+'rigs/default.mhskel'));J=sk['joints'];B=sk['bones']
W=json.load(open(M+'rigs/default_weights.mhw'))['weights']
KEEP={'root':'hip','pelvis.L':'hip','pelvis.R':'hip','spine05':'hip','spine04':'sp','spine03':'sp','spine02':'ch','spine01':'ch','neck01':'nk','neck02':'nk','neck03':'nk','head':'hd','jaw':'jw','orbicularis03.L':'eL','orbicularis03.R':'eR',
 'clavicle.L':'ch','clavicle.R':'ch','shoulder01.L':'uL','shoulder01.R':'uR','upperarm01.L':'uL','upperarm01.R':'uR','lowerarm01.L':'fL','lowerarm01.R':'fR','wrist.L':'hL','wrist.R':'hR','upperleg01.L':'tL','upperleg01.R':'tR','lowerleg01.L':'kL','lowerleg01.R':'kR','foot.L':'aL','foot.R':'aR'}
for s in 'LR':
    for i in range(2,6):KEEP[f'finger{i}-1.{s}']='g'+s
BN=['hip','sp','ch','nk','hd','jw','eL','eR','uL','uR','fL','fR','hL','hR','gL','gR','tL','tR','kL','kR','aL','aR']
PAR=[-1,0,1,2,3,4,4,4,2,2,8,9,10,11,12,13,0,0,16,17,18,19]
HEAD=dict(hip='pelvis.L',sp='spine04',ch='spine02',nk='neck01',hd='head',jw='jaw',eL='eye.L',eR='eye.R',uL='upperarm01.L',uR='upperarm01.R',fL='lowerarm01.L',fR='lowerarm01.R',hL='wrist.L',hR='wrist.R',gL='finger3-1.L',gR='finger3-1.R',tL='upperleg01.L',tR='upperleg01.R',kL='lowerleg01.L',kR='lowerleg01.R',aL='foot.L',aR='foot.R')
def up(b):
    while b not in KEEP:b=B[b]['parent']
    return BN.index(KEEP[b])
WM=np.zeros((len(V),len(BN)))
for b,l in W.items():
    if b not in B:continue
    k=up(b)
    for i,w in l:WM[int(i),k]+=w
WM/=np.maximum(WM.sum(1,keepdims=True),1e-9)
def prox(kind,n):
    d=P+f'proxies/{kind}/{n}/';f=d+n+'.json';j=json.load(open(f));f=j['faces'];uv=np.array(j['uvs'][0]).reshape(-1,2);tri=[];i=0
    while i<len(f):
        t=f[i];i+=1;q=t&1;n_=4 if q else 3;vi=f[i:i+n_];i+=n_
        if t&2:i+=1
        if t&4:i+=1
        ui=vi
        if t&8:ui=f[i:i+n_];i+=n_
        if t&16:i+=1
        if t&32:i+=n_
        if t&64:i+=1
        if t&128:i+=n_
        c=list(zip(vi,ui));tri.append((c[0],c[1],c[2]))
        if q:tri.append((c[0],c[2],c[3]))
    return dict(ref=np.array(j['ref_vIdxs']),w=np.array(j['weights']),o=np.array(j['offsets']),uv=uv,tri=tri,dele=np.array(j['metadata'].get('deleteVerts') or [0]*len(V),bool),dir=d)
PX={}
def px(k,n):
    if (k,n) not in PX:PX[k,n]=prox(k,n)
    return PX[k,n]
def fit(p,v,push=0):
    r=(v[p['ref']]*p['w'][:,:,None]).sum(1)+p['o']
    w=(WM[p['ref']]*np.clip(p['w'],0,None)[:,:,None]).sum(1);w/=np.maximum(w.sum(1,keepdims=True),1e-9);return r,w
def nrm(pos,tri):
    t=np.array(tri);n=np.zeros_like(pos);a=np.cross(pos[t[:,1]]-pos[t[:,0]],pos[t[:,2]]-pos[t[:,0]])
    for k in range(3):np.add.at(n,t[:,k],a)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
def b64(a):return base64.b64encode(a.tobytes()).decode()
def pack(pos,w,uv,tri,off):
    vt=[[a for a,b in t] for t in tri];N_=nrm(pos,vt);m={};ix=[];pv=[];pu=[]
    for t in tri:
        for a,b in t:
            k=(a,b)
            if k not in m:m[k]=len(pv);pv.append(a);pu.append(b)
            ix.append(m[k])
    pv=np.array(pv);q=(pos[pv]+off)/10;U=uv[np.array(pu)]
    si=np.argsort(-w[pv],1)[:,:4];sw=np.take_along_axis(w[pv],si,1);sw/=np.maximum(sw.sum(1,keepdims=True),1e-9)
    s8=np.round(sw*255).astype(np.uint8)
    return dict(n=len(pv),p=b64(np.round(q*8000).astype(np.int16)),r=b64(np.round(N_[pv]*127).astype(np.int8)),u=b64(np.round(np.clip(U,-1.9,1.9)*16000).astype(np.int16)),i=b64(si.astype(np.uint8)),w=b64(s8),x=b64(np.array(ix,np.uint16)))
TEX={}
def jpg(im,q=86):
    b=io.BytesIO();im.convert('RGB').save(b,'JPEG',quality=q);return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
def webp(im,q=84):
    b=io.BytesIO();im.save(b,'WEBP',quality=q);return 'data:image/webp;base64,'+base64.b64encode(b.getvalue()).decode()
def col(h):h=h.lstrip('#');return np.array([int(h[i:i+2],16) for i in(0,2,4)],float)
def load(p,s=1024):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED);im=cv2.cvtColor(im,cv2.COLOR_BGRA2RGBA if im.shape[2]==4 else cv2.COLOR_BGR2RGBA)
    return cv2.resize(im,(s,s),interpolation=cv2.INTER_CUBIC).astype(float)
rng=np.random.default_rng(3)
weave=lambda s:cv2.GaussianBlur(rng.normal(0,1,(s,s)),(0,0),.8)
def suit(name,recol,s=1024):
    p=px('clothes',name)['dir']+f'textures/{name}_diffuse.png';a=load(p,s);rgb=a[...,:3];y=rgb.mean(2);sat=rgb.max(2)-rgb.min(2)
    out=rgb.copy()
    if name=='male_elegantsuit01':
        body=(y<75)&(sat<40);c=col(recol['c']);d=(y-38)/38
        o=c*(1+d[...,None]*1.0+weave(s)[...,None]*.09);out=np.where(body[...,None],o,rgb)
        yy,xx=np.mgrid[0:s,0:s]/s
        tie=(xx>.35)&(xx<.42)&(yy>.07)&(yy<.18)&(rgb[...,2]>rgb[...,0]+6)|((xx>.36)&(xx<.415)&(yy>.075)&(yy<.18)&(y<150))
        t=col(recol['t']);st=(np.sin((xx+yy)*s*.35)>.55);to=np.where(st[...,None],t*1.25+8,t)*(.7+.4*np.clip(y/140,0,1))[...,None];out=np.where(tie[...,None],to,out)
        shoe=(xx>.725)&(yy>.46)&(yy<.72);out=np.where(shoe[...,None],np.clip(rgb*1.3+[12,8,6],0,255),out)
        if 'sh' in recol:
            sh=(y>120)&(sat<45)&~tie;out=np.where(sh[...,None],col(recol['sh'])*(y/225)[...,None],out)
    elif name=='male_casualsuit01':
        yy,xx=np.mgrid[0:s,0:s]/s
        j=(xx>.36)&(xx<.71);sh=~j&(sat>18);k=y/72;out=np.where((~j)[...,None]&(rgb[...,2]>rgb[...,0]+8)[...,None],col(recol['c'])*np.clip(.25+.78*k,0,1.25)[...,None],rgb)
        if 'p' in recol:
            q=np.clip(y/95,0,1.5);out=np.where((j&(y>8))[...,None],col(recol['p'])*(.45+.6*q)[...,None],out)
    elif name in('male_casualsuit05','female_elegantsuit01','male_casualsuit03','female_casualsuit01'):
        if name=='female_casualsuit01':
            yy,xx=np.mgrid[0:s,0:s]/s;logo=((xx>.71)&(xx<.88)&(yy>.14)&(yy<.32));m=(logo).astype(np.uint8)*255
            out=cv2.inpaint(np.clip(out,0,255).astype(np.uint8),cv2.resize(m,(s,s)),5,cv2.INPAINT_TELEA).astype(float);out[logo]+=weave(s)[logo][:,None]*5
            y=out.mean(2);top=(yy<.43)|((xx>.72)&(yy>.55));out=np.where(top[...,None],col(recol['c'])*np.clip(y/105,.35,1.35)[...,None],col(recol['p'])*np.clip(y/115,.3,1.5)[...,None])
        else:
            red=(rgb[...,0]>rgb[...,1]+18);jean=(rgb[...,2]>rgb[...,0]+12);grey=~red&~jean&(y>20)
            if 'j' in recol:out=np.where(grey[...,None]&(y<110)[...,None],col(recol['j'])*np.clip(y/66,0,1.5)[...,None],out)
            if 'p' in recol:out=np.where(jean[...,None],col(recol['p'])*np.clip(y/115,.2,1.6)[...,None],out)
            if 'c' in recol:
                g=cv2.GaussianBlur(y,(0,0),5);k0=np.ones((9,9),np.uint8);red=cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)).astype(bool);red&=~jean&(y>3);
                pin=(np.sin(np.mgrid[0:s,0:s][1]*.55)>.9);out=np.where(red[...,None],col(recol['c'])*(.82+.22*np.clip(g/70,0,1)+weave(s)*.05-pin*.07)[...,None],out)
                if name!='male_casualsuit05':out=np.where((~red&~jean&~(grey if 'j' in recol else np.zeros_like(red))&(y>2))[...,None],col(recol['c'])*.86,out)
    a[...,:3]=np.clip(out,0,255);return Image.fromarray(a.astype(np.uint8))
def norm(name,s=512):
    p=px('clothes',name)['dir']+f'textures/{name}_normal.png'
    return Image.open(p).convert('RGB').resize((s,s)) if os.path.exists(p) else None
FU={}
def skin(file,ten,beard,v,s=2048):
    im=load(P+'skins/'+file,s)[...,:3];y0=cv2.GaussianBlur(im,(0,0),40)
    im=im*np.array(ten)[None,None]
    # ince deri dokusu
    n=cv2.GaussianBlur(rng.normal(0,1,(s,s)),(0,0),1.1)*5+cv2.GaussianBlur(rng.normal(0,1,(s,s)),(0,0),9)*18;im+=n[...,None]*np.array([1,.8,.7])
    if beard:
        hd=v[[i for i in range(13380)]];mk=np.zeros((s,s),np.float32);hx=v[J['jaw____tail']].mean(0) if 'jaw____tail' in J else None
        eye=v[J['eye.L____head']].mean(0);chin=v[J['jaw____tail']].mean(0);H=eye[1]-chin[1];ZS=.42*H
        def bw(p):
            x,yy,z=abs(p[0]),(eye[1]-p[1])/H,(eye[2]-p[2]);r=0
            if beard.get('b'):
                lim=.62+max(0,(.55-x))*.30 if x<.55 else .62-(x-.55)*1.05
                r=np.clip((yy-lim)*5,0,1)*np.clip((1.16-yy)*7,0,1)*np.clip((1.35-z)*3,0,1)*beard['b']
                if x<.27 and .60<yy<.86:r*=.12
            if beard.get('m') and x<.36:r=max(r,np.clip(1-abs(yy-(.60+x*.22))/.075,0,1)**.7*beard['m'])
            if beard.get('s') and not(-.13<yy<.6 and z/H<1.12):
                ust=-.34-.16*np.clip((z/H-.9)/.9,0,1);r=max(r,np.clip((yy-ust)*7,0,1)*np.clip((.52+.25*np.clip((z/H-1)/.7,0,1)-yy)*7,0,1)*np.clip((z-ZS)*6/H,0,1)*beard['s'])
            return r
        for g,f in F:
            if g!='body':continue
            c=np.mean([v[a] for a,_ in f],0)
            if c[1]<chin[1]-1.2 or abs(c[0])>1.2 or (c[1]>eye[1] and not beard.get('s')):continue
            w=np.array([bw(v[a]) for a,_ in f],np.float32)
            if w.max()<=.01:continue
            uv=np.array([[VT[b][0]*s,(1-VT[b][1])*s] for _,b in f],np.float32)
            for t in((0,1,2),(0,2,3)):
                q=uv[list(t)];x0,y0_=np.floor(q.min(0)).astype(int);x1,y1=np.ceil(q.max(0)).astype(int)
                if x1-x0>200:continue
                X,Y=np.meshgrid(np.arange(x0,x1+1),np.arange(y0_,y1+1));d=(q[1,0]-q[0,0])*(q[2,1]-q[0,1])-(q[2,0]-q[0,0])*(q[1,1]-q[0,1])
                if abs(d)<1e-6:continue
                l1=((X-q[0,0])*(q[2,1]-q[0,1])-(q[2,0]-q[0,0])*(Y-q[0,1]))/d;l2=((q[1,0]-q[0,0])*(Y-q[0,1])-(X-q[0,0])*(q[1,1]-q[0,1]))/d;l0=1-l1-l2;I=(l0>-.02)&(l1>-.02)&(l2>-.02)
                val=l0*w[t[0]]+l1*w[t[1]]+l2*w[t[2]];Y=np.clip(Y,0,s-1);X=np.clip(X,0,s-1);mk[Y[I],X[I]]=np.maximum(mk[Y[I],X[I]],val[I])
        mk=cv2.GaussianBlur(mk,(0,0),4);hr=np.zeros((s,s),np.float32);
        h=rng.random((s,s));sp=(h>.80).astype(np.float32);k=np.zeros((9,9),np.float32);cv2.line(k,(1,4),(8,5),1,1);k/=k.sum();hr=np.clip(cv2.filter2D(sp,-1,k)*2.1,0,1)
        a=np.clip(mk*(.42+.75*hr),0,.96)[...,None];im=im*(1-a)+col(beard['c'])*a*(.7+.6*hr[...,None])
    return Image.fromarray(np.clip(im,0,255).astype(np.uint8)).resize((1024,1024),Image.LANCZOS)
def tintA(kind,n,c,s=512,tex=None,k=1.15):
    d=px(kind,n)['dir']+'textures/';f=tex or [x for x in os.listdir(d) if 'diffuse' in x or x.endswith('.png')][0];a=load(d+f,s);y=a[...,:3].mean(2);m=np.average(y,weights=a[...,3]+1)
    a[...,:3]=np.clip(col(c)*np.clip(y/max(m,8)*k,.25,2.4)[...,None],0,255);a[...,3]=np.clip(a[...,3],0,255);return Image.fromarray(np.clip(a,0,255).astype(np.uint8))
def scarf(v,off,jp):
    vb=sorted({i for g_,f in F if g_=='body' for i,_ in f});Q=(v[vb]+off)/10;eye=np.array(jp['eL']);C=np.array([0,eye[1]+.015,jp['hd'][2]+.012]);Q=Q[Q[:,1]>jp['nk'][1]-.10];Q=Q[abs(Q[:,0])<.2]
    d=Q-C;rr=np.linalg.norm(d,axis=1);u=d/rr[:,None];nt,nf=72,54;S=np.zeros((nf,nt));ph=np.linspace(0,2.62,nf);th=np.linspace(0,2*np.pi,nt,endpoint=False)
    for i in range(nf):
        for k in range(nt):
            D=np.array([np.sin(ph[i])*np.sin(th[k]),np.cos(ph[i]),np.sin(ph[i])*np.cos(th[k])]);m=u@D>.985;S[i,k]=rr[m].max() if m.any() else 0
    for i in range(1,nf):S[i]=np.where(S[i]==0,S[i-1],S[i])
    hz=0
    S=cv2.copyMakeBorder(S.astype(np.float32),4,4,12,12,cv2.BORDER_WRAP);S[:4]=S[4];S[-4:]=S[-5];S=cv2.GaussianBlur(S,(0,0),1.6)[4:-4,12:-12]+.013
    pos=[];uv=[];w=[];wh=np.zeros(len(BN));wh[BN.index('hd')]=1
    for i in range(nf):
        for k in range(nt+1):
            kk=k%nt;x=np.sin(ph[i]);hr=S[i,kk]*x
            if ph[i]>1.75:
                i0=np.searchsorted(ph,1.75);hr=max(hr,S[i0,kk]*np.sin(ph[i0])*(1+.10*(ph[i]-1.75)))
            y=np.cos(ph[i])*S[i,kk];fold=.0035*np.sin(th[kk]*11+ph[i]*6)*np.clip((ph[i]-1.2),0,1)
            pos.append([np.sin(th[kk])*(hr+fold),y,np.cos(th[kk])*(hr+fold)]);uv.append([k/nt*3,i/nf*2]);z=wh.copy();b=np.clip((ph[i]-1.9)*1.6,0,1);z*=1-b;z[BN.index('nk')]=b*.5;z[BN.index('ch')]=b*.5;w.append(z)
    pos=np.array(pos)+C;tri=[];yc=eye[1]-.028
    inn=lambda p:p[2]>C[2] and (p[0]/.067)**2+((p[1]-yc)/.098)**2<1
    for i in range(nf-1):
        for k in range(nt):
            a,b,c_,d_=i*(nt+1)+k,(i+1)*(nt+1)+k,(i+1)*(nt+1)+k+1,i*(nt+1)+k+1
            if inn(pos[[a,b,c_,d_]].mean(0)):continue
            tri+=[((a,a),(b,b),(c_,c_)),((a,a),(c_,c_),(d_,d_))]
    # açıklık kenarını elipse oturt
    use={q for t in tri for q,_ in t};ed={}
    for t in tri:
        for q in((0,1),(1,2),(2,0)):
            e=tuple(sorted((t[q[0]][0],t[q[1]][0])));ed[e]=ed.get(e,0)+1
    for e,n in ed.items():
        if n==1:
            for q in e:
                p=pos[q]
                if p[2]>C[2] and abs(p[0])<.09 and yc-.14<p[1]<yc+.13:
                    a=np.arctan2((p[1]-yc)/.098,p[0]/.067);pos[q]=[np.cos(a)*.067,yc+np.sin(a)*.098,p[2]+.002]
    return pack(pos*10-off,np.array(w),np.array(uv),tri,off)
def scarftex():
    im=Image.new('RGB',(512,512),'#7d2338');from PIL import ImageDraw
    d=ImageDraw.Draw(im)
    for i in range(6):
        for k in range(6):
            x=i*85+42+(k%2)*42;y=k*85+42
            for a in range(6):
                X=(x+16*np.cos(a*1.047))%512;Y=y+16*np.sin(a*1.047);d.ellipse([X-9,Y-9,X+9,Y+9],fill='#e6c9a2')
            d.ellipse([x%512-7,y-7,x%512+7,y+7],fill='#c0892c')
    return im
def person(id,c):
    g='male' if c['g']=='m' else 'female';o=c['age'];ts=[]
    for a,w in(('young',1-o),('old',o)):
        if w<=0:continue
        ts.append((f'macrodetails/caucasian-{g}-{a}',w))
        mu,we=c.get('mu',.5),c.get('we',.5)
        for mn,mw in(('minmuscle',max(0,1-2*mu)),('averagemuscle',1-abs(2*mu-1)),('maxmuscle',max(0,2*mu-1))):
            for wn,ww in(('minweight',max(0,1-2*we)),('averageweight',1-abs(2*we-1)),('maxweight',max(0,2*we-1))):
                if mw*ww*w>.001:ts.append((f'macrodetails/universal-{g}-{a}-{mn}-{wn}',w*mw*ww))
    ts+=[(k,w) for k,w in c.get('f',[])]+[('mouth/mouth-angles-up',1.7 if id=='baba' else 1.1),('mouth/mouth-lowerlip-volume-incr',.2),('eyebrows/eyebrows-angle-up',.5)]
    v=shape(ts);cl=[('clothes',c['suit'])]+([('clothes',c['shoe'])] if c.get('shoe') else [])
    dele=np.zeros(len(V),bool)
    for k in cl:dele|=px(*k)['dele']
    eyetop=v[J['eye.L____head']].mean(0)
    if c.get('scarf'):pass
    sole=min(fit(px(*k),v)[0][:,1].min() for k in cl);sole=min(sole,v[[i for g_,f in F if g_=='body' for i,_ in f]][:,1].min() if not c.get('shoe') and not c['suit'].endswith('01') else sole)
    off=np.array([0,-sole,0]);R={'parts':{}}
    tri=[]
    for g_,f in F:
        if g_!='body' or any(dele[a] for a,_ in f):continue
        tri+=[(f[0],f[1],f[2])]+([(f[0],f[2],f[3])] if len(f)==4 else [])
    R['parts']['skin']=pack(v,WM,VT,tri,off)
    for nm,k in[('suit',cl[0])]+([('shoe',cl[1])] if len(cl)>1 else [])+[('eye',('eyes','HighPolyEyes')),('brow',('eyebrows',c.get('brow','eyebrow001'))),('lash',('eyelashes','Eyelashes01'))]+([('hair',('hair',c['hair']))] if c.get('hair') else [])+([('hat',('clothes','fedora'))] if c.get('hat') else [])+([('mus',('hair','Moustache'))] if c.get('mus') else []):
        q=px(*k);r,w=fit(q,v)
        if nm in('eye',):w=np.zeros_like(w);w[:,BN.index('hd')]=1
        if nm in('hair','hat','mus'):w=np.zeros_like(w);w[:,BN.index('hd')]=1
        if nm=='mus':m_=r.mean(0);r=(r-m_)*[1.32,1.5,1.12]+m_+[0,.0,.03]
        R['parts'][nm]=pack(r,w,q['uv'],q['tri'],off)
    jp={b:((v[J[B[HEAD[b]]['head']]].mean(0)+off)/10).round(4).tolist() for b in BN}
    # göz kapağı dönüş merkezi göz merkezi
    R['j']=[jp[b] for b in BN];R['ag']=bool(c.get('hat'))
    if c.get('scarf'):R['parts']['scarf']=scarf(v,off,jp)
    # kolye yolu: gövdenin ön yüzünde, giysinin üstünde
    q=px(*cl[0]);sp_,_=fit(q,v);sp_=(sp_+off)/10;st=np.array([[a for a,b in t] for t in q['tri']]);bt=np.array([[a for a,b in t] for t in tri]);bp=(v+off)/10
    def front(x,y):
        z=-9
        for pos,t in((sp_,st),(bp,bt)):
            A,Bb,C=pos[t[:,0]],pos[t[:,1]],pos[t[:,2]];d=(Bb[:,0]-A[:,0])*(C[:,1]-A[:,1])-(C[:,0]-A[:,0])*(Bb[:,1]-A[:,1]);d=np.where(abs(d)<1e-12,1e-12,d)
            l1=((x-A[:,0])*(C[:,1]-A[:,1])-(C[:,0]-A[:,0])*(y-A[:,1]))/d;l2=((Bb[:,0]-A[:,0])*(y-A[:,1])-(x-A[:,0])*(Bb[:,1]-A[:,1]))/d;I=(l1>=0)&(l2>=0)&(l1+l2<=1)
            if I.any():z=max(z,(A[I,2]+(Bb[I,2]-A[I,2])*l1[I]+(C[I,2]-A[I,2])*l2[I]).max())
        return z
    nk=np.array(jp['nk']);ch=np.array(jp['ch']);py=nk[1]-.155;pts=[]
    for t in np.linspace(0,1,15):
        x=.082*(1-t)**.75;y=(nk[1]+.022)*(1-t)+py*t-.02*np.sin(np.pi*t);z=front(x,y);pts.append([x,y,z])
    zz=[p[2] for p in pts]
    for i in range(len(pts)):
        if zz[i]<-1:pts[i][2]=nk[2]+.01
    for _ in range(2):
        s=[p[2] for p in pts]
        for i in range(1,len(pts)-1):pts[i][2]=max(s[i],(s[i-1]+s[i+1])/2)
    R['chain']=[[round(p[0],4),round(p[1],4),round(p[2]+.006,4)] for p in pts]
    # dokular
    T={};T['skin']=jpg(skin(c['skin'],c.get('ten',[1,.96,.92]),c.get('beard'),v),84);T['suit']=jpg(suit(c['suit'],c.get('col',{})),84)
    n=norm(c['suit']);
    if n:T['suitN']=jpg(n,80)
    if c.get('shoe'):
        d=px('clothes',c['shoe'])['dir']+'textures/';T['shoe']=jpg(Image.open(d+[x for x in os.listdir(d) if 'diffuse' in x][0]).convert('RGB').resize((256,256)))
    hc=c.get('hc','#2a1b13');T['eye']=webp(Image.open(P+f"proxies/eyes/HighPolyEyes/textures/{c.get('ey','brown')}_eye.png").resize((256,256)),88)
    T['brow']=webp(tintA('eyebrows',c.get('brow','eyebrow001'),hc,256,k=.8));T['lash']=webp(tintA('eyelashes','Eyelashes01','#120c0a',256))
    if c.get('hair'):T['hair']=webp(tintA('hair',c['hair'],hc),82)
    if c.get('mus'):T['mus']=webp(tintA('hair','Moustache',hc,256),84)
    if c.get('hat'):T['hat']=jpg(Image.open(px('clothes','fedora')['dir']+'textures/'+[x for x in os.listdir(px('clothes','fedora')['dir']+'textures/') if x.endswith('.png')][0]).convert('RGB').resize((256,256)))
    if c.get('scarf'):T['scarf']=jpg(scarftex())
    R['t']=T;return R
Y='young_caucasian_male/textures/young_lightskinned_male_diffuse2.png';Y1='young_caucasian_male/textures/young_lightskinned_male_diffuse.png';MD='middleage_caucasian_male/textures/middleage_lightskinned_male_diffuse.png';O='old_caucasian_male/textures/old_lightskinned_male_diffuse.png';fy='young_caucasian_female/textures/young_lightskinned_female_diffuse.png';fm='middleage_caucasian_female/textures/middleage_lightskinned_female_diffuse.png';fo='old_caucasian_female/textures/old_lightskinned_female_diffuse.png'
TR=[('nose/nose-hump-incr',.45),('nose/nose-scale-vert-incr',.25)]
C={
'gokhan':dict(g='m',age=.42,mu=.45,we=1.0,skin=MD,ten=[1.0,.94,.88],suit='male_elegantsuit01',shoe='shoes03',col=dict(c='#4b2560',t='#b08a2a'),hc='#1a110c',mus=1,beard=dict(b=.1,s=1,c='#1a110c'),brow='eyebrow009',f=[('head/head-round',.8),('head/head-fat-incr',.7),('head/head-scale-horiz-incr',.25),('cheek/l-cheek-volume-incr',.7),('cheek/r-cheek-volume-incr',.7),('chin/chin-width-incr',.4),('nose/nose-volume-incr',.35),('neck/neck-double-incr',1),('mouth/mouth-angles-up',.8)]),
'muhammed':dict(g='m',age=.42,mu=.55,we=.68,skin=MD,ten=[.94,.88,.82],suit='male_elegantsuit01',shoe='shoes03',col=dict(c='#4b4d50',t='#5a1420'),hair='short04',hc='#15100d',beard=dict(b=.9,m=1,c='#17100c'),brow='eyebrow009',f=TR+[('head/head-round',.5),('nose/nose-width2-incr',.4)]),
'kerim':dict(g='m',age=.0,mu=.5,we=.42,skin=Y,ten=[1,.95,.9],suit='male_elegantsuit01',shoe='shoes03',col=dict(c='#51463b',t='#26404a'),hair='short01',hc='#3b2416',beard=dict(m=.35,b=.22,c='#3b2416'),brow='eyebrow005',f=[('nose/nose-point-up',.3),('head/head-oval',.6)]),
'okan':dict(g='m',age=.1,mu=.6,we=.5,skin=Y1,ten=[.92,.85,.78],suit='male_elegantsuit01',shoe='shoes03',col=dict(c='#2c3a36',t='#8a6a24'),hair='short02',hc='#120c09',beard=dict(b=.38,m=.5,c='#120c0a'),brow='eyebrow006',f=TR+[('head/head-rectangular',.5)]),
'baba':dict(g='m',age=.88,mu=.45,we=.62,skin=O,ten=[.97,.92,.86],suit='male_elegantsuit01',shoe='shoes03',col=dict(c='#5d5243',t='#4a1220'),hair='short04',hc='#b9b4ae',beard=dict(m=1,b=.25,c='#c9c4bd'),brow='eyebrow009',f=TR+[('head/head-round',.3)]),
'cayci':dict(g='m',age=.5,mu=.4,we=.6,skin=MD,ten=[.9,.82,.74],suit='male_casualsuit01',col=dict(c='#efe9df',p='#23252b'),shoe='shoes03',hair='short02',hc='#241a14',beard=dict(m=1,b=.35,c='#1a120d'),brow='eyebrow002',f=[('nose/nose-volume-incr',.5),('head/head-triangular',.5)]),
'm1':dict(g='m',age=.05,mu=.55,we=.5,skin=Y,ten=[.98,.92,.86],suit='male_casualsuit03',col=dict(c='#dfe3e8',p='#39424f'),shoe='shoes01',hair='short01',hc='#2a1a10',beard=dict(b=.3,m=.35,c='#2a1a10'),f=[('nose/nose-curve-convex',.5)]),
'm2':dict(g='m',age=.45,mu=.5,we=.66,skin=MD,ten=[.93,.86,.79],suit='male_casualsuit05',col=dict(j='#4a3a2c',c='#d8d2c4',p='#3b3c42'),shoe='shoes03',hair='short04',hc='#241912',beard=dict(m=.95,b=.4,c='#1d140e'),f=TR),
'm3':dict(g='m',age=.92,mu=.4,we=.5,skin=O,ten=[.93,.85,.77],suit='male_casualsuit05',col=dict(j='#585c50',c='#a9aeb4',p='#4a4238'),shoe='shoes03',hat=1,hc='#bdb8b0',beard=dict(m=1,b=.3,c='#cfcac3'),f=TR),
'f1':dict(g='f',age=.02,we=.45,skin=fy,ten=[1,.95,.91],suit='male_casualsuit03',col=dict(c='#e9d9cf',p='#2b3040'),shoe='shoes03',hair='long01',hc='#4a2c1a',brow='eyebrow004',f=[]),
'f2':dict(g='f',age=.4,we=.58,skin=fm,ten=[.98,.92,.87],suit='male_casualsuit05',col=dict(j='#6b2f46',c='#e8dcd0',p='#2d2b36'),shoe='shoes03',hair='ponytail01',hc='#5a3a22',brow='eyebrow004',f=[]),
'onur':dict(g='m',age=.38,mu=.55,we=.62,skin=Y1,ten=[.95,.89,.83],suit='male_casualsuit05',col=dict(j='#27405e',c='#eef1f4',p='#2b2e36'),shoe='shoes03',hair='short04',hc='#1d1511',beard=dict(b=.45,m=.55,c='#1d1511'),brow='eyebrow002',f=[('head/head-oval',.4),('nose/nose-hump-incr',.2)]),
'mucahit':dict(g='m',age=.2,mu=.62,we=.52,skin=Y,ten=[.93,.85,.77],suit='male_casualsuit03',col=dict(c='#8c1f2c',p='#1f2530'),shoe='shoes01',hair='short02',hc='#100b08',beard=dict(m=.9,b=.18,c='#120c09'),brow='eyebrow006',f=TR+[('head/head-triangular',.4),('chin/chin-width-incr',.3)]),
'ali':dict(g='m',age=.5,mu=.42,we=.86,skin=MD,ten=[.98,.91,.84],suit='male_casualsuit05',col=dict(j='#7a5a34',c='#cfe0d2',p='#4a443c'),shoe='shoes03',hair='short01',hc='#5b4a3e',beard=dict(m=.2,b=.12,c='#5b4a3e'),brow='eyebrow005',f=[('head/head-round',.8),('nose/nose-width2-incr',.5)]),
'f3':dict(g='f',age=.85,we=.68,skin=fo,ten=[.97,.91,.85],suit='male_casualsuit05',col=dict(j='#3f4a5c',c='#cfc6b8',p='#33323a'),shoe='shoes03',scarf=1,hc='#8d8781',brow='eyebrow003',f=[])}
sel=sys.argv[1:] or list(C)
for k in sel:
    r=person(k,C[k])
    if C[k].get('scarf'):r['scarf']=1
    s=json.dumps(r,separators=(',',':'));open(f'p/{k}.json','w').write(s);print(k,len(s)//1024,'KB',{a:b['n'] for a,b in r['parts'].items()},'boy',r['j'][4][1],'t',{a:len(b)//1024 for a,b in r['t'].items()})
json.dump({'names':BN,'par':PAR},open('p/bones.json','w'))
