import json,sys,os,numpy as np,wave,zlib
sys.path.insert(0,'.');from t import tts,gen
B={1:'bir',2:'iki',3:'üç',4:'dört',5:'beş',6:'altı',7:'yedi',8:'sekiz',9:'dokuz'};O=['','on','yirmi','otuz','kırk','elli','altmış','yetmiş','seksen','doksan']
def yaz(k):
    k=k[1:]
    if k=='b':return'bin'
    if k=='v':return'virgül'
    if k=='0':return'sıfır'
    if k[0]=='0':return'sıfır '+B[int(k[1])]
    b=k.endswith('b');n=int(k.rstrip('b'));s=[]
    if n>=100:s=['yüz'] if n==100 else [B[n//100],'yüz']
    else:s=[x for x in(O[n//10],B.get(n%10,''))if x]
    return ' '.join(s+(['bin'] if b else []))
def liste():
    L=set(json.load(open('../w/liste.json')))
    lab=['Adana burgusu','Ajda bilezik','burma bilezik','düz bilezik','golye','güpe']
    for x in lab:
        for t in['alan.','alıyorsun.','lazım.','cedid gibi.','getirdim.','için fiyat ver.','var.','bozduran.','bozduruyorsun.','var burda.']:L.add(f'gram {x} {t}')
        L|={f'gram {x}.',f'Şu {x} cedid gibi.',f'Meh, {x} getirdim.',f'Bak bi, şu {x} var.',f'Galan {x} için fiyat ver.',x[0].upper()+x[1:]+'.'}
    for x in['çeyrek','yarım','tam','büyük dövme','dolar','euro','İsviçre frangı','gram altın']:
        for t in['alan.','alıyorsun.','lazım.','için fiyat ver.','var.','bozduran.','bozduruyorsun.','var burda.']:L.add(f'{x} {t}')
    return sorted(L)
def metin(k):
    t=yaz(k)+',' if k[0]=='#' else k
    if t[-1] not in '.!?,':t+=','
    return t
def kirp(x,sr,e=.012):
    h=int(sr*.01);r=np.sqrt(np.array([np.mean(x[i:i+h]**2) for i in range(0,len(x)-h,h)]));p=r.max();w=np.where(r>max(e,p*.035))[0]
    a=max(0,w[0]*h-int(.015*sr));b=min(len(x),(w[-1]+1)*h+int(.03*sr));x=x[a:b].copy();n=int(.006*sr);x[:n]*=np.linspace(0,1,n);n=int(.02*sr);x[-n:]*=np.linspace(1,0,n);return x
SES={'f1':(0,1.12),'f2':(1,1.12),'f3':(4,1.03)}
if __name__=='__main__':
    T=tts();L=liste();print(len(L),flush=True)
    for v in sys.argv[1:]:
        os.makedirs('o/'+v,exist_ok=True);sid,sp=SES[v]
        for k in L:
            f=f'o/{v}/{zlib.crc32(k.encode()):08x}.npy'
            if os.path.exists(f):continue
            
            for d in range(6):
                m=metin(k)
                if d%2:m=m.rstrip(',.')+'.'
                a=gen(T,m,sid,[10,10,8,8,12,12][d],sp);z=np.array(a.samples,dtype=np.float32)
                if len(z) and np.abs(z).max()>.05:break
                print('sessiz',v,k,d,flush=True)
            np.save(f,kirp(z,a.sample_rate))
        print(v,'bitti',flush=True)
