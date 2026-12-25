/* Türkçe konuşma: Piper (VITS) ses modelleri "fettah" ve "fahrettin" (CC0, Nabu Casa ses verisi),
   onnxruntime-web 1.17.3 (MIT), Türkçe okuma kuralları okuma.js içinde. Her şey cihazda çalışır, dışarı ses gitmez. */
self.window=self;importScripts('ort.js','okuma.js');
(()=>{
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=self.location.href.replace(/[^/]*$/,'');
let H=null;const S={};
const get=async(v,say)=>{const r=await fetch(v+'.onnx');if(!r.ok)throw Error('model '+r.status);const n=18.7e6,p=[];let k=0;const d=r.body.getReader();for(;;){const{done,value}=await d.read();if(done)break;p.push(value);k+=value.length;say(Math.min(1,k/n))}const a=new Uint8Array(k);let i=0;for(const x of p){a.set(x,i);i+=x.length}return a};
const ses=v=>S[v]||(S[v]=get(v,o=>postMessage({yuk:v,o})).then(a=>ort.InferenceSession.create(a.buffer,{executionProviders:['wasm']})).then(s=>{postMessage({hazir:v});return s}));
async function konus(t,v,hiz){H=H||await(await fetch('harf.json')).json();const ph=OKU.oku(t),son=/[.?!]$/.test(ph)?'':'.';const id=[1,0];for(const c of ph+son)if(H[c]!==undefined)id.push(H[c],0);id.push(2);
 const s=await ses(v),I=(a,d)=>new ort.Tensor('int64',BigInt64Array.from(a.map(BigInt)),d),r=await s.run({input:I(id,[1,id.length]),input_lengths:I([id.length],[1]),scales:new ort.Tensor('float32',Float32Array.from([.75,hiz,.9]),[3])});
 const o=r[s.outputNames[0]].data,a=new Float32Array(o.length);let m=.01;for(const x of o)m=Math.max(m,Math.abs(x));for(let i=0;i<o.length;i++)a[i]=o[i]/m*.92;return[a,ph]}
let q=Promise.resolve();
self.onmessage=e=>{const d=e.data;if(d.yukle){q=q.then(()=>konus('Buyur.',d.yukle,1)).then(()=>postMessage({acik:d.yukle}),x=>postMessage({hata:String(x),v:d.yukle}));return}
 q=q.then(()=>konus(d.t,d.v,d.hiz)).then(([a,ph])=>postMessage({n:d.n,a,ph},[a.buffer]),x=>postMessage({n:d.n,hata:String(x)}))};
})();
