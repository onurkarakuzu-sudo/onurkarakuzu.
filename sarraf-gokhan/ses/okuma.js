/* Türkçe okuma: yazıdan sese (IPA). Türkçe yazıldığı gibi okunduğu için kuralla yapılır. */
(()=>{
const U='aeıioöuü',BACK='aıou',BIR=['','bir','iki','üç','dört','beş','altı','yedi','sekiz','dokuz'],ON=['','on','yirmi','otuz','kırk','elli','altmış','yetmiş','seksen','doksan'];
const say=n=>{n=Math.floor(n);if(!n)return'sıfır';const u=n=>{const y=Math.floor(n/100),o=[];if(y)o.push(y>1?BIR[y]+' yüz':'yüz');const k=n%100;if(k>9)o.push(ON[Math.floor(k/10)]);if(k%10)o.push(BIR[k%10]);return o.join(' ')};const r=[];for(const[b,a]of[[1e12,'trilyon'],[1e9,'milyar'],[1e6,'milyon'],[1e3,'bin']])if(n>=b){const k=Math.floor(n/b);r.push(b===1e3&&k===1?a:u(k)+' '+a);n%=b}if(n)r.push(u(n));return r.join(' ')};
const yaz=t=>t.replace(/\bTL\b|₺/g,'lira').replace(/%\s?(?=\d)/g,'yüzde ').replace(/\bUSD\b/g,'dolar').replace(/\bCHF\b/g,'frank').replace(/\bgr\b/g,'gram').replace(/\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?/g,m=>{const[a,b]=m.replace(/\./g,'').split(',');return ' '+say(+a)+(b&&+b?' virgül '+(b.match(/^0+/)?'sıfır ':'')+say(+b):'')+' '}).replace(/["“”()]/g,' ').replace(/\s+/g,' ').trim();
const C={b:'b',c:'dʒ',ç:'tʃ',d:'d',f:'f',g:'ɡ',h:'h',j:'ʒ',k:'k',m:'m',n:'n',p:'p',s:'s',ş:'ʃ',t:'t',v:'v',y:'j',z:'z',w:'v',x:'ks',q:'k'};
function kel(w){w=w.replace(/â/g,'a').replace(/î/g,'i').replace(/û/g,'u');const n=w.length,v=i=>i>=0&&i<n&&U.includes(w[i]);let last=-1;for(let i=0;i<n;i++)if(v(i))last=i;let o='';
 for(let i=0;i<n;i++){const c=w[i],a=w[i+1];
  if(v(i)){const son=i===n-1,acik=!son&&(v(i+1)||(v(i+2)||a===w[i+2]&&!'lmn'.includes(a))&&a!=='ğ'||a==='ğ'&&BACK.includes(c)),nx=w[i+1];let p;
   if(c==='a')p='a';else if(c==='ı')p='ɯ';else if(c==='e')p=son?'ɛ':acik||nx==='ğ'?'e':'lmn'.includes(nx)?'æ':'ɛ';else if(c==='i')p=acik||nx==='ğ'&&v(i+2)?'i':'ɪ';else if(c==='o')p=acik?'o':'ɔ';else if(c==='u')p=acik?'u':'ʊ';else if(c==='ö')p='œ';else p=nx==='ğ'?'ø':acik?'y':'ø';
   let st=i===last;if(a==='ğ'&&w[i+2]===c&&!'ei'.includes(c)){st=st||i+2===last;o+=(st?'ˈ':'')+p+'ː';i+=2;continue}
   o+=(st?'ˈ':'')+p;continue}
  if(c==='ğ'){o+='ei'.includes(w[i-1])?'j':'ː';continue}
  if(c==='r'){o+=v(i+1)&&(v(i-1)||w[i-1]==='ğ')?'ɾ':'r';continue}
  if(c==='l'){const q=v(i+1)?w[i+1]:w.slice(0,i).split('').reverse().find(x=>U.includes(x))||'e';o+=BACK.includes(q)?'ɫ':'l';continue}
  if(c==='g'&&i===0&&'eiöü'.includes(a)){o+='ɟ';continue}
  if(c===a&&!'lmn'.includes(c)&&C[c]){o+=C[c]+'ː';i++;continue}
  o+=C[c]||''}
 return o}
const oku=t=>yaz(t).toLocaleLowerCase('tr-TR').replace(/i̇/g,'i').replace(/['’]/g,'').replace(/[a-zçğıöşüâîû]+/g,kel).replace(/[^\p{L}ˈː ,.!?;:-]/gu,' ').replace(/-/g,' ').replace(/\s+/g,' ').trim();
self.OKU={oku,yaz}})();
