"""Hela kedjan som i ett riktigt samtal: Robins inspelade repliker strömmas i realtid till appen (/face/lyssna och
/api/listen), och tiden mäts från att han slutar prata tills svaret hörs. Taltolk, turslut, minne, hjärnan som svarar
i förväg, röst och ansikte körs samtidigt, som i verkligheten.

Krävs före varje merge till main som rör appen, hjärnan, rösten, ansiktet eller taltolken (CLAUDE.md):
    $env:TWIN_TORRPROV = '1'   (i terminalen där appen startas, sedan start_tvillingen.ps1)
    LEV=1 PYTHONUTF8=1 brain/.venv/Scripts/python.exe twin/eval/hel_kedja.py <namn> 26
Kör tre gånger (olika namn) och jämför medianen av de tre körningarna med twin/eval/hel_referens.json:
    brain/.venv/Scripts/python.exe twin/eval/hel_kedja.py --jamfor <namn1> <namn2> <namn3>
En enda körning räcker inte: samma inställning gav 0,504, 0,594 och 0,551 s i medianen 2026-12-11.
Inspelningarna (twin/voice/samtal) finns bara lokalt.
Spara en ny referens med HEL_SPARA_REFERENS=1 när en förbättring är verifierad."""
import base64,glob,http.client,json,random,sys,time,uuid,wave
from pathlib import Path
import numpy as np
import os
ROT=Path(__file__).resolve().parents[1]  # twin/
REF=Path(__file__).with_name("hel_referens.json")
def _hors(namn):  # replik -> "hörs" i en sparad körning, bara hela turer (som nedan)
    ut=[json.loads(r) for r in (ROT/"private"/"turslut_sv"/f"hel_{namn}.jsonl").read_text(encoding="utf-8").splitlines() if r.strip()]
    return {d["text"]:x for d in ut if d.get("av") and d["ljud"]>=d["slut"]-.05 and (x:=d.get("hors")) is not None}
def _p(namn,bara=None):  # p50 och p75; bara = repliker som ska räknas (samma som i referensen)
    h=_hors(namn); y=sorted(v for t,v in h.items() if bara is None or t in bara)
    return y[len(y)//2],y[int(len(y)*.75)]
if len(sys.argv)>2 and sys.argv[1]=="--jamfor":  # medianen av flera körningar mot referensen (regeln i CLAUDE.md)
    r=json.loads(REF.read_text(encoding="utf-8"))
    # Samma repliker som i referensens körning: en replik som bara kom med i den ena (t.ex. "Hallå!", 0,9 s, som
    # avbröts i referensen O1) flyttar annars p75 med 0,04 s fast varje replik är lika snabb (2026-12-11).
    try: bara=set(_hors(r["namn"])); r={**r,**dict(zip(("p50","p75"),_p(r["namn"],bara)))}
    except FileNotFoundError: bara=None
    if bara: bara&=set.intersection(*[set(_hors(n)) for n in sys.argv[2:]]); r={**r,**dict(zip(("p50","p75"),_p(r["namn"],bara)))}
    P=[_p(n,bara) for n in sys.argv[2:]]
    if bara: print(f"  {len(bara)} repliker som är hela i alla körningar och i referensen")
    for n,(a,b) in zip(sys.argv[2:],P): print(f"  {n}: p50 {a:.3f} p75 {b:.3f}")
    m50=float(np.median([a for a,_ in P])); m75=float(np.median([b for _,b in P])); ok=m50-r["p50"]<=.03 and m75-r["p75"]<=.03
    print(f"  median av {len(P)} körningar mot {r['namn']} ({r['datum']}): p50 {m50:.3f} ({m50-r['p50']:+.3f}), p75 {m75:.3f} ({m75-r['p75']:+.3f}) -> {'GODKÄND' if ok else 'SÄMRE, ingen merge förrän orsaken är hittad'}")
    sys.exit(0 if ok else 1)
namn,N=sys.argv[1],int(sys.argv[2]); KORT=len(sys.argv)>4; EXTRA=sys.argv[3] if len(sys.argv)>3 else ""
ROT=Path(__file__).resolve().parents[1]  # twin/
def las(f):
    with wave.open(str(f)) as h: return h.getframerate(),np.frombuffer(h.readframes(h.getnframes()),np.int16)
def klipp(w,sr):
    x=w.astype(np.float32)/32768; m=sr//100; r=np.sqrt(np.convolve(x**2,np.ones(m)/m,"same")); e=np.flatnonzero(r>.12*np.percentile(r,95)); return w[max(0,e[0]-sr//50):e[-1]+1]
F=[f for f in sorted(glob.glob(str(ROT/"voice"/"samtal"/"*"/"*.wav"))) if Path(f).parent.name in {"2026-12-01","2026-12-03"}]; random.Random(0).shuffle(F)
import os,threading
def _storande():
    """Processer som tar grafikkortet bredvid tvillingen och gör mätningen ogiltig. 2026-12-11: 30 osynliga Edge från ett
    skärmdumpsskript låg kvar och halverade hjärnans fart under replikerna (0,55 -> 0,67 s)."""
    import subprocess
    ps=("$e=(Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | ? { $_.CommandLine -like '*--headless*' -and $_.CommandLine -notlike '*--type=*' }).Count;"
        r"$g=(Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum;"
        "'{0} {1:F0}' -f $e,$g.Sum")
    try: e,g=subprocess.run(["powershell","-NoProfile","-Command",ps],capture_output=True,text=True,timeout=30).stdout.split()
    except Exception: return
    if int(e) or float(g)>15: print(f"VARNING: {e} osynliga Edge och {g} % av kortet används redan innan mätningen. Stäng dem först.",flush=True)
_storande()
LEV=os.environ.get("LEV")=="1"
class Lev:
    """Webbläsarens levande ström: närvaro, lyssnande och kön av bilder (app.html/live.html), utan bilder på skärm."""
    def __init__(s,sid):
        s.sid,s.tn,s.p,s.flyg,s.tal,s.prat,s.slut,s.l=sid,0,[],False,False,False,False,threading.Lock(); s.c=http.client.HTTPConnection("127.0.0.1",8790,timeout=60); s.f=[]
        s.skicka(np.zeros(14400,np.int16)); threading.Thread(target=s.takt,daemon=True).start()
    def skicka(s,x):  # x: 24 kHz
        with s.l:
            s.p.append(x)
            if s.flyg: return
            s.flyg=True
        threading.Thread(target=s.kor,daemon=True).start()
    def kor(s):
        while True:
            with s.l:
                if not s.p: s.flyg=False; return
                x=np.concatenate(s.p); s.p=[]
            s.c.request("POST",f"/face/lyssna?sid={s.sid}&state=%7B%22c%22%3A0%7D&skw=1920&skh=1080&final=0",x.tobytes()); r=s.c.getresponse(); r.read(); n=int(r.getheader("X-Frames") or 0); k=int(r.getheader("X-K") or 0)
            if n and not s.tal:
                nu=time.perf_counter(); s.glapp=getattr(s,"glapp",0)+(max(0,nu+.03-s.tn) if s.tn else 0); st=max(s.tn,nu+.03); d=.04*(1.2 if st-nu<.35 else 1); s.f+=[(k+i,st+i*d) for i in range(n)]; s.tn=st+n*d
    def takt(s):
        while not s.slut:
            time.sleep(.2); a=s.tn-time.perf_counter()
            if not s.tal and not s.prat and a<.7: s.skicka(np.zeros(int(24*(400 if a<.35 else 200)),np.int16))
    def knu(s):
        nu=time.perf_counter(); return max([k for k,t in s.f if t<=nu],default=None)
    def tala(s,nu,fran=None):  # -> när första talpaketet börjar spelas
        s.tal=True; k=s.tn-nu; s.ko=k
        if fran is not None:
            s.hopp=fran-1-s.knu(); t=[t for a,t in s.f if a>=fran]
            if t: s.tn=max(t[0],nu+.031); return s.tn
        if k>.16: s.tn=nu+.12
        return max(s.tn,nu+.03)
T=[]
for f in F:
    sr,w=las(f)
    if len(w)/sr<9: T.append((Path(f).parent.name+"/"+Path(f).stem,sr,klipp(w,sr)))
T=T[:N]; c=http.client.HTTPConnection("127.0.0.1",8790,timeout=60); ut=[]
for n,sr,w in T:
    a=np.concatenate([np.zeros(sr//5,np.int16),w,np.zeros(int(sr*2.6),np.int16)]); slut=.2+len(w)/sr; bit=int(sr*2048/48000); sid=uuid.uuid4().hex[:12]; lev=Lev("l"+sid) if LEV else None; time.sleep(1.5 if LEV else 0); t0=time.perf_counter(); i=0; rad=[]; s={}
    while i<len(a):
        j=min(len(a),int((time.perf_counter()-t0)*sr)//bit*bit)
        if j<=i: time.sleep(.001); continue
        if lev:
            lev.prat=j/sr>.2; m=a[i:j]; x=np.interp(np.arange(0,len(m),sr/24000),np.arange(len(m)),m).astype(np.int16)
            if lev.prat: lev.skicka(x)
        c.request("POST",f"/api/listen?sid={sid}&sr={sr}&test=1&vem=robin{EXTRA}",a[i:j].tobytes(),{"Content-Type":"application/octet-stream"}); s=json.loads(c.getresponse().read()); i=j
        rad.append([round(time.perf_counter()-t0,3),s["state"],s.get("partial"),s.get("tystnad_ms")])
        if s["state"] in("done","noise"): break
    d={"fil":n,"slut":slut,"klar":time.perf_counter()-t0,"tyst":s.get("tystnad_ms"),"smart":s.get("smart_p"),"state":s["state"],"text":s.get("text"),"ljud":j/sr,"rad":[r for k,r in enumerate(rad) if not k or r[2]!=rad[k-1][2]]}
    if lev: lev.prat=False
    if s["state"]=="done":
        c.request("POST","/api/rt",json.dumps({"text":s["text"],"vem":"robin","frame":0,"test":True,"sprak":s.get("sprak"),"lyssna":sid,**({"lsid":lev.sid,"k_nu":lev.knu(),"skarm":{"w":1920,"h":1080}} if lev else {})}).encode(),{"Content-Type":"application/json"}); r=c.getresponse(); svar="";pk=[]
        for l in r:
            if KORT and len(pk)>=3: c.close(); break
            e=json.loads(l)
            if e["type"]=="av" and e.get("audio"):
                if "marks" in e: d["marks"]=e["marks"]
                x=np.abs(np.frombuffer(base64.b64decode(e["audio"]),np.int16)); hor=np.flatnonzero(x>500)
                if lev and not pk: d["spel"]=lev.tala(time.perf_counter(),e.get("k_fran"))-t0; d["hopp"]=getattr(lev,"hopp",None); d["ko"]=lev.ko
                pk.append([round(time.perf_counter()-t0,3),len(x)/e["sr"],hor[0]/e["sr"] if len(hor) else None])
            elif e["type"]=="text": svar+=e["delta"]
            elif e["type"]=="done": d["marks"]=e["marks"]
            elif e["type"]=="error": d["fel"]=e["message"]
        d.update(svar=svar,pk=pk)
        if pk:
            d["av"]=pk[0][0]-slut; t=pk[0][0]
            for p in pk:  # när det faktiskt hörs: tystnaden i början räknas in
                if p[2] is not None: d["hors"]=t+p[2]-slut+(d["spel"]-pk[0][0] if lev else 0); break
                t+=p[1]
            klocka=pk[0][0]+pk[0][1]; d["hack"]=0
            for p in pk[1:]:
                if p[0]>klocka: d["hack"]+=p[0]-klocka; klocka=p[0]
                klocka+=p[1]
    if lev: lev.slut=True; d["glapp"]=getattr(lev,"glapp",0)
    ut.append(d); time.sleep(.8)
(ROT/"private"/"turslut_sv"/f"hel_{namn}.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in ut),encoding="utf-8")
h=[d for d in ut if d.get("av") and d["ljud"]>=d["slut"]-.05]; q=lambda k:(lambda y:f"p50 {y[len(y)//2]:.3f} p75 {y[int(len(y)*.75)]:.3f} p90 {y[int(len(y)*.9)]:.3f} medel {sum(y)/len(y):.3f}")(sorted(x for d in h if (x:=k(d)) is not None))
print(namn,"turer",len(ut),"hela",len(h),"för tidigt avslutade",sum(d["state"]=="done" and d["ljud"]<d["slut"]-.05 for d in ut),"fel",sum("fel" in d for d in ut),"| hack",round(sum(d["hack"] for d in h),2),"s i",sum(d["hack"]>.02 for d in h))
print("  turen klar ",q(lambda d:d["klar"]-d["slut"])); print("  ljud fram  ",q(lambda d:d["av"])); print("  hörs       ",q(lambda d:d.get("hors")))
M={}
for d in ut:
    m=d.get("marks",{}); g=lambda k:f"{m[k]:6.2f}" if k in m else "     -"
    print(f"  {'TIDIG' if d['state']=='done' and d['ljud']<d['slut']-.05 else '     '} klar {d['klar']-d['slut']:.2f} tyst {d['tyst']} smart {d['smart']} | fore{g('spek_fore_s')} ljudfore{g('spek_rost_s')} [lås{g('spek_las')} llm{g('spek_llm_forsta_bit')} fras{g('spek_fras')} r1{g('spek_r1')} r06{g('spek_r06')}] rost{g('first_audio')} ansikte{g('first_face_call')} av{g('first_av')} | hörs {d.get('hors') or -1:.2f} {d['text']}")
for d in h:
    for k,v in d.get("marks",{}).items(): M.setdefault(k,[]).append(v)
print("  ",{k:round(sorted(v)[len(v)//2],3) for k,v in M.items() if not k.startswith("hj_h_")})

if LEV: print("  kö före tal",q(lambda d:d.get("ko")),"| spelstart efter paketet",q(lambda d:d["spel"]-d["pk"][0][0]))
if LEV: print("  bilder mellan visad och talets start (0 = exakt):",sorted(d["hopp"] for d in h if d.get("hopp") is not None),"utan",sum(d.get("hopp") is None for d in h))
if LEV: print("  stopp i lyssnarbilderna (s):",round(sum(d["glapp"] for d in ut),2),"i",sum(d["glapp"]>.01 for d in ut),"turer")

# Jämförelse med referensen: medianen eller p75 för "hörs" får inte bli mer än 0,03 s sämre
y=sorted(x for d in h if (x:=d.get("hors")) is not None); nu={"p50":round(y[len(y)//2],3),"p75":round(y[int(len(y)*.75)],3),"n":len(ut)}
REF=Path(__file__).with_name("hel_referens.json")
if os.environ.get("HEL_SPARA_REFERENS")=="1":
    REF.write_text(json.dumps({**nu,"namn":namn,"datum":time.strftime("%Y-%m-%d %H:%M")},ensure_ascii=False,indent=1)+chr(10),encoding="utf-8"); print("  referens sparad:",nu)
elif REF.exists():
    r=json.loads(REF.read_text(encoding="utf-8")); d50,d75=nu["p50"]-r["p50"],nu["p75"]-r["p75"]
    ok=d50<=.03 and d75<=.03
    print(f"  mot referensen {r['namn']} ({r['datum']}): p50 {nu['p50']:.3f} ({d50:+.3f}), p75 {nu['p75']:.3f} ({d75:+.3f}) -> {'GODKÄND' if ok else 'SÄMRE, ingen merge förrän orsaken är hittad'}")
