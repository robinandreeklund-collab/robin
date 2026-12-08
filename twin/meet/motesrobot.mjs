// Mötesroboten: tvillingen går med i ett Google Meet-möte som gäst ("Robin (AI)") och pratar med sitt ansikte och sin röst.
//
//   node twin/meet/motesrobot.mjs <möteslänk> [--vem penelope] [--namn "Robin (AI)"]
//
// Startar en egen Chrome (egen profil i brain/data/meet_chrome, ingen inloggning), injicerar sida.js före Meets kod
// (kamera = ansiktet, mikrofon = rösten, mötesljudet ut), fyller i namnet och ber om att få gå med. Någon i mötet
// släpper in. Sedan: mötesljudet -> /api/listen (Whisper, test=1: sparas aldrig för röstträning) -> /api/rt med
// kanal=meet (inga verktyg) -> ljud och bilder tillbaka in i sidan. Kräver webbappen (8790) med ansikte och röst.
// Bara Node 24 (inbyggd WebSocket och fetch) och Chrome; inga paket.
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { readFileSync, mkdirSync, appendFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomUUID } from 'node:crypto';
import { natRad, natSumma } from './natrad.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '..', '..');
const argv = process.argv.slice(2);
const flagga = (n, d) => { const i = argv.indexOf('--' + n); return i >= 0 ? argv[i + 1] : d; };
const URL_MOTE = argv.find((a) => /^https?:\/\//.test(a));
// Publik som standard: främlingar i ett möte får aldrig familjen (servern tvingar det också för kanalen meet)
const VEM = (flagga('vem', 'publik') || 'publik').toLowerCase();
const NAMN = flagga('namn', 'Robin (AI)');
const SERVER = flagga('server', 'http://127.0.0.1:8790');
const SPRAK = flagga('sprak', 'auto');  // språket avgörs per yttrande (sv/en/de); eller låst: sv, en, de
const SPEK = !argv.includes('--utan-spek');  // spekulativ start: hjärnan börjar räkna under pausen (server.py, Spek)
const PORT = Number(flagga('port', '9333'));
const TEST = argv.includes('--test');   // testsidan (test_mote.mjs): ingen anslutningsdialog
const CHROME = flagga('chrome', 'C:/Program Files/Google/Chrome/Application/chrome.exe');
if (!URL_MOTE) { console.error('Ange möteslänken: node twin/meet/motesrobot.mjs https://meet.google.com/abc-defg-hij'); process.exit(1); }

const logg = (...a) => console.log(new Date().toTimeString().slice(0, 8), ...a);
const vila = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------- Chrome och DevTools-protokollet ----------------
const profil = join(REPO, 'brain', 'data', 'meet_chrome');
mkdirSync(profil, { recursive: true });
const chrome = spawn(CHROME, [
  `--remote-debugging-port=${PORT}`, `--user-data-dir=${profil}`, '--lang=en-US', '--no-first-run',
  '--no-default-browser-check', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
  '--autoplay-policy=no-user-gesture-required', ...(argv.includes('--hogtalare') ? [] : ['--mute-audio']), '--disable-background-timer-throttling',  // --mute-audio: tyst i högtalarna, annars hördes mötet dubbelt på datorn (Robin 2026-12-07)
  '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', '--window-size=1280,860',
  'about:blank'], { stdio: 'ignore' });
chrome.on('exit', () => { logg('Chrome stängdes'); process.exit(0); });
// Hela Chrome-trädet: barnprocesserna låg annars kvar och tog profilen, så nästa start lämnade över och stängdes direkt
const stangChrome = () => { try { spawn('taskkill', ['/F', '/T', '/PID', String(chrome.pid)], { stdio: 'ignore' }); } catch { /* redan stängd */ } };
process.on('SIGINT', () => { stangChrome(); setTimeout(() => process.exit(0), 500); });
process.on('SIGTERM', () => { stangChrome(); setTimeout(() => process.exit(0), 500); });

let mal = null;
for (let i = 0; i < 60 && !mal; i++) {
  try { mal = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find((t) => t.type === 'page'); } catch { /* startar */ }
  if (!mal) await vila(500);
}
if (!mal) { logg('Fick ingen kontakt med Chrome'); chrome.kill(); process.exit(1); }
const ws = new WebSocket(mal.webSocketDebuggerUrl);
await new Promise((r, f) => { ws.onopen = r; ws.onerror = f; });
let nid = 0;
const vantar = new Map();
const lyssnare = [];
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && vantar.has(d.id)) { const { r, f } = vantar.get(d.id); vantar.delete(d.id); d.error ? f(new Error(d.error.message)) : r(d.result); }
  else if (d.method) for (const l of lyssnare) l(d.method, d.params);
};
const cdp = (method, params = {}) => new Promise((r, f) => { const id = ++nid; vantar.set(id, { r, f }); ws.send(JSON.stringify({ id, method, params })); });
const kor = async (uttryck) => {
  const r = await cdp('Runtime.evaluate', { expression: uttryck, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};

await cdp('Page.enable');
await cdp('Runtime.enable');
await cdp('Runtime.addBinding', { name: '__tvillingUt' });
// Whiteboarden (mattehjälpen) ritas med appens egen kod (app.html), så att tavlan i mötet blir exakt som i appen.
// Meets CSP stoppar annars SVG-bilden som ritas in i kameran (data:-bild), därför setBypassCSP.
function tavlaKod() {
  const html = readFileSync(join(REPO, 'twin', 'app', 'app.html'), 'utf8');
  const a = html.indexOf("  const NS = 'http://www.w3.org/2000/svg';"), b0 = html.indexOf('function visaUttryck', a);
  const m = /\r?\n  \}\r?\n/.exec(html.slice(b0)), b = m ? b0 + m.index + m[0].length : -1;
  if (a < 0 || b0 < 0 || b < 0) { logg('obs: hittade inte tavlans kod i app.html, ingen tavla i mötet'); return ''; }
  const block = html.slice(a, b).replace("$('tavlaRubrik').innerHTML = '';", "$('tavlaRubrik').replaceChildren();");
  return 'window.__tavlaFabrik = function ($, tavlaVisaUt) {\n' + block +
    '\nfunction tavlaVisa() { tavlaVisaUt(); }\nfunction tavlaDolj() {}\nreturn visaTavla;\n};\n';
}
await cdp('Page.setBypassCSP', { enabled: true });
await cdp('Page.addScriptToEvaluateOnNewDocument', { source: `window.__textning = ${argv.includes('--textning')};
` + tavlaKod() + readFileSync(join(HERE, 'natstat.js'), 'utf8') + '\n' + readFileSync(join(HERE, 'sida.js'), 'utf8') });

// Nätstatistiken (natstat.js): var tionde sekund en rad i loggen och i twin/private/demo/natstat/robot_<tid>.jsonl
// (studieguide-analys-2026-12-07.md, steg 0: uppstår Meets frysningar hos oss eller i nätet?)
const NATDIR = join(REPO, 'twin', 'private', 'demo', 'natstat');
mkdirSync(NATDIR, { recursive: true });
const natFil = join(NATDIR, `robot_${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '')}.jsonl`);
const natRader = [];
setInterval(async () => {
  const r = await kor('window.__natStat ? __natStat.las() : null').catch(() => null);
  if (!r || (!r.ut && !r.in)) return;
  natRader.push(r); appendFileSync(natFil, JSON.stringify(r) + '\n');
  logg('nät:', natRad(r));
}, 10000);
const natSlut = () => { if (natRader.length) logg('nät, hela körningen:', JSON.stringify(natSumma(natRader))); };
process.on('exit', natSlut);

// ---------------- tomgångsbilderna (600 px JPEG ur ansiktsserverns loop) ----------------
async function idleBilder() {
  const ff = spawn('ffmpeg', ['-nostdin', '-loglevel', 'error', '-i', `${SERVER}/face/idle.mp4`, '-vf', 'scale=600:600',
    '-q:v', '4', '-f', 'image2pipe', '-c:v', 'mjpeg', 'pipe:1']);
  const delar = [];
  for await (const d of ff.stdout) delar.push(d);
  const allt = Buffer.concat(delar), bilder = [];
  let s = allt.indexOf(Buffer.from([0xff, 0xd8]));
  while (s >= 0) {
    const e = allt.indexOf(Buffer.from([0xff, 0xd9]), s + 2);
    if (e < 0) break;
    bilder.push(allt.subarray(s, e + 2).toString('base64'));
    s = allt.indexOf(Buffer.from([0xff, 0xd8]), e + 2);
  }
  return bilder;
}
const idleP = idleBilder();

// ---------------- turerna ----------------
let sid = randomUUID(), skickar = Promise.resolve(), tur = false, klarCb = null;
// Avbrott (research/som-en-riktig-manniska B1): medan tvillingen pratar går mötesljudet till en egen lyssning.
// Pratar någon i minst 0,7 s och det inte bara är "mm", "yeah" eller "okay", tystnar han direkt, historiken får bara
// det som hann sägas, och samma lyssning fortsätter: det personen säger blir nästa fråga.
let avbrytSid = null, avbrytCtl = null, avbruten = false, sagtNu = '';
// Fortsättning: pausade personen mitt i frågan ("Any last words before I hang up, Robin? ... Or whoever you are.")
// hann han börja svara och blev avbruten av resten av frågan. Avbryts han inom FORTS_MS, eller innan mer än
// reaktionen hunnit höras, är det nya en fortsättning: båda delarna blir en fråga (repetition 10, 2026-12-06).
let fragaNu = '', fragaT = 0, fortsattning = null;
const FORTS_MS = 3500;
const AVBRYT_TAL_S = 0.5;  // "mm", "yeah", "okay" är kortare än så (och filtreras på text när den finns)
// Eko: hör han sin egen röst (testsidan, där mötet och roboten är samma sida, eller högtalare i ett rum) ska det aldrig
// räknas som ett avbrott. I testläget krävs därför igenkänd text som inte liknar det han själv säger; i Meet (som
// aldrig skickar tillbaka ens egen röst) räcker 0,7 s tal, så att han tystnar fort.
const ordOf = (t) => t.toLowerCase().replace(/[^a-zåäöüß0-9 ]/g, ' ').split(/\s+/).filter((w) => w.length > 1);
function liknarEget(del) {
  const a = ordOf(del), b = new Set(ordOf(sagtNu));
  return a.length > 0 && a.filter((w) => b.has(w)).length / a.length >= 0.6;
}
lyssnare.push((metod, p) => {
  if (metod === 'Runtime.bindingCalled' && p.name === '__tvillingUt') {
    const m = JSON.parse(p.payload);
    if (m.typ === 'ljud' && tur && avbrytSid) {
      const pcm = Buffer.from(m.b64, 'base64'), s = avbrytSid;
      skickar = skickar.then(() => avbrottIn(pcm, s)).catch((e) => logg('avbrott:', e.message));
    } else if (m.typ === 'ljud' && !tur) {
      const pcm = Buffer.from(m.b64, 'base64');
      levLjud.push(till24(pcm));
      if (levLjud.length > 5) levLjud.splice(0, levLjud.length - 5);  // högst ~1 s i väntan
      skickar = skickar.then(() => ljudIn(pcm, sid)).catch((e) => logg('lyssna:', e.message));
    }
    else if (m.typ === 'klar') { if (klarCb) { const c = klarCb; klarCb = null; c(); } }
    else if (m.typ === 'logg') logg('sidan:', m.text);
  } else if (metod === 'Runtime.consoleAPICalled' && p.type === 'error') {
    const t = (p.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
    if (/tvilling/i.test(t)) logg('sidan (fel):', t.slice(0, 200));
  }
});

async function ljudIn(pcm, minSid) {
  if (tur || minSid !== sid) return;
  const r = await fetch(`${SERVER}/api/listen?sid=${minSid}&sr=16000&test=1&sprak=${SPRAK}${SPEK ? `&spek=1&vem=${encodeURIComponent(VEM)}&kanal=meet` : ''}`, { method: 'POST', body: pcm });
  const st = await r.json();
  if (minSid !== sid || tur) return;
  if (st.state === 'noise') sid = randomUUID();
  else if (st.state === 'done' && st.text) {
    sid = randomUUID();
    if (bara_instammer(st.text)) { logg(`hörde "${st.text}" (instämmer, svarar inte)`); return; }
    svara(st.text, st.sprak).catch((e) => { logg('svar:', e.message); slappTur(); });
  }
}

async function avbrottIn(pcm, s) {
  if (!tur || s !== avbrytSid) return;
  const r = await fetch(`${SERVER}/api/listen?sid=${s}&sr=16000&test=1&sprak=${SPRAK}`, { method: 'POST', body: pcm });
  const st = await r.json();
  if (!tur || s !== avbrytSid) return;
  if (st.state === 'noise') { avbrytSid = randomUUID(); return; }  // bara brus: ny lyssning, han pratar vidare
  const del = (st.partial || st.text || '').trim();
  const instammer = del && bara_instammer(del);
  if (st.state === 'done' && instammer) { logg(`hörde "${del}" medan han pratade (instämmer, fortsätter)`); avbrytSid = randomUUID(); return; }
  const eko = del && liknarEget(del);
  if (eko) return;
  const snabb = !TEST && st.state === 'listening' && st.tal_s >= AVBRYT_TAL_S && !instammer;
  const medText = st.state === 'listening' && st.tal_s >= AVBRYT_TAL_S && ordOf(del).length >= 2 && !instammer;
  if (snabb || medText || (st.state === 'done' && del)) {
    const t0 = Date.now();
    avbruten = true; avbrytSid = null;
    try { avbrytCtl.abort(); } catch { /* */ }
    const r2 = await kor('__tvilling.avbryt()').catch(() => ({ sagt: '' }));
    await kor('__tvilling.horUnderTal(false)').catch(() => {});
    const baraReaktion = !(r2.sagt || '').replace(/^[^.!?…]*(\.\.\.|…)\s*/, '').trim();
    fortsattning = (Date.now() - fragaT < FORTS_MS || baraReaktion) && fragaNu ? { text: fragaNu, t: Date.now() } : null;
    logg(`avbruten efter ${Date.now() - t0} ms (${st.tal_s ?? '?'} s tal: "${del}"); hann säga: "${(r2.sagt || '').slice(0, 80)}"`);
    fetch(`${SERVER}/api/avbruten`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vem: VEM, kanal: 'meet', sagt: r2.sagt || '' }) }).catch(() => {});
    tur = false; klarCb = null;
    await kor('__tvilling.lyssna(true)').catch(() => {});
    if (st.state === 'done' && del) { sid = randomUUID(); svara(del, st.sprak).catch((e) => { logg('svar:', e.message); slappTur(); }); }
    else sid = s;  // samma lyssning fortsätter: när personen är klar blir det nästa fråga
  }
}

// "Okej.", "Jaha.", "Mm." efter ett svar är att lyssna, inte en fråga: förut återberättade han då hela förra svaret.
// Ett ensamt ord som inte är en hälsning är oftast fel hört ("Arkivet.") och besvaras inte heller.
const INSTAMMER = /^(okej|ok|okej då|jaha|aha|ah|mm+|mhm|hm+|ja|jaa|ja ja|japp|jo|nej|nä|jaså|varsågod|tack|tack så mycket|precis|absolut|bra|vad bra|snyggt|kul|ok då|visst|okay|yeah|yes|yep|right|sure|great|cool|nice|thanks|thank you|wow|i see|got it|makes sense|(that )?sounds (great|good|nice)|awesome|perfect|interesting)$/i;
const HALSNING = /^(hej|hejsan|hallå|tjena|tjenare|hejhej|god morgon|godmorgon)$/i;
// "Okej, jag förstår dig." gav ett nytt svar om samma sak (sommaren 2018 två gånger): förstå och hålla med räknas också
const FORSTAR = /^((okej|ok|ja|jaha|aha|mm|jo|men|ah) )*(jag förstår( dig)?|förstår|(det )?låter (bra|kul|skönt|härligt)|vad (bra|kul|skönt)|precis|det stämmer|ja precis|absolut|okej då)$/i;
function bara_instammer(text) {
  const t = text.replace(/<\|[^|]*\|>/g, ' ').toLowerCase().replace(/[.!?,…]/g, '').replace(/\s+/g, ' ').trim();
  if (!t || INSTAMMER.test(t) || FORSTAR.test(t)) return true;
  return t.split(' ').length === 1 && !HALSNING.test(t);
}

// ---------------- levande närvaro (Avatar Forcing lyssnarström, som appens lyssnarläge) ----------------
// Tomgångsloopen var nästan stilla. Lyssnarströmmen ritas live: han andas, blinkar, tittar, reagerar på ansiktet han
// ser (en stillbild av den man pratar med ungefär varannan sekund) och på rösten, och talet fortsätter i samma ström.
const LSID = 'm' + randomUUID().replace(/-/g, '').slice(0, 12);
let levLjud = [], levPagar = null, levState = 0, levFel = 0, levFelTot = 0, levBild = 0, levIgang = false;
function till24(pcm16k) {  // 16 kHz -> 24 kHz (linjärt), PCM16
  const x = new Int16Array(pcm16k.buffer, pcm16k.byteOffset, pcm16k.length >> 1), n = Math.floor(x.length * 3 / 2), y = new Int16Array(n);
  for (let i = 0; i < n; i++) { const p = i * 2 / 3, j = Math.floor(p), f = p - j; y[i] = (x[j] ?? 0) * (1 - f) + (x[j + 1] ?? x[j] ?? 0) * f; }
  return Buffer.from(y.buffer);
}
function packaUpp(buf) {  // [antal][längd][jpeg]... -> base64-lista
  const n = buf.readUInt32LE(0), ut_ = []; let o = 4;
  for (let i = 0; i < n; i++) { const L = buf.readUInt32LE(o); o += 4; ut_.push(buf.subarray(o, o + L).toString('base64')); o += L; }
  return ut_;
}
async function levSteg() {
  if (tur || levPagar || levFel > 5) return;
  const ahead = await kor('__tvilling.ahead()').catch(() => 1);
  if (ahead >= 0.7) return;
  const q = `sid=${LSID}&state=${encodeURIComponent(JSON.stringify({ c: levState }))}&skw=720&skh=720`;
  levPagar = (async () => {
    if (Date.now() - levBild > 2000) {  // hans blick och min följer ansiktet han ser
      levBild = Date.now();
      const b = await kor('__tvilling.bild()').catch(() => null);
      if (b) await fetch(`${SERVER}/face/lyssna?${q}`, { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: Buffer.from(b, 'base64') }).catch(() => {});
    }
    // bara det senaste ljudet (0,6 s): allt som samlats under ett fel skickades förut på en gång, och 20 s ljud gav
    // 600 bilder och 4,5 s arbete, över proxyns gräns (503), varpå ännu mer samlades
    let pcm = Buffer.concat(levLjud); levLjud = [];
    if (pcm.length > 24000 * 2 * 0.6) pcm = pcm.subarray(pcm.length - 24000 * 2 * 0.6);
    if (!pcm.length) pcm = Buffer.alloc(Math.round(24000 * (ahead < 0.35 ? 0.4 : 0.2)) * 2);  // tyst: andas och tittar
    const r = await fetch(`${SERVER}/face/lyssna?${q}&final=0`, { method: 'POST', body: pcm });
    if (!r.ok) throw new Error('lyssnarströmmen svarade ' + r.status);
    const bilder = packaUpp(Buffer.from(await r.arrayBuffer()));
    if (bilder.length && !tur) {
      await kor(`__tvilling.pushLev(${JSON.stringify(bilder)})`);
      if (!levIgang) { levIgang = true; logg('levande närvaro igång (lyssnarströmmen)'); }
    }
    levFel = 0;
  })().catch((e) => {
    levFel++; levFelTot++;
    if (levFelTot <= 3) logg('lyssnarströmmen:', e.message);
    if (levFel === 6) logg('lyssnarströmmen fungerar inte, tomgångsloopen tar över:', e.message);
  })
    .finally(() => { levPagar = null; });
}

function slappTur() { tur = false; sid = randomUUID(); kor('__tvilling.lyssna(true)').catch(() => {}); }

let senBild = null;
let dov = false;
async function svara(text, sprak = null) {
  if (dov) { logg(`döv, svarar inte: "${text}"`); slappTur(); return; }
  tur = true;
  if (fortsattning && Date.now() - fortsattning.t < 15000) { text = fortsattning.text.replace(/\s+$/, '') + ' ' + text; logg('fortsättning på frågan, slås ihop'); }
  fortsattning = null; fragaNu = text; fragaT = Date.now();
  avbruten = false; avbrytCtl = new AbortController(); avbrytSid = randomUUID(); sagtNu = '';
  await kor('(__tvilling.lyssna(false), __tvilling.horUnderTal(true), __tvilling.nyTur(), __tvilling.rit(), 1)');  // ett anrop i stället för fyra
  logg(`hörde${sprak && sprak !== 'sv' ? ' (' + sprak + ')' : ''}: "${text}"`);
  const t0 = Date.now();
  if (levPagar) await levPagar;  // lyssnarbilder som redan är på väg ska ligga före talet
  const frame = levIgang ? null : await kor('__tvilling.frys()');
  // stillbild av den man pratar med (bara i minnet); hjärnan tittar på den när frågan gäller att se ("ser du mig?")
  // (den senaste bilden från var-sekund-fångsten duger: en ny fångst kostade 30-60 ms av varje svar)
  const bild = senBild && Date.now() - senBild.t < 1300 ? senBild.b : await kor('__tvilling.bild()').catch(() => null);
  let res;
  try { res = await fetch(`${SERVER}/api/rt`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: avbrytCtl.signal,
    body: JSON.stringify({ text, vem: VEM, ...(levIgang ? { lsid: LSID } : { frame }), kanal: 'meet', skarm: { w: 720, h: 720 }, ...(bild ? { bild } : {}), ...(sprak ? { sprak } : {}) }),
  }); } catch (e) { if (avbruten) return; throw e; }
  const las = res.body.getReader(), dek = new TextDecoder();
  let buf = '', forsta = null, svar = '', resume = 0, tider = {};
  const klar = new Promise((r) => { klarCb = r; });
  for (;;) {
    let value, done;
    try { ({ value, done } = await las.read()); } catch (e) { if (avbruten) return; throw e; }
    if (avbruten) return;
    if (done) break;
    buf += dek.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const rad = buf.slice(0, i); buf = buf.slice(i + 1);
      if (!rad) continue;
      const ev = JSON.parse(rad);
      if (ev.type === 'av') {
        forsta ??= Date.now() - t0;
        if (ev.text) { svar += (svar ? ' ' : '') + ev.text; sagtNu = svar; }
        const pr = await kor(`__tvilling.push(${JSON.stringify({ audio: ev.audio, sr: ev.sr, frames: ev.frames, text: ev.text })})`);  // text: textningen
        if (pr && typeof pr === 'object') tider = { ...pr, push_ms: Date.now() - t0 };
      } else if (ev.type === 'end') resume = ev.resume || 0;
      else if (ev.type === 'tavla') { const pa = await kor(`__tvilling.tavla(${JSON.stringify(ev)})`).catch((e) => logg('tavlan:', e.message)); logg(`tavlan: ${ev.typ || ev.op || ''} ${pa ? 'visas' : 'visas inte'}`); }
      else if (ev.type === 'skill' && !argv.includes('--utan-skill')) { await kor(`__tvilling.skill(${JSON.stringify(ev)})`).catch(() => {}); logg(`skill: ${ev.titel}`); }
      else if (ev.type === 'error') logg('fel från servern:', ev.message);
    }
  }
  await kor(`__tvilling.slut(${Number(resume)})`);
  logg(`svarade på ${(forsta ?? 0) / 1000} s (första paketet i sidan efter ${tider.push_ms ?? '?'} ms, bilden ${tider.bild_ms ?? '?'} ms senare, ${tider.klippt_ms ?? 0} ms lyssnarbilder klippta): "${svar}"`);
  await Promise.race([klar, vila(120000)]);
  const rs = await kor('__tvilling.rit()').catch(() => null);  // bilder som kom > 60 ms efter förra (hack i bilden)
  if (rs) logg(`bilder: ${rs.n} visade, ${rs.sena} sena (> 60 ms), längsta ${rs.max} ms, ${rs.hopp} överhoppade`);
  if (avbruten) return;  // avbrottet har redan tagit över lyssnandet
  avbrytSid = null; await kor('__tvilling.horUnderTal(false)').catch(() => {});
  slappTur();
}

// ---------------- gå med i mötet ----------------
const GA_MED = `(() => {
  const knapp = (re) => [...document.querySelectorAll('button, [role=button]')].find((b) => re.test((b.innerText || b.getAttribute('aria-label') || '').trim()));
  if (/Asking to be let in|ber om att få komma in|waiting for someone|Someone will let you in|Please wait until/i.test(document.body.innerText)) return 'vantar';
  if (knapp(/^(Leave call|Lämna samtalet)/i) || document.querySelector('[aria-label^="Leave call"], [data-tvilling-test="i-mote"]')) return 'i-mote';
  if (/You can't join|denied your request|Någon i samtalet nekade/i.test(document.body.innerText)) return 'nekad';
  const stang = knapp(/^(Got it|Dismiss|OK|Förstått)$/i); if (stang) stang.click();
  const gast = knapp(/^(Continue as guest|Fortsätt som gäst)/i);  // Meet 2026: gästvalet först, namnfältet efter
  if (gast && !document.querySelector('input[type=text]')) { gast.click(); return 'gast'; }
  const namn = document.querySelector('input[aria-label="Your name"], input[placeholder="Your name"], input[type=text]');
  if (namn && !namn.value) {
    const satt = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    satt.call(namn, ${JSON.stringify(NAMN)}); namn.dispatchEvent(new Event('input', { bubbles: true }));
    return 'namn';
  }
  const in_ = knapp(/^(Ask to join|Join now|Join anyway|Be om att få gå med|Gå med nu)$/i);
  if (in_ && !in_.disabled) { in_.click(); return 'bad-om'; }
  return /Asking to be let in|ber om att få komma in|waiting for someone/i.test(document.body.innerText) ? 'vantar' : 'laddar';
})()`;

await cdp('Page.navigate', { url: URL_MOTE });
await new Promise((r) => { const l = (m) => { if (m === 'Page.loadEventFired') { lyssnare.splice(lyssnare.indexOf(l), 1); r(); } }; lyssnare.push(l); });
const bilder = await idleP;
for (let i = 0; i < bilder.length; i += 40) await kor(`__tvilling.idle(${JSON.stringify(bilder.slice(i, i + 40))})`);
logg(`${bilder.length} tomgångsbilder i sidan`);

let lage = '', forra = '';
for (let i = 0; i < 600 && lage !== 'i-mote'; i++) {
  lage = await kor(GA_MED).catch(() => 'laddar');
  if (lage !== forra) { logg('mötet:', { gast: 'valde gäst', namn: 'skrev namnet', 'bad-om': 'bad om att få gå med', vantar: 'väntar på att bli insläppt', 'i-mote': 'inne i mötet', nekad: 'nekad', laddar: 'laddar' }[lage] || lage); forra = lage; }
  if (lage === 'nekad') { chrome.kill(); process.exit(1); }
  await vila(1000);
}
if (lage !== 'i-mote') { logg('Kom inte in i mötet på 10 minuter'); chrome.kill(); process.exit(1); }
await kor(`__tvilling.forskjut(${Number(flagga('forskjut', '110'))})`);  // läppsynk: rösten så här många ms före bilderna (mätt i Meet 2026-12-05: 110 ger synk)
await kor('__tvilling.lyssna(true)');
levState = await kor('__tvilling.idx()').catch(() => 0);
setInterval(() => { levSteg(); }, 200);
// nytt möte: tvillingen börjar om (ingen historik från förra mötet med andra främlingar)
await fetch(`${SERVER}/api/ny_session`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vem: VEM, kanal: 'meet' }) }).catch(() => {});
// en färsk bild av den man pratar med var 1,5:e sekund medan han lyssnar, så att synen (och den spekulativa starten)
// har rätt bild när någon frågar "what do you see?"
setInterval(async () => {
  if (tur) return;
  const b = await kor('__tvilling.bild()').catch(() => null);
  if (b) senBild = { b, t: Date.now() };
  if (b) fetch(`${SERVER}/api/kamera?kanal=meet`, { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: Buffer.from(b, 'base64') }).catch(() => {});
}, 1000);
logg(`lyssnar (pratar med "${VEM}"). Stäng Chrome eller tryck Ctrl+C för att avsluta.`);

// Styrport (bara 127.0.0.1): POST /fraga med en text = som om någon i mötet sa den (test, eller "säg hej" i demon).
const STYR = Number(flagga('styr', '8785'));
createServer((req, res) => {
  if (req.method === 'POST' && req.url === '/forskjut') {  // läppsynk medan mötet pågår: ms som bilden ligger efter ljudet
    const d = []; req.on('data', (c) => d.push(c));
    req.on('end', async () => { const ms = await kor(`__tvilling.forskjut(${Number(Buffer.concat(d).toString()) || 0})`); logg(`bilden ${ms} ms efter ljudet`); res.writeHead(200, { 'Access-Control-Allow-Origin': '*' }); res.end(String(ms)); });
    return;
  }
  // GET /tur: har tvillingen ordet (svarar eller spelar fortfarande upp)? Intervjuaren väntar på det i stället för att
  // gissa från tystnad: en paus när bilden tolkas räknades förut som slut, och Sam frågade mitt i svaret (2026-12-06)
  if (req.method === 'GET' && req.url === '/tur') {
    res.writeHead(200, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' });
    return res.end(JSON.stringify({ tur }));
  }
  // Demon (intervjuare.mjs --demo): POST /kort {rubrik, rader, s} = minneskortet bredvid ansiktet, POST /dov 1|0 =
  // tvillingen svarar inte på det som sägs (Robins sista replik är till kameran, inte till tvillingen).
  if (req.method === 'POST' && (req.url === '/kort' || req.url === '/dov')) {
    const d = []; req.on('data', (c) => d.push(c));
    req.on('end', async () => {
      const b = Buffer.concat(d).toString('utf8').trim();
      if (req.url === '/dov') { dov = b === '1'; logg(dov ? 'döv: svarar inte förrän /dov 0' : 'lyssnar igen'); return res.end(String(dov)); }
      const k = b ? JSON.parse(b) : null;
      const pa = await kor(`__tvilling.kort(${JSON.stringify(k)})`).catch((e) => { logg('kortet:', e.message); return false; });
      logg(`minneskortet: ${k ? k.rubrik : 'bort'}`); res.end(String(pa));
    });
    return;
  }
  if (req.method !== 'POST' || req.url !== '/fraga') { res.writeHead(404); return res.end(); }
  const d = []; req.on('data', (c) => d.push(c));
  req.on('end', () => {
    const text = Buffer.concat(d).toString('utf8').trim();
    if (!text || tur) { res.writeHead(409); return res.end(tur ? 'pratar redan' : 'tom'); }
    sid = randomUUID(); svara(text, SPRAK !== 'auto' ? SPRAK : null).catch((e) => { logg('svar:', e.message); slappTur(); });  // låst språk: även reaktionen ("Okej, ja...") på rätt språk
    res.end('ok');
  });
}).listen(STYR, '127.0.0.1', () => logg(`styrport: POST http://127.0.0.1:${STYR}/fraga`));
setInterval(async () => {
  const st = await kor('__tvilling.status()').catch(() => null);
  if (st && !st.ljudspar && !tur) logg('obs: inget mötesljud kopplat än (ingen annan i mötet?)');
}, 30000);
