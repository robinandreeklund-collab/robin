// Testar mötesroboten utan Google: en lokal sida gör som Meet (getUserMedia + två WebRTC-anslutningar mot varandra).
// "Systern" ställer en fråga (VoxCPM läser den), roboten hör den via mötesljudet, tvillingen svarar med ansikte och röst,
// och sidan spelar in det systern skulle se och höra (webm). Kräver webbappen (8790) och rösten (8797).
//
//   node twin/meet/test_mote.mjs ["Fråga att ställa"]
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const FRAGA = process.argv[2] || 'Hej Robin! Vad har ni gjort i helgen?';
const PORT = 8784;
const UT = mkdtempSync(join(tmpdir(), 'mote_test_'));

const wav = Buffer.from(await (await fetch('http://127.0.0.1:8797/say', { method: 'POST', body: FRAGA })).arrayBuffer());
console.log(`frågan: "${FRAGA}" (${(wav.length / 48000).toFixed(1)} s ljud)`);

const SIDA = `<!doctype html><meta charset=utf-8><title>testmöte</title>
<body data-tvilling-test="i-mote" style="font:14px sans-serif">
<p>Testmöte: vänster = det roboten skickar, höger = det systern får.</p>
<video id=a autoplay muted playsinline width=300></video> <video id=b autoplay playsinline width=300></video>
<script>
(async () => {
  const lokal = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
  a.srcObject = lokal;
  const syster = new RTCPeerConnection(), robot = new RTCPeerConnection();
  syster.onicecandidate = (e) => e.candidate && robot.addIceCandidate(e.candidate);
  robot.onicecandidate = (e) => e.candidate && syster.addIceCandidate(e.candidate);
  const fran = new MediaStream();
  syster.ontrack = (e) => { fran.addTrack(e.track); b.srcObject = fran; };
  lokal.getTracks().forEach((t) => robot.addTrack(t, lokal));
  const ac = new AudioContext(), mic = ac.createMediaStreamDestination();
  const fraga = await ac.decodeAudioData(await (await fetch('/fraga.wav')).arrayBuffer());
  mic.stream.getAudioTracks().forEach((t) => syster.addTrack(t, mic.stream));
  syster.addTransceiver('video', { direction: 'recvonly' });  // som Meet: tar emot video (annars får robotens bild ingen plats)
  const o = await syster.createOffer(); await syster.setLocalDescription(o); await robot.setRemoteDescription(o);
  const s = await robot.createAnswer(); await robot.setLocalDescription(s); await syster.setRemoteDescription(s);
  await new Promise((r) => setTimeout(r, 2500));
  const spar = (s) => s.getTracks().map((t) => t.kind + ':' + t.readyState + (t.muted ? ':muted' : ''));
  fetch('/logg', { method: 'POST', body: JSON.stringify({ lokal: spar(lokal), fran: spar(fran), sanda: robot.getSenders().map((x) => x.track && x.track.kind) }) });
  const rec = new MediaRecorder(fran, { mimeType: 'video/webm;codecs=vp8,opus' }), bitar = [];
  rec.ondataavailable = (e) => bitar.push(e.data); rec.start(1000);
  await new Promise((r) => setTimeout(r, 6000));  // roboten ska hinna börja lyssna
  const k = ac.createBufferSource(); k.buffer = fraga; k.connect(mic); k.start();
  window.__fragaStart = performance.now();
  await new Promise((r) => setTimeout(r, ${Math.round(wav.length / 48) + 40000}));
  rec.stop(); await new Promise((r) => (rec.onstop = r));
  await fetch('/upp', { method: 'POST', body: new Blob(bitar) });
})();
</script>`;

let klar;
const fardig = new Promise((r) => { klar = r; });
createServer((req, res) => {
  if (req.url === '/fraga.wav') { res.writeHead(200, { 'Content-Type': 'audio/wav' }); return res.end(wav); }
  if (req.url === '/logg' && req.method === 'POST') {
    const d = []; req.on('data', (c) => d.push(c)); req.on('end', () => { console.log('  sidan | spår:', Buffer.concat(d).toString()); res.end('ok'); });
    return;
  }
  if (req.url === '/upp' && req.method === 'POST') {
    const d = []; req.on('data', (c) => d.push(c)); req.on('end', () => { const p = join(UT, 'systern_ser.webm'); writeFileSync(p, Buffer.concat(d)); res.end('ok'); klar(p); });
    return;
  }
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(SIDA);
}).listen(PORT, '127.0.0.1');

const robot = spawn(process.execPath, [join(HERE, 'motesrobot.mjs'), `http://127.0.0.1:${PORT}/`, '--test', '--vem', 'penelope', '--port', '9334'],
  { stdio: ['ignore', 'pipe', 'inherit'] });
robot.stdout.on('data', (d) => process.stdout.write('  robot | ' + d.toString().replace(/\n(?=.)/g, '\n  robot | ')));
const fil = await Promise.race([fardig, new Promise((r) => setTimeout(() => r(null), 180000))]);
robot.kill();
spawn('taskkill', ['/F', '/T', '/PID', String(robot.pid)], { stdio: 'ignore' });
if (!fil) { console.log('FEL: ingen inspelning kom tillbaka'); process.exit(1); }
console.log('inspelning:', fil);
process.exit(0);
