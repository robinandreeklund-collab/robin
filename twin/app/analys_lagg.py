"""Varför och när hackar tvillingen? Parar ihop serverns tidslinje (brain/data/rt_logg.jsonl, skrivs av server.py
per svar) med webbläsarens mätning (brain/data/diag.jsonl, från live.html) och avgör för varje uppehåll vad som var
sent:

  rösten     VoxCPM levererade ljudet långsammare än det spelas upp
  ansiktet   Avatar Forcing ritade bilderna långsammare än realtid
  nätet      servern skickade i tid men paketet kom fram sent (wifi), eller skickandet blockerade
  webbläsaren paketet kom i tid men uppspelningen hann inte (avkodning, hoppade bilder)

Plus det som körde samtidigt i bakgrunden (samtalet hittills) och hur mycket bandbredd strömmen kräver.

  brain\\.venv\\Scripts\\python.exe twin\\app\\analys_lagg.py            (senaste 10 svaren)
  brain\\.venv\\Scripts\\python.exe twin\\app\\analys_lagg.py 30 --fran 192.168.50.15
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "brain" / "data"


def las(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for rad in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(rad))
        except json.JSONDecodeError:
            pass
    return out


def para(svar: list[dict], diag: list[dict]) -> list[tuple[dict, dict | None]]:
    """Varje svar får den första diag-raden från samma adress som skickades efter att svaret började (diag skickas
    när uppspelningen är slut), och före nästa svar från samma adress."""
    par = []
    for i, s in enumerate(svar):
        nasta = next((x["start"] for x in svar[i + 1:] if x["fran"] == s["fran"]), 9e18)
        d = next((d for d in diag if d.get("fran") == s["fran"] and not d.get("levande")
                  and s["start"] < d["_t"] < nasta + 2), None)
        par.append((s, d))
    return par


def analysera(s: dict, d: dict | None, bakgrund: list[dict]) -> dict:
    pk = s["paket"]
    res = {"stopp": [], "orsaker": {}, "bakgrund": []}
    if not pk:
        return res
    ljud = sum(p["ljud_s"] for p in pk)
    kb = sum(p["kB"] for p in pk)
    res["ljud_s"] = ljud
    res["mbit_s"] = kb * 8 / 1024 / max(ljud, 0.01)  # vad strömmen kräver i snitt för realtid
    # Produktion: hann servern före uppspelningen? Uppspelningen kan börja tidigast när första paketet är ute.
    ut0, kum, prod_sen = pk[0]["ut"], 0.0, []
    for p in pk:
        prod_sen.append(p["ut"] - ut0 - kum)  # > buffert: paketet var ute efter att det borde ha spelats
        kum += p["ljud_s"]
    res["prod_sen_max"] = max(prod_sen)
    # Rösten: tiden mellan ljudbitarna in till ansiktet mot ljudets längd; ansiktet: face_ms mot ljudets längd
    res["face_rtf"] = sum(p["face_ms"] for p in pk) / 1000 / max(ljud, 0.01)
    res["skick_ms_max"] = max(p["skick_ms"] for p in pk)
    res["skick_ms_sum"] = sum(p["skick_ms"] for p in pk)
    res["rost_rtf"] = (pk[-1]["in"] - pk[0]["in"]) / max(ljud - pk[-1]["ljud_s"], 0.01) if len(pk) > 1 else 0
    # Bakgrundsjobb som körde medan svaret räknades eller spelades
    slut = s["start"] + s["klart"] + ljud + 2
    res["bakgrund"] = [f'{b["jobb"]} {b["slut"] - b["start"]:.1f} s' for b in bakgrund
                       if b["start"] < slut and b["slut"] > s["start"]]
    if not d:
        return res
    buff = d.get("buffert_s", 0.5)
    res["buffert"] = buff
    ank = d.get("ankomst") or []
    # Nätet: ankomst (webbläsaren, från första paketet) mot när servern skickade (från första paketet)
    net = []
    for i, p in enumerate(pk[:len(ank)]):
        net.append(ank[i][0] - ank[0][0] - (p["ut"] - ut0))
    res["nat_sen_max"] = max(net) if net else None
    # Varje uppehåll: vilket paket var det som saknades? Det första som kom efter uppehållet.
    for t, ms in d.get("stopp") or []:
        i = next((j for j, a in enumerate(ank) if a[0] >= t - 0.005), len(ank) - 1)
        i = min(i, len(pk) - 1)
        p = pk[i]
        prev_in = pk[i - 1]["in"] if i else p["in"]
        orsak, varfor = [], []
        if i and p["in"] - prev_in > pk[i - 1]["ljud_s"] * 1.05 and prod_sen[i] > 0:
            orsak.append("rösten")
            varfor.append(f'ljudet kom {p["in"] - prev_in:.2f} s efter förra biten som var {pk[i - 1]["ljud_s"]:.2f} s')
        if p["face_ms"] / 1000 > p["ljud_s"] * 1.05 and prod_sen[i] > 0:
            orsak.append("ansiktet")
            varfor.append(f'ansiktet tog {p["face_ms"]} ms för {p["ljud_s"]:.2f} s ljud')
        if p["skick_ms"] > 150 or (i < len(net) and net[i] > 0.25):
            orsak.append("nätet")
            varfor.append(f'skicka {p["skick_ms"]} ms, framme {net[i] if i < len(net) else 0:+.2f} s mot servern ({p["kB"]} kB)')
        if not orsak and prod_sen[i] > buff:
            orsak.append("servern")
            varfor.append(f"paketet var ute {prod_sen[i]:.2f} s efter sin tur (köad buffert {buff} s)")
        if not orsak:
            orsak.append("webbläsaren")
            varfor.append("kom i tid enligt servern och nätet")
        for o in orsak:
            res["orsaker"][o] = res["orsaker"].get(o, 0) + ms
        res["stopp"].append((t, ms, i, "+".join(orsak), "; ".join(varfor)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("antal", nargs="?", type=int, default=10)
    ap.add_argument("--fran", help="bara svar till den här adressen (t.ex. laptopen)")
    ap.add_argument("--detalj", action="store_true", help="visa varje paket")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    logg = las(DATA / "rt_logg.jsonl")
    diag = las(DATA / "diag.jsonl")
    for d in diag:
        try:
            d["_t"] = datetime.strptime(d["tid"], "%Y-%m-%d %H:%M:%S").timestamp()
        except (KeyError, ValueError):
            d["_t"] = 0
    svar = [x for x in logg if x.get("typ") == "svar" and (not a.fran or x["fran"] == a.fran)][-a.antal:]
    bakgrund = [x for x in logg if x.get("typ") == "bakgrund"]
    if not svar:
        print("Inga svar i", DATA / "rt_logg.jsonl", "än. Prata med tvillingen en stund och kör igen.")
        return
    totalt: dict[str, int] = {}
    for s, d in para(svar, diag):
        r = analysera(s, d, bakgrund)
        tid = datetime.fromtimestamp(s["start"]).strftime("%H:%M:%S")
        m = s["marks"]
        print(f"\n{tid}  {s['fran']}  \"{s['text']}\"")
        if not s["paket"]:
            print("  inget ljud eller bild kom ut (ansiktet eller rösten svarade inte, se serverloggen)")
        print(f"  första ljud+bild {m.get('first_av', 0):.2f} s, klart {s['klart']:.1f} s för {r.get('ljud_s', 0):.1f} s tal"
              f" | röst {r.get('rost_rtf', 0):.2f}x, ansikte {r.get('face_rtf', 0):.2f}x realtid (under 1 = hinner)"
              f" | kräver {r.get('mbit_s', 0):.0f} Mbit/s, bild {s.get('jpeg') or 'full storlek'}")
        print(f"  servern senast {r.get('prod_sen_max', 0):+.2f} s, skicka max {r.get('skick_ms_max', 0)} ms"
              + (f", nätet senast {r['nat_sen_max']:+.2f} s" if r.get("nat_sen_max") is not None else "")
              + (f" | bakgrund: {', '.join(r['bakgrund'])}" if r["bakgrund"] else ""))
        if (L := s.get("last")):
            andra = ", ".join(f"{n} {c:.0f} s" for n, _, c in L["andra"]) or "inga"
            print(f"  datorn: grafikkort {L['gpu_snitt']} % i snitt (max {L['gpu_max']}), grafikminne {L['vram_max_mb'] / 1024:.1f} GB,"
                  f" processor {L['cpu_proc']} % | andra processer (CPU-sekunder på {L['sek']:.0f} s): {andra}")
            if L["andra"] and L["andra"][0][2] > 0.3 * L["sek"]:
                print(f"  ! {L['andra'][0][0]} (pid {L['andra'][0][1]}) drog mycket under svaret: kan vara en annan agent eller ett test")
        if not d:
            print("  (ingen mätning från webbläsaren hittad)")
        elif not d.get("ankomst"):
            print(f"  webbläsaren: {d.get('uppehall')} uppehåll ({d.get('uppehall_ms')} ms), hoppade {d.get('hoppade')}"
                  f"/{d.get('ritade')} (gammal sida utan tidslinje: ladda om med Ctrl+F5)")
        else:
            print(f"  webbläsaren: {d['uppehall']} uppehåll ({d['uppehall_ms']} ms), hoppade bilder {d['hoppade']}/{d['ritade']},"
                  f" avkodning {d['avkodning_ms']} ms/paket, buffert {d['buffert_s']} s")
            for t, ms, i, o, v in r["stopp"]:
                print(f"    {t:6.2f} s  {ms:4d} ms  paket {i:2d}  {o:12s} {v}")
        for o, ms in r["orsaker"].items():
            totalt[o] = totalt.get(o, 0) + ms
        if a.detalj:
            for i, p in enumerate(s["paket"]):
                print(f"      #{i:2d} in {p['in']:6.2f} ut {p['ut']:6.2f}  ansikte {p['face_ms']:4d} ms  skicka {p['skick_ms']:4d} ms"
                      f"  {p['ljud_s']:.2f} s ljud  {p['bilder']} bilder  {p['kB']} kB")
    if totalt:
        print("\nUppehåll per orsak (ms, ett uppehåll kan ha flera):")
        for o, ms in sorted(totalt.items(), key=lambda x: -x[1]):
            print(f"  {o:12s} {ms:6d}")


if __name__ == "__main__":
    main()
