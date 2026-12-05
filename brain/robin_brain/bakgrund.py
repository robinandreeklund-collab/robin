"""Minnets skrivväg (v2): körs i bakgrunden när det har varit tyst en stund, aldrig medan någon pratar.

För varje avslutat samtal, med alla som pratar med tvillingen (även barnen):
1. episod: vad hände (episoder.py)
2. fakta: varje faktum med datum (relativa tider omskrivna), kategori, säkerhet, entiteter, och källa (exakta
   repliker + vem som sa det). Ett samtal i taget: v1 tog allt på en gång, högst 12 fakta, och markerade ändå hela
   historiken som klar, så det mesta försvann (minnesprovet 2026-11-30).
3. motsägelser: ett språkmodellanrop per samtal avgör vilka gällande fakta de nya ersätter ("slutat springa, cyklar
   nu" stänger "springer på morgnarna"); de stängs med datum i stället för att raderas.
"""
import json
from datetime import datetime, timedelta

import numpy as np

from . import config, db, entiteter, episoder, llm, tid

SYSTEM_ROBIN = (
    "Du läser ett samtal mellan Robin och hans digitala tvilling och tar ut fakta värda att minnas länge: om Robin, "
    "familjen, vänner, djur, planer, löften, händelser och vad Robin tycker. Bara det Robin själv säger räknas, aldrig "
    "det tvillingen säger. Skriv varje faktum som en kort, självständig mening i tredje person med namn ('Robin ...', "
    "'Elton ...'), med konkreta detaljer (namn, datum, platser). Skriv om relativa tider till datum ('på fredag' -> "
    "'fredag 27 november'). Kategorier: kunskap, preferens, asikt, beteende, fras, relation, tankestil, mal (planer, "
    "löften), rattelse (Robin rättar något). sakerhet 0.5-0.99. giltig_fran: datum (YYYY-MM-DD) då det började gälla, "
    "oftast samtalets datum. om: de personer, djur, platser, organisationer och saker faktumet handlar om, med typ. "
    "Spara allt konkret: födelsedagar, önskningar, namn, intressen, planer, ändringar. Hoppa bara över hälsningar och "
    "rent småprat.\n"
    # (exemplen ligger medvetet utanför minnesprovets frågor, så att provet mäter om det generaliserar)
    "Exempel 1: 'Robin: Morfar fyller 70 den 4 maj. Han vill ha en ny fiskespö.' -> fakta: 'Morfar fyller 70 år den "
    "4 maj.' (kunskap, om Morfar) och 'Morfar önskar sig ett nytt fiskespö till 70-årsdagen.' (mal, om Morfar, "
    "Fiskespö).\n"
    "Exempel 2: 'Robin: Jag har slutat dricka kaffe, magen bråkar, så nu blir det te.' -> 'Robin har slutat dricka "
    "kaffe för att magen bråkar.' (beteende) och 'Robin dricker te istället för kaffe.' (preferens)."
)
SYSTEM_BARN = (
    "Du läser ett samtal mellan {namn} (ett av Robins barn) och Robins digitala tvilling, som är som en pappa. Ta ut "
    "fakta värda att minnas om {namn}, syskonen och familjen: intressen, kompisar, skola, planer, löften, önskningar och "
    "händelser. Bara det {namn} själv säger räknas, aldrig det tvillingen säger. Skriv varje faktum som en kort, "
    "självständig mening i tredje person ('{namn} har ...', 'Pappa har lovat {namn} att ...'), med konkreta detaljer. "
    "Skriv om relativa tider till datum. Kategorier: kunskap, preferens, relation, mal (planer, löften, önskningar). "
    "sakerhet 0.5-0.9 (barn överdriver ibland). giltig_fran: datum (YYYY-MM-DD). om: personer, djur, platser och saker "
    "faktumet handlar om, med typ. Spara allt konkret (favoriter, kompisar, prov, önskningar, löften, ändringar). Hoppa "
    "bara över hälsningar, lek och rent småprat.\n"
    "Exempel: '{namn}: Min bästa kompis är Alva nu, inte Wilma längre.' -> '{namn}s bästa kompis är Alva (inte "
    "längre Wilma).' (relation, om {namn}, Alva). '{namn}: Pappa lovade att vi ska baka bullar på söndag!' -> 'Pappa "
    "har lovat {namn} att de ska baka bullar på söndag 6 december.' (mal, om {namn}, Bullar)."
)
SVAR = ('Svara som {"fakta": [{"text": "...", "kategori": "...", "sakerhet": 0.8, "giltig_fran": "YYYY-MM-DD", '
        '"om": [{"namn": "...", "typ": "person|djur|plats|organisation|sak|handelse"}]}]}.')

MOTSAGELSE = (
    "Du håller ett familjeminne aktuellt. Du får ett GAMMALT och ett NYTT påstående med datum. Gör det NYA att det "
    "GAMLA inte stämmer längre idag? Svara JA bara om det gamla nu är fel eller inaktuellt: något har bytts, slutat, "
    "flyttat, ändrats, ersatts, eller en önskan/plan har uppfyllts eller blivit en annan. Svara NEJ om båda kan vara "
    "sanna samtidigt, eller om det nya bara lägger till detaljer.\n"
    "Exempel: GAMMALT 'Elton spelar fotboll', NYTT 'Elton har slutat med fotbollen och spelar innebandy' -> JA. "
    "GAMMALT 'Ellie vill ha en hamster', NYTT 'Ellie fick en hamster' -> JA. "
    "GAMMALT 'Robin springer på morgnarna', NYTT 'Robin har slutat springa' -> JA. "
    "GAMMALT 'Ellie är glad över hamstern', NYTT 'Ellie fick en hamster' -> NEJ. "
    "GAMMALT 'Elton spelar fotboll', NYTT 'Elton tränar på tisdagar' -> NEJ."
)
GENERELLA = {"robin", "familjen", "pappa", "mamma", "barnen", "vi", "huset", "hemmet", "digitala tvillingen", "tvillingen"}


KONTROLL = (
    "Två påståenden om en familj. Handlar de om EXAKT samma sak (samma egenskap, vana, plan eller önskan hos samma "
    "person, djur eller sak), så att bara ett av dem kan stämma idag? Två olika saker som hänger ihop (en resa och ett "
    "besök, en ny soffa och den gamla soffan, en förskola och vem som skolar in, att sluta springa och att cykla) "
    "kan båda stämma. En önskan eller plan som har uppfyllts eller ändrats räknas som att de inte kan stämma samtidigt "
    "('vill ha en hamster' / 'fick en hamster', 'föreslår Grekland' / 'har bokat Kreta', 'funderar på Gotland' / "
    "'åker utomlands istället'). Svara MOTSÄGER bara om de inte kan stämma samtidigt."
)


import re  # noqa: E402

# Ändringssignal: ett faktum stängs bara om det nya säger att något har ändrats, eller om det gamla var en önskan/plan
# som det nya visar har hänt. På riktiga data stängde 9B annars "Robins barn heter Elton" med "Robins barn heter Tula"
# och "bodde i Gate utanför Hjo" med "bor i Hjo". Billig regel, inget modellanrop, och den släpper igenom alla verkliga
# fall i test_motsagelse.py.
ANDRING = re.compile(r"\b(slutat|sluta|istället|i stället|inte längre|numera|nu|bytt|byter|bytte|flyttat|flyttade|"
                     r"flyttar|ändrat|ändrade|ersatt|fick|fått|har köpt|köpte|har bokat|bokade|blev|blivit|vänta|"
                     r"avbokat|ställt in|gjort slut|separerat|börjat|började|tidigare|förut|innan|gamla|nya|ny)\b", re.I)
PLAN = re.compile(r"\b(vill|ska|skall|planerar|funderar|önskar|hoppas|tänker|kanske|föreslår|längtar)\b", re.I)


def change_signal(old_text: str, new_text: str) -> bool:
    return bool(ANDRING.search(new_text)) or bool(PLAN.search(old_text) and not PLAN.search(new_text))


def should_close(client, old_text: str, old_date: str, new_text: str, new_date: str, model: str | None = None) -> bool:
    """Ska det gamla faktumet stängas av det nya? Ändringssignal (regel) och två frågor till modellen."""
    return change_signal(old_text, new_text) and supersedes(client, old_text, old_date, new_text, new_date, model)


def _ja(client, system, user, key, yes, model) -> bool:
    out = llm.chat_json(client, system, user, temperature=0.0, max_tokens=30, model=model)
    return isinstance(out, dict) and str(out.get(key, "")).strip().upper().startswith(yes)


def supersedes(client, old_text: str, old_date: str, new_text: str, new_date: str, model: str | None = None) -> bool:
    """Gör det nya påståendet att det gamla inte stämmer längre? En fråga per par (med listor svarade 9B 'inget' även
    på 'slutat springa' mot 'springer på morgnarna'), och en kontrollfråga när svaret är ja (utan den: precision 0,57
    i test_motsagelse.py, 'fixa gästrummet' stängdes av 'måla om förrådet')."""
    pair = f"GAMMALT ({old_date}): {old_text}\nNYTT ({new_date}): {new_text}\n\n"
    if not _ja(client, MOTSAGELSE, pair + 'Svara som {"svar": "JA"} eller {"svar": "NEJ"}.', "svar", "JA", model):
        return False
    return _ja(client, KONTROLL, pair + 'Svara som {"svar": "MOTSÄGER"} eller {"svar": "KAN BÅDA STÄMMA"}.',
               "svar", "MOTS", model)


def specific_entities(con, ids: set[int]) -> set[int]:
    if not ids:
        return set()
    q = ",".join("?" * len(ids))
    return {r[0] for r in con.execute(f"SELECT id, namn FROM entiteter WHERE id IN ({q})", list(ids))
            if r[1].lower() not in GENERELLA}


def _lager(person: str, kategori: str) -> str:
    if person == config.OWNER:
        return "privat" if kategori == "tankestil" else "familj"
    return "person"


def _date_head(start: datetime) -> str:
    imorgon = start.date() + timedelta(1)
    return (f"Samtalet hölls {tid.datum_text(start.date(), True)} ({start.date().isoformat()}), kl. {start:%H:%M}. "
            f"Imorgon i samtalet = {tid.datum_text(imorgon)} ({imorgon.isoformat()}).")


def extract_facts(client, person: str, rows, con=None) -> list[dict]:
    start = datetime.fromisoformat(rows[0]["tid"])
    namn = person.capitalize()
    fix = (lambda s: entiteter.correct(con, s)) if con is not None else (lambda s: s)  # kända hörfel först
    lines = [f"{'Robin' if person == config.OWNER else namn}: {fix(r['text'])}" if r["roll"] == "user"
             else f"Tvillingen: {fix(r['text'])}" for r in rows if r["text"] and not r["text"].startswith("[")]
    system = SYSTEM_ROBIN if person == config.OWNER else SYSTEM_BARN.format(namn=namn)
    if person != config.OWNER and person not in ("elton", "ellie", "tula"):  # vuxen (Evelina, syskon): inte barnläget
        system = (system.replace(f"{namn} (ett av Robins barn)", f"{namn} (en vuxen i Robins familj eller närhet)")
                  .replace(" (barn överdriver ibland)", "").replace("som är som en pappa", "som pratar som Robin"))
    user = _date_head(start) + "\n\nSamtalet:\n" + "\n".join(lines)[-8000:] + "\n\n" + SVAR
    rich = sum(len(r["text"].split()) >= 5 for r in rows if r["roll"] == "user") >= 2
    items = []
    for temp in ((0.0, 0.4) if rich else (0.0,)):  # nytt försök om ett innehållsrikt samtal gav noll fakta
        out = llm.chat_json(client, system, user, temperature=temp, max_tokens=2000)
        items = (out or {}).get("fakta") if isinstance(out, dict) else out
        if items:
            break
    clean = []
    for it in items or []:
        if not isinstance(it, dict) or len((it.get("text") or "").strip()) < 8:
            continue
        try:
            conf = float(it.get("sakerhet", it.get("säkerhet", 0.7)))
        except (TypeError, ValueError):
            conf = 0.7
        gf = str(it.get("giltig_fran") or "")[:10]
        try:
            datetime.fromisoformat(gf)
        except ValueError:
            gf = start.date().isoformat()
        om = []
        for o in it.get("om") or []:
            if isinstance(o, dict) and o.get("namn"):
                om.append((str(o["namn"]), str(o.get("typ") or "sak")))
            elif isinstance(o, str):
                om.append((o, "sak"))
        clean.append({"text": it["text"].strip(), "kategori": it.get("kategori") or "kunskap",
                      "sakerhet": min(0.99, max(0.3, conf)), "giltig_fran": gf, "om": om})
    return clean


def candidates(con, news, olds, per_new: int = 5) -> list[tuple]:
    """Par (gammalt, nytt) värda att pröva: samma specifika entitet och någorlunda lika, eller mycket lika betydelse.
    Bara gamla som började gälla före (eller samma dag som) det nya."""
    if not news or not olds:
        return []
    om = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in olds])
    ents_old = entiteter.of_memories(con, [r["id"] for r in olds])
    ents_new = entiteter.of_memories(con, [r["id"] for r in news])
    pairs = []
    for n in news:
        sims = om @ np.frombuffer(n["embedding"], dtype=np.float32)
        en = specific_entities(con, ents_new.get(n["id"], set()))
        picked = 0
        for i in np.argsort(-sims):
            if picked >= per_new or sims[i] < 0.45:
                break
            o = olds[i]
            if (o["giltig_fran"] or "") > (n["giltig_fran"] or "9"):
                continue
            shared = bool(en & specific_entities(con, ents_old.get(o["id"], set())))
            if sims[i] >= 0.66 or (shared and sims[i] >= 0.5):
                pairs.append((o, n, float(sims[i])))
                picked += 1
    return pairs


def resolve_contradictions(con, client, memory, new_ids: list[int], model: str | None = None) -> list[tuple[int, int]]:
    """Stänger gällande fakta som de nya ersätter (en ja/nej-fråga per kandidatpar, i bakgrunden)."""
    if not new_ids:
        return []
    q = ",".join("?" * len(new_ids))
    news = con.execute(f"SELECT id, text, embedding, giltig_fran FROM minnen WHERE id IN ({q})", new_ids).fetchall()
    olds = con.execute(f"SELECT id, text, embedding, giltig_fran FROM minnen WHERE giltig_till IS NULL "
                       f"AND id NOT IN ({q})", new_ids).fetchall()
    closed, done = [], set()
    for o, n, _ in candidates(con, news, olds):
        if o["id"] in done:
            continue
        if should_close(client, o["text"], o["giltig_fran"], n["text"], n["giltig_fran"], model):
            memory.close(o["id"], nar=n["giltig_fran"], ersatt_av=n["id"], commit=False)
            memory.notera_krock(o["id"], n["id"])  # Robin får frågan vad som gäller
            closed.append((o["id"], n["id"]))
            done.add(o["id"])
    con.commit()
    return closed


def efter_samtal(con, client, memory, quiet_s: int = 45) -> dict:
    """Episoder och fakta för alla avslutade samtal som inte är behandlade än (alla personer)."""
    entiteter.seed(con)
    eps = episoder.run(con, client, memory, quiet_s=quiet_s)
    now = datetime.now()
    made, closed = [], []
    for (person,) in con.execute("SELECT DISTINCT person FROM samtal").fetchall():
        last = con.execute("SELECT sista_id FROM komprimering WHERE person = ?", (person,)).fetchone()
        last_id = last["sista_id"] if last else 0
        rows = con.execute("SELECT id, roll, text, tid FROM samtal WHERE person = ? AND id > ? ORDER BY id",
                           (person, last_id)).fetchall()
        for sess in episoder._sessions(rows):
            if (now - datetime.fromisoformat(sess[-1]["tid"])).total_seconds() < quiet_s:
                break  # pågår fortfarande
            user_lines = [r for r in sess if r["roll"] == "user" and not r["text"].startswith("[")]
            new_ids = []
            if person == "publik" and user_lines:  # publik: inga minnen om främlingar, men en granskning av läckor
                from . import vakt
                lackor = vakt.granska(client, [dict(r) for r in sess])
                if lackor:
                    print(f"vakten: {len(lackor)} möjliga läckor i en publik session (data/vakt_logg.jsonl)", flush=True)
            if len(user_lines) >= 1 and person != "publik":  # publik (demo/möten): inga minnen om främlingar
                for f in extract_facts(client, person, sess, con):
                    new_ids.append(memory.add(
                        f["text"], _lager(person, f["kategori"]), person, f["kategori"], f["sakerhet"],
                        f"samtal {sess[0]['tid'][:10]}", "", vem_sa=person, kalla_fran=sess[0]["id"],
                        kalla_till=sess[-1]["id"], giltig_fran=f["giltig_fran"], om=[n for n, _ in f["om"]]))
                    for n, typ in f["om"]:  # typen från extraktionen (resolve skapar som 'sak')
                        con.execute("UPDATE entiteter SET typ = ? WHERE lower(namn) = lower(?) AND typ = 'sak'",
                                    (typ if typ in entiteter.TYPER else "sak", n))
                new_ids = sorted(set(new_ids))
                closed += resolve_contradictions(con, client, memory, new_ids)
                made += new_ids
            con.execute("INSERT OR REPLACE INTO komprimering VALUES (?, ?)", (person, sess[-1]["id"]))
            con.commit()
    return {"episoder": len(eps), "fakta": len(made), "stangda": len(closed), "episodlista": eps}
