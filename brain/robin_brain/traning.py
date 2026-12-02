"""Träningsrummet: teman och övningar som gör tvillingen mer lik Robin (research/traning-av-tvillingen.md §5).

Varje tema har sex övningar:
- intervju: tvillingen frågar, Robin svarar  -> minnen + träningspar (fråga -> Robins svar)
- ratta:    tvillingen svarar i ett läge, Robin rättar -> rättelse-minne + preferenspar (DPO)
- mestdu:   två svar, Robin väljer det som är mest likt honom -> preferenspar
- snabbkoll: ordbokens förslag, ja/ibland/aldrig
- kansla:   Robin säger något med ett visst humör -> röstprov, referensklipp per humör
- beratta:  Robin berättar fritt 2-3 min -> minnen + röstprov
Allt sparas i tabellen `traning`, och exporteras som JSONL för finjustering (SFT och DPO) när det finns nog.
"""
import json
import random

from . import config, db, komprimering, llm, ordbok

TEMAN = {
    "livsberattelse": ("Livsberättelse", "Hela din historia i kapitel: uppväxt, skola, ungdom, jobb, familj, vändpunkter.", "Fakta"),
    "uppvaxten": ("Uppväxten", "Var och hur du växte upp, föräldrar, starka minnen från barndomen.", "Fakta"),
    "evelina": ("Evelina", "Hur ni träffades, vad du uppskattar, vardagen ihop, hur ni pratar.", "Beteende"),
    "elton": ("Elton", "Vad han gillar, hur du pratar med honom, vad ni gör ihop.", "Beteende"),
    "ellie": ("Ellie", "Vad hon gillar, hur du pratar med henne, vad ni gör ihop.", "Beteende"),
    "tula": ("Tula", "Vad hon gillar, hur du pratar med henne, rutiner.", "Beteende"),
    "foraldraskap": ("Föräldraskap", "Regler hemma, skärmtid, läggdags, hur du sätter gränser.", "Beteende"),
    "trost": ("Tröst", "Hur du tröstar när någon är ledsen, har slagit sig eller är rädd.", "Beteende"),
    "jobbet": ("Jobbet", "Vad du jobbar med, Crewlo, vad som driver dig, hur du tänker kring arbete.", "Tankestil"),
    "varderingar": ("Värderingar", "Vad som är viktigt för dig, vad du inte tål, vad du vill lära barnen.", "Åsikter"),
    "asikter": ("Åsikter", "Ställningstaganden i olika frågor, med motivering (som i Stanford-studien).", "Åsikter"),
    "humor": ("Humor", "Hur du skämtar, vad du skrattar åt, när du hellre låter bli.", "Språk"),
    "vardag": ("Vardag", "En vanlig dag: morgon, kväll, helger, rutiner.", "Fakta"),
    "mat_fritid": ("Mat och fritid", "Favoritmat, träning, vad familjen gör på fritiden.", "Fakta"),
    "beslut": ("Beslut", "Vad skulle du göra om ...? Hur du väger för- och nackdelar.", "Tankestil"),
    "fraser": ("Fraser och uttryck", "Ord du ofta säger, smeknamn, hur du hälsar och säger hej då.", "Språk"),
}
OVNINGAR = ["intervju", "ratta", "mestdu", "snabbkoll", "kansla", "beratta"]
KANSLA = {
    "glad": ["Berätta om något som gjorde dig riktigt glad den här veckan.", "Peppa någon inför en match: säg det med energi!"],
    "lugn": ["Säg det du skulle säga för att trösta Tula när hon har slagit sig.", "Säg godnatt som du gör på kvällen."],
    "bestamd": ["Säg till barnen att skärmtiden är slut, bestämt men vänligt.", "Säg att det är dags att städa rummet nu."],
    "busig": ["Gissa fel med flit på vad Tula har ritat, och skämta lite.", "Berätta ditt bästa skämt."],
    "berattande": ["Berätta en kort saga om en räv som bodde i skogen.", "Berätta om en sommar när du var liten."],
}
TEMA_HUMOR = {"trost": "lugn", "humor": "busig", "foraldraskap": "bestamd", "livsberattelse": "berattande",
              "uppvaxten": "berattande", "tula": "lugn", "elton": "glad", "ellie": "glad"}
MAL_FAKTA, MAL_OVNINGAR = 12, 10  # när ett tema räknas som klart


def progress(con) -> dict:
    out = {}
    for slug in TEMAN:
        f = con.execute("SELECT COUNT(*) FROM minnen WHERE tema = ? AND giltig_till IS NULL", (slug,)).fetchone()[0]
        o = con.execute("SELECT COUNT(*) FROM traning WHERE tema = ? AND besvarad IS NOT NULL", (slug,)).fetchone()[0]
        out[slug] = {"minnen": f, "ovningar": o,
                     "procent": round(100 * min(1, (min(f, MAL_FAKTA) / MAL_FAKTA + min(o, MAL_OVNINGAR) / MAL_OVNINGAR) / 2))}
    return out


def theme_facts(con, tema: str, limit: int = 12) -> list[dict]:
    return [dict(r) for r in con.execute(
        "SELECT id, text, kategori, sakerhet FROM minnen WHERE tema = ? AND giltig_till IS NULL "
        "ORDER BY sakerhet DESC, id DESC LIMIT ?",
        (tema, limit))]


def gaps(con, client, tema: str) -> list[str]:
    titel, beskr, _ = TEMAN[tema]
    known = "\n".join(f"- {f['text']}" for f in theme_facts(con, tema, 30)) or "(inget än)"
    out = llm.chat_json(client, "Du hjälper en digital tvilling att lära känna Robin.",
                        f"Tema: {titel} ({beskr}). Det tvillingen vet:\n{known}\n\nVilka 4 saker vet den inte än som "
                        'vore viktigast? Korta etiketter, 2-4 ord. Svara som {"saknas": ["..."]}.')
    return [g for g in (out or {}).get("saknas", []) if isinstance(g, str)][:5]


def _known(con, tema):
    return "\n".join(f"- {f['text']}" for f in theme_facts(con, tema, 20)) or "(inget än)"


def new_item(con, client, twin, tema: str, ovning: str) -> dict:
    titel, beskr, _ = TEMAN[tema]
    item = {"tema": tema, "ovning": ovning}
    if ovning == "intervju":
        recent = [r["fraga"] for r in con.execute("SELECT fraga FROM traning WHERE tema = ? AND ovning = 'intervju' "
                                                  "ORDER BY id DESC LIMIT 8", (tema,))]
        q = llm.chat(client, "Du är Robins digitala tvilling och intervjuar Robin för att bli mer lik honom. Ställ EN "
                     "kort, öppen fråga på svenska, som en nyfiken vän. Bara frågan.",
                     f"Tema: {titel} ({beskr}).\nDet du redan vet:\n{_known(con, tema)}\nFrågor du redan ställt:\n"
                     + "\n".join(recent) + "\nFråga om något du inte vet än, eller en följdfråga.", temperature=0.8, max_tokens=120)
        item["fraga"] = q
    elif ovning in ("ratta", "mestdu"):
        sit = llm.chat(client, "Du hittar på ett kort, realistiskt vardagsläge i en svensk barnfamilj där Robin ska säga "
                       "något. EN enkel mening, max 25 ord, i andra person, som börjar med vem som gör vad ('Tula kommer "
                       "in och visar en teckning hon har gjort.'). Inga konstiga detaljer. Personer: Evelina (fru), Elton, "
                       "Ellie och Tula (barnen), eller någon på jobbet.",
                       f"Tema: {titel} ({beskr}).", temperature=0.85, max_tokens=80)
        prompt = f"Läget: {sit}\nVad säger du? Svara bara med din replik, som du skulle säga den."
        item["fraga"] = sit
        item["tvilling"] = twin.answer_once(prompt, 0.7)
        if ovning == "mestdu":
            item["tvilling_b"] = twin.answer_once(prompt, 1.15)
            if random.random() < 0.5:
                item["tvilling"], item["tvilling_b"] = item["tvilling_b"], item["tvilling"]
    elif ovning == "snabbkoll":
        q = ordbok.next_question(con)
        if not q:
            return {**item, "tom": True, "fraga": "Inga fler förslag i ordboken just nu."}
        item["fraga"] = q["fras"]
        item["antal"] = q["antal"]
    elif ovning == "kansla":
        humor = TEMA_HUMOR.get(tema) or random.choice(list(KANSLA))
        item["humor"] = humor
        item["fraga"] = random.choice(KANSLA[humor])
    elif ovning == "beratta":
        item["fraga"] = llm.chat(client, "Be Robin berätta fritt i 2-3 minuter om något. En mening, varm ton.",
                                 f"Tema: {titel} ({beskr}). Det du redan vet:\n{_known(con, tema)}", temperature=0.8, max_tokens=80)
    cur = con.execute("INSERT INTO traning (tema, ovning, fraga, tvilling, tvilling_b, skapad) VALUES (?, ?, ?, ?, ?, ?)",
                      (tema, ovning, item.get("fraga"), item.get("tvilling"), item.get("tvilling_b"), db.now()))
    con.commit()
    item["id"] = cur.lastrowid
    return item


def answer(con, client, memory, item_id: int, svar: str = "", val: str = "") -> dict:
    r = con.execute("SELECT * FROM traning WHERE id = ?", (item_id,)).fetchone()
    if not r:
        return {"fel": "okänd övning"}
    tema, ovning = r["tema"], r["ovning"]
    titel = TEMAN.get(tema, (tema,))[0]
    larde, saved = "", []
    if ovning in ("intervju", "beratta") and svar.strip():
        items = komprimering.extract(client, f"Tvillingen: {r['fraga']}\nRobin: {svar}", titel, training=True)
        if not items:  # svaret passade inte frågan (Robin berättade något annat): ta fakta ur svaret ensamt
            items = komprimering.extract(client, f"Robin: {svar}", titel, training=True)
        saved = komprimering.save(memory, items, f"träning · {titel}", tema)
        larde = "; ".join(i["text"] for i in items[:3])
    elif ovning == "ratta":
        if val == "ratt" or not svar.strip():
            val, svar = "ratt", r["tvilling"]
            larde = "Bekräftat: så säger du."
        else:
            val = "rattad"
            out = llm.chat_json(
                client, "Jämför hur Robins digitala tvilling svarade med hur Robin själv säger det.",
                f"Läget: {r['fraga']}\nTvillingen: {r['tvilling']}\nRobin: {svar}\n\nVad är skillnaden i hur Robin "
                "pratar eller gör? Skriv EN lärdom i tredje person ('Robin ... i stället för ...') och om det finns, "
                'en exakt fras han använder. Svara som {"lardom": "...", "fras": ""}.') or {}
            larde = out.get("lardom") or ""
            if larde:
                saved.append(memory.add(larde, "familj", "robin", "rattelse", 0.95, f"rätta mig · {titel}", tema))
            fras = (out.get("fras") or "").strip().strip('"”“.!?,')
            if fras and len(fras.split()) <= 5:  # bara korta uttryck, inte hela meningar
                ordbok.add(con, fras)
    elif ovning == "mestdu":
        if val not in ("a", "b"):
            val = "ingen"
        if svar.strip():
            larde = "Ditt eget svar sparas som det rätta."
    elif ovning == "snabbkoll":
        ordbok.set_status(con, r["fraga"], val)
    con.execute("UPDATE traning SET robin = ?, val = ?, larde = ?, besvarad = ? WHERE id = ?",
                (svar, val, larde, db.now(), item_id))
    con.commit()
    return {"larde": larde, "minnen": len(saved), "val": val}


def export(con) -> dict:
    """SFT- och DPO-data för finjustering (data/traning/, gitignorerat)."""
    out = config.DATA / "traning"
    out.mkdir(parents=True, exist_ok=True)
    sft, dpo = [], []
    for r in con.execute("SELECT * FROM traning WHERE besvarad IS NOT NULL"):
        if r["ovning"] in ("intervju", "beratta") and r["robin"]:
            sft.append({"messages": [{"role": "user", "content": r["fraga"]}, {"role": "assistant", "content": r["robin"]}]})
        elif r["ovning"] == "ratta" and r["robin"]:
            prompt = f"Läget: {r['fraga']}\nVad säger du?"
            sft.append({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": r["robin"]}]})
            if r["val"] == "rattad":
                dpo.append({"prompt": prompt, "chosen": r["robin"], "rejected": r["tvilling"]})
        elif r["ovning"] == "mestdu" and r["val"] in ("a", "b"):
            chosen, rejected = (r["tvilling"], r["tvilling_b"]) if r["val"] == "a" else (r["tvilling_b"], r["tvilling"])
            dpo.append({"prompt": f"Läget: {r['fraga']}\nVad säger du?", "chosen": chosen, "rejected": rejected})
        elif r["ovning"] == "mestdu" and r["robin"]:
            p = f"Läget: {r['fraga']}\nVad säger du?"
            dpo.append({"prompt": p, "chosen": r["robin"], "rejected": r["tvilling"]})
            dpo.append({"prompt": p, "chosen": r["robin"], "rejected": r["tvilling_b"]})
    for name, rows in (("sft.jsonl", sft), ("dpo.jsonl", dpo)):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    return {"sft": len(sft), "dpo": len(dpo), "mapp": str(out)}
