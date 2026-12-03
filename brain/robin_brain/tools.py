"""Verktyg tvillingen kan använda (OpenAI-format för tool calling).

Hårda regler ligger här: verktyg som lyssnaren inte får använda skickas inte ens till modellen, och
argumenten kontrolleras igen när verktyget körs.
"""
import json
import secrets
from datetime import datetime

from . import db


def _fn(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


VAROR = {"varor": {"type": "array", "items": {"type": "string"}, "description": "varor, en per post"}}

ALL_TOOLS = {
    "lagg_till_inkop": _fn("lagg_till_inkop", "Lägg till varor på familjens gemensamma inköpslista.", VAROR, ["varor"]),
    "visa_inkopslista": _fn("visa_inkopslista", "Visa det som står på inköpslistan just nu."),
    "bocka_av_inkop": _fn("bocka_av_inkop", "Bocka av (ta bort) köpta varor från inköpslistan.", VAROR, ["varor"]),
    "skapa_paminnelse": _fn(
        "skapa_paminnelse", "Skapa en påminnelse vid en viss tidpunkt.",
        {"text": {"type": "string", "description": "vad påminnelsen gäller"},
         "nar": {"type": "string", "description": "tidpunkt i ISO 8601, t.ex. 2026-12-01T17:00"},
         "for_vem": {"type": "string", "description": "vem som ska påminnas (namn, gemener)"}},
        ["text", "nar"]),
    "visa_paminnelser": _fn("visa_paminnelser", "Visa kommande påminnelser."),
    "kom_ihag": _fn(
        "kom_ihag",
        "Spara något värt att minnas om lyssnaren eller familjen, t.ex. intressen, händelser, planer. "
        "Spara korta, självständiga meningar i tredje person med namn och korrekt svenska ('Elsa har matteprov på fredag', 'Robin växte upp i Hjo').",
        {"text": {"type": "string"},
         "lager": {"type": "string", "enum": ["familj", "person", "privat"],
                   "description": "familj = alla får veta, person = bara om/för lyssnaren, privat = bara Robin"}},
        ["text", "lager"]),
    "glom_minne": _fn("glom_minne", "Radera ett minne med dess id (bara ägaren).",
                      {"id": {"type": "integer"}}, ["id"]),
    "andra_minne": _fn(
        "andra_minne",
        "Föreslå en ändring av något du minns, när någon säger att du minns fel eller ber dig ändra eller ta bort "
        "något. Ändrar INGENTING själv: hittar minnet och sparar förslaget. Fråga sedan personen om lov med orden "
        "i svaret ('Ska jag ändra ... till ...?'); ändringen görs först när personen säger ja.",
        {"vad": {"type": "string", "description": "det gamla minnet med egna ord, t.ex. 'Elton spelar fotboll'"},
         "nytt": {"type": "string", "description": "hela den nya, rätta meningen i tredje person med namn; tom "
                                                   "sträng om minnet ska tas bort"}},
        ["vad", "nytt"]),
    # --- hemmet (Home Assistant, hemmet.py) ---
    "hemmet_status": _fn(
        "hemmet_status",
        "Kolla läget i hemmet: vilka lampor som är tända, om dörren är låst, temperaturen, vad som spelar. Ange "
        "gärna vad det gäller ('köket', 'lås', 'värme').",
        {"vad": {"type": "string", "description": "rum eller sorts enhet, eller tomt för allt"}}),
    "styr_hemmet": _fn(
        "styr_hemmet",
        "Styr något i hemmet när någon ber om det: tänd eller släck lampor, ändra ljusstyrka, starta dammsugaren, "
        "spela eller pausa musik, öppna eller stäng persienner, låsa, ändra temperaturen. Svara med det verktyget "
        "säger (det har kollat vad som faktiskt hände).",
        {"enhet": {"type": "string", "description": "prylen med egna ord, t.ex. 'köket', 'taklampan', 'dammsugaren'"},
         "handling": {"type": "string", "enum": ["tand", "slack", "vaxla", "las", "oppna", "stang", "starta",
                                                 "stoppa", "temperatur", "ljusstyrka", "volym", "larma"]},
         "varde": {"type": "number", "description": "procent för ljusstyrka/volym, grader för temperatur"}},
        ["enhet", "handling"]),
    "barnens_schema": _fn(
        "barnens_schema",
        "Barnens skolschema från Vklass: vilka lektioner Ellie, Elton eller Tula har en viss dag eller vecka, när "
        "skolan börjar och slutar, om det är idrott, slöjd, inlämningar. Använd när någon frågar om skolan eller "
        "vad barnen har idag/imorgon/i veckan. Svara bara med det verktyget ger.",
        {"barn": {"type": "string", "enum": ["ellie", "elton", "tula", "alla"]},
         "nar": {"type": "string", "description": "'idag', 'imorgon', en veckodag ('torsdag'), 'veckan', "
                                                  "'nästa vecka' eller ett datum (2026-12-03)"}},
        ["barn"]),
    "rorelse": _fn(
        "rorelse",
        "Gör en rörelse eller en min i videon. Använd när någon ber om det (titta åt ett håll, le, blinka), och "
        "ofta av dig själv för att visa känslan i det du säger: le eller skratta när något är kul, fundera när du "
        "tänker, förvånad eller chockad när något är oväntat, ledsen när något är tråkigt, skeptisk när du tvivlar, "
        "stopp när någon ska vänta. Höger och vänster är DIN höger och vänster.",
        {"namn": {"type": "string", "enum": ["titta_hoger", "titta_vanster", "titta_upp", "luta_huvudet", "nicka", "skaka_huvudet", "le",
                                             "skratta", "fundera", "forvanad", "chockad", "ledsen", "skeptisk",
                                             "hoja_ogonbrynen", "blinka", "sucka", "missnojd", "stopp"]}},
        ["namn"]),
    "sten_sax_pase": _fn(
        "sten_sax_pase",
        "Spela sten, sax, påse: väljer slumpvis åt dig och visar handen i videon. Anropa när du räknar 'sten, sax, "
        "påse!', innan du vet vad den andra valde."),
    # --- träning i samtalet (bara Robin): samma övningar som i träningsrummet ---
    "starta_ovning": _fn(
        "starta_ovning",
        "Starta en träningsövning här i samtalet, så att du blir mer lik Robin. Föreslå det själv när Robin frågar "
        "om ni ska träna, vad ni kan göra, eller om du vill lära dig mer om honom. Övningar: intervju (du frågar om "
        "hans liv), ratta (du säger hur du skulle svara i ett läge, han rättar dig), mestdu (två förslag, han väljer "
        "det som låter mest som han), beratta (han berättar fritt). Tema 'valfritt' = det du kan minst om.",
        {"ovning": {"type": "string", "enum": ["intervju", "ratta", "mestdu", "beratta"]},
         "tema": {"type": "string", "enum": ["valfritt", "livsberattelse", "uppvaxten", "evelina", "elton", "ellie",
                                             "tula", "foraldraskap", "trost", "jobbet", "varderingar", "asikter",
                                             "humor", "vardag", "mat_fritid", "beslut", "fraser"]}},
        ["ovning"]),
    # --- intervjuläge (bara Robin) ---
    "be_om_rostprov": _fn(
        "be_om_rostprov",
        "Anropa INNAN du ber Robin prata på ett visst sätt, så märks hans nästa svar med rätt röstläge. "
        "För 'las' får du tillbaka en mening som han ska läsa upp ordagrant.",
        {"kategori": {"type": "string", "enum": ["berattande", "vardagligt", "glad", "lugn_trostande", "bestamd",
                                                  "fragor", "skratt", "las"]}},
        ["kategori"]),
    "intervju_amne_klart": _fn(
        "intervju_amne_klart",
        "Bocka av ett intervjuämne när du har lärt dig det viktigaste (spara detaljerna med kom_ihag först).",
        {"amne": {"type": "string"}, "sammanfattning": {"type": "string", "description": "en-två meningar"}},
        ["amne", "sammanfattning"]),
}
OWNER_ONLY = {"glom_minne", "be_om_rostprov", "intervju_amne_klart", "starta_ovning"}

CHILD_TOOLS = ["lagg_till_inkop", "visa_inkopslista", "bocka_av_inkop", "skapa_paminnelse", "visa_paminnelser",
               "kom_ihag", "andra_minne", "hemmet_status", "styr_hemmet", "barnens_schema", "rorelse"]
# sten_sax_pase anropas av koden (twin.py), inte av modellen: 9B-modellen skrev låtsade verktygssvar och räknade fel.
NOT_FOR_MODEL = {"sten_sax_pase"}


def tools_for(is_owner: bool) -> list[dict]:
    from . import hemmet
    names = ALL_TOOLS if is_owner else CHILD_TOOLS
    from . import schema
    utan = NOT_FOR_MODEL | (set() if hemmet.tillganglig() else {"hemmet_status", "styr_hemmet"}) | (
        set() if schema.barn() else {"barnens_schema"})
    return [ALL_TOOLS[n] for n in names if n not in utan]


class ToolRunner:
    def __init__(self, con, memory, listener: str, is_owner: bool):
        self.con, self.memory, self.listener, self.is_owner = con, memory, listener, is_owner

    def run(self, name: str, arguments: str) -> str:
        allowed = {t["function"]["name"] for t in tools_for(self.is_owner)}
        if name not in allowed:
            return json.dumps({"fel": "inte tillåtet för den här lyssnaren"}, ensure_ascii=False)
        try:
            args = json.loads(arguments or "{}")
            result = getattr(self, name)(**args)
        except Exception as e:  # modellen kan skicka trasiga argument; låt den försöka igen
            result = {"fel": f"{type(e).__name__}: {e}"}
        return json.dumps(result, ensure_ascii=False)

    # --- inköpslista ---
    def lagg_till_inkop(self, varor):
        for v in varor:
            self.con.execute("INSERT INTO inkop (vara, tillagd_av, skapad) VALUES (?, ?, ?)",
                             (v.strip(), self.listener, db.now()))
        self.con.commit()
        return {"tillagt": varor}

    def visa_inkopslista(self):
        rows = self.con.execute("SELECT vara, tillagd_av FROM inkop WHERE klar = 0 ORDER BY id").fetchall()
        return {"lista": [dict(r) for r in rows]}

    def bocka_av_inkop(self, varor):
        done = []
        for v in varor:
            cur = self.con.execute("UPDATE inkop SET klar = 1 WHERE klar = 0 AND lower(vara) = lower(?)", (v.strip(),))
            if cur.rowcount:
                done.append(v)
        self.con.commit()
        return {"avbockat": done, "fanns_inte": [v for v in varor if v not in done]}

    # --- påminnelser ---
    def skapa_paminnelse(self, text, nar, for_vem=None):
        when = datetime.fromisoformat(nar)  # kastar om formatet är fel
        # Modellen räknar själv ut ISO-datumet och räknade fel på veckodagar ("på lördag kl. tio" blev söndag, en
        # tandläkartid på tisdag blev idag). Står dagen i det användaren sa räknas den i kod och vinner.
        from . import tid
        fraga = getattr(getattr(self, "twin", None), "_senaste_fraga", "") or ""
        d, kl, exakt = tid.tolka_tid(fraga)
        if exakt:
            when = exakt.replace(second=0, microsecond=0)
        elif d and d != when.date():
            when = datetime.combine(d, when.time()) if kl is None else datetime(d.year, d.month, d.day, *kl)
        who = (for_vem or self.listener).lower()
        if not self.is_owner and who != self.listener:
            who = self.listener  # barn skapar bara påminnelser åt sig själva
        self.con.execute("INSERT INTO paminnelser (text, nar, for_vem, skapad_av) VALUES (?, ?, ?, ?)",
                         (text, when.isoformat(timespec="minutes"), who, self.listener))
        self.con.commit()
        return {"skapad": {"text": text, "nar": when.isoformat(timespec="minutes"), "for_vem": who,
                           "sag_sa_har": f"{tid.datum_text(when.date())} klockan {when:%H:%M}"}}

    def visa_paminnelser(self):
        q = "SELECT text, nar, for_vem FROM paminnelser WHERE klar = 0 AND nar >= ?"
        params = [datetime.now().isoformat(timespec="minutes")]
        if not self.is_owner:
            q += " AND for_vem = ?"
            params.append(self.listener)
        rows = self.con.execute(q + " ORDER BY nar", params).fetchall()
        return {"paminnelser": [dict(r) for r in rows]}

    # --- minne ---
    def kom_ihag(self, text, lager):
        if lager == "privat" and not self.is_owner:
            lager = "person"  # bara Robin kan skapa privata minnen
        return {"sparat_id": self.memory.add(text, lager, self.listener), "lager": lager}

    def glom_minne(self, id):
        return {"raderat": self.memory.forget(int(id))}

    vantande: dict | None = None  # föreslagen minnesändring som väntar på ja/nej (twin.py: Twin._bekrafta)

    def andra_minne(self, vad, nytt=""):
        """Steg 1 av 2: hitta minnet och spara förslaget. Själva ändringen görs av utfor_andring() när personen
        sagt ja (koden avgör ja/nej, inte språkmodellen, så att den aldrig kan låtsas att det är ändrat)."""
        import time
        hits = self.memory.search(vad, self.listener, self.is_owner, k=3, min_score=0.35)
        nytt = (nytt or "").strip()
        self.vantande = None
        if not hits:
            return {"hittat": None, "svar": "Jag hittar inget sådant i mitt minne. Vad är det som inte stämmer?"}
        egna = hits if self.is_owner else [h for h in hits if h["person"] == self.listener]
        if not egna:  # barn ändrar bara minnen om sig själva
            return {"hittat": hits[0]["text"], "svar": "Det där kan bara pappa ändra. Säg till honom, så fixar han det!"}
        h = egna[0]
        self.vantande = {"id": h["id"], "gammalt": h["text"], "nytt": nytt, "lager": h["lager"],
                         "person": h["person"], "t": time.time()}
        gammal = h["text"].rstrip(".")
        if nytt:
            fraga = f"Jag minns att {gammal}. Ska jag ändra det till: {nytt.rstrip('.')}?"
        else:
            fraga = f"Jag minns att {gammal}. Ska jag glömma det?"
        return {"hittat": h["text"], "nytt": nytt or None, "svar": fraga}

    # --- skolan ---
    def barnens_schema(self, barn="alla", nar="idag"):
        from . import schema
        if not self.is_owner and (barn or "alla") == "alla" and self.listener in schema.barn():
            barn = self.listener  # "vad har jag idag?" från ett barn
        return schema.schema(barn, nar or "idag")

    # --- hemmet ---
    def hemmet_status(self, vad=""):
        from . import hemmet
        return hemmet.status(vad or "", self.listener)

    def styr_hemmet(self, enhet, handling, varde=None):
        """Tolkar och kontrollerar (barnregler, aldrig låsa upp); känsliga saker sparas som förslag och tvillingen
        frågar först (ja/nej i koden, Twin._bekrafta). Repliken ('svar') kommer från koden och bygger på vad Home
        Assistant faktiskt svarade."""
        import time
        from . import hemmet
        p = hemmet.planera(enhet, handling, varde, self.listener, self.is_owner)
        if "fraga" in p:
            self.vantande = {"typ": "hem", "plan": p["utfor"], "fraga": p["fraga"], "t": time.time()}
            return {"svar": p["fraga"], "vantar_pa": "ja"}
        if "utfor" in p:
            return {"svar": hemmet.utfor(p["utfor"])}
        return {"svar": p["svar"]}

    def utfor_andring(self) -> dict | None:
        """Steg 2: personen sa ja. Det gamla minnet stängs (historiken finns kvar), det nya sparas och ersätter det.
        För hemmet: den sparade åtgärden görs."""
        v, self.vantande = self.vantande, None
        if not v:
            return None
        if v.get("typ") == "hem":
            from . import hemmet
            return {"typ": "hem", "svar": hemmet.utfor(v["plan"])}
        ny_id = None
        if v["nytt"]:
            ny_id = self.memory.add(v["nytt"], v["lager"], v["person"], vem_sa=self.listener, kalla="rättat i samtal",
                                    sakerhet=0.95)
        if ny_id != v["id"]:  # (add() förstärker i stället för att skapa om den nya meningen är nästan densamma)
            self.memory.close(v["id"], ersatt_av=ny_id)
        return {**v, "ny_id": ny_id}

    # --- träning i samtalet ---
    twin = None              # sätts av Twin (övningarna behöver tvillingens eget svar, answer_once)
    pagaende_ovning: dict | None = None  # övningen som väntar på Robins svar (twin.py: Twin._ovning)

    def starta_ovning(self, ovning="intervju", tema="valfritt"):
        """Skapar en övning precis som träningsrummet (traning.new_item, samma tabell) och sparar den som pågående.
        Robins nästa replik blir svaret (Twin._ovning). Frågan formuleras här, inte av språkmodellen."""
        import time
        from . import traning
        if ovning not in ("intervju", "ratta", "mestdu", "beratta"):
            ovning = "intervju"
        if tema not in traning.TEMAN:  # det tvillingen kan minst om
            prog = traning.progress(self.con)
            tema = min(prog, key=lambda s: (prog[s]["procent"], s))
        item = traning.new_item(self.con, self.memory.client, self.twin, tema, ovning)
        self.pagaende_ovning = {**item, "t": time.time()}
        titel = traning.TEMAN[tema][0].lower()
        f = (item.get("fraga") or "").strip()
        if ovning == "ratta":
            svar = (f"Okej, rätta mig! {f} Då skulle jag säga: {item['tvilling'].strip()} "
                    "Är det så du säger, eller hur säger du?")
        elif ovning == "mestdu":
            svar = (f"Vilken låter mest som du? {f} Förslag A: {item['tvilling'].strip()} "
                    f"Förslag B: {item['tvilling_b'].strip()} A eller B?")
        elif ovning == "beratta":
            svar = f"Okej, berätta! {f}"
        else:
            svar = f"Okej, vi pratar om {titel}! {f}"
        return {"tema": traning.TEMAN[tema][0], "ovning": ovning, "svar": svar}

    # --- intervjuläge ---
    def be_om_rostprov(self, kategori):
        # Webbservern ser anropet och märker Robins nästa sparade yttrande med kategorin.
        from . import intervju
        if kategori == "las":
            return {"kategori": kategori, "mening_att_lasa": intervju.next_sentence(self.con)}
        return {"kategori": kategori, "instruktion": intervju.VOICE.get(kategori, (0, ""))[1]}

    def intervju_amne_klart(self, amne, sammanfattning):
        from . import intervju
        intervju.mark_topic(self.con, amne, sammanfattning)
        return {"klart": amne, "status": intervju.status(self.con)}

    # --- kroppen (videon) ---
    def rorelse(self, namn):
        # Själva rörelsen görs av webbservern (twin/app), som ser verktygsanropet och lägger in gesten i videon.
        return {"gors": namn}

    def sten_sax_pase(self):
        # Slumpen väljs här (språkmodeller väljer nästan alltid sten). Webbservern visar handen: gesten med samma namn.
        val = secrets.choice(["sten", "sax", "pase"])
        return {"jag_valde": {"pase": "påse"}.get(val, val), "gest": val}
