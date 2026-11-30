"""Verktyg tvillingen kan använda (OpenAI-format för tool calling).

Hårda regler ligger här: verktyg som lyssnaren inte får använda skickas inte ens till modellen, och
argumenten kontrolleras igen när verktyget körs.
"""
import json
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
    "rorelse": _fn(
        "rorelse",
        "Gör en rörelse med huvudet i videon. Använd när någon ber dig titta åt ett håll, nicka eller skaka på "
        "huvudet, och ibland av dig själv för att förstärka det du säger (nicka när du håller med). Höger och "
        "vänster är DIN höger och vänster.",
        {"namn": {"type": "string", "enum": ["titta_hoger", "titta_vanster", "titta_upp", "titta_ner",
                                             "luta_huvudet", "nicka", "skaka_huvudet"]}},
        ["namn"]),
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
OWNER_ONLY = {"glom_minne", "be_om_rostprov", "intervju_amne_klart"}

CHILD_TOOLS = ["lagg_till_inkop", "visa_inkopslista", "bocka_av_inkop", "skapa_paminnelse", "visa_paminnelser",
               "kom_ihag", "rorelse"]


def tools_for(is_owner: bool) -> list[dict]:
    names = ALL_TOOLS if is_owner else CHILD_TOOLS
    return [ALL_TOOLS[n] for n in names]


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
        who = (for_vem or self.listener).lower()
        if not self.is_owner and who != self.listener:
            who = self.listener  # barn skapar bara påminnelser åt sig själva
        self.con.execute("INSERT INTO paminnelser (text, nar, for_vem, skapad_av) VALUES (?, ?, ?, ?)",
                         (text, when.isoformat(timespec="minutes"), who, self.listener))
        self.con.commit()
        return {"skapad": {"text": text, "nar": when.isoformat(timespec="minutes"), "for_vem": who}}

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
