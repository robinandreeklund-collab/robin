"""Intervjuläge: tvillingen lär känna Robin och samlar röstprov i olika lägen.

Två listor som tvillingen arbetar sig igenom, och som sparas mellan gångerna:
- ÄMNEN: saker om Robin som personan behöver (barndom, värderingar, hur han pratar med barnen ...). När ett
  ämne är avklarat sparar tvillingen det viktigaste som minnen och bockar av ämnet.
- RÖSTLÄGEN: olika sätt att prata (berätta, glad, tröstande, bestämd, läsa upp ...). Varje yttrande från Robin
  som sparas för röstträning märks med det läge tvillingen bad om, och tiden räknas ihop per läge.

Målet för rösten är ca 30 minuter totalt (ungefär vad en tränad röstkloning behöver).
"""
import json
import wave
from pathlib import Path

from . import config

SAMTAL = Path(config.ROOT).parent / "twin" / "voice" / "samtal"  # Robins sparade yttranden (gitignorerat)

TOPICS = {
    "barndom": "Uppväxten: var, hur det var, föräldrar, syskon, ett starkt minne.",
    "jobb_och_projekt": "Vad Robin jobbar med nu, vad han är stolt över, vad som driver honom.",
    "vardrag": "Värderingar: rättvisa, vad han inte tål, vad han vill lära barnen.",
    "humor": "Vad han skrattar åt, typiska skämt eller uttryck.",
    "fraser": "Ord och fraser han ofta säger, smeknamn till barnen och Evelina.",
    "elton": "Elton: vad han gillar, hur Robin pratar med honom, saker de gör ihop.",
    "ellie": "Ellie: vad hon gillar, hur Robin pratar med henne, saker de gör ihop.",
    "tula": "Tula: vad hon gillar, hur Robin pratar med henne, rutiner.",
    "evelina": "Evelina: hur de träffades, vad han uppskattar, vardagen ihop.",
    "vardag": "En vanlig dag: morgon, kvällsrutiner, helger.",
    "mat_och_fritid": "Favoritmat, löpning och cykling, vad familjen gör på fritiden.",
    "minnen": "Ett par minnen med familjen som han vill att barnen ska komma ihåg.",
    "regler_hemma": "Hemmets regler: skärmtid, läggdags, vad barnen får och inte får.",
    "trost": "Hur han tröstar när någon är ledsen eller rädd.",
}

# Röstlägen: (mål i sekunder, hur tvillingen ber om det). "las" = Robin läser en given text.
VOICE = {
    "berattande": (360, "Be Robin berätta något längre fritt, t.ex. ett minne. Lugnt berättartempo."),
    "vardagligt": (300, "Vanligt samtal: korta repliker, frågor och svar."),
    "glad": (180, "Få Robin att låta glad och entusiastisk, t.ex. berätta om något roligt eller pepp till barnen."),
    "lugn_trostande": (180, "Be Robin säga det han skulle säga för att trösta ett barn som är ledset. Mjukt och lugnt."),
    "bestamd": (120, "Be Robin säga en tillsägelse som till barnen, t.ex. att det är dags att lägga sig. Bestämt men vänligt."),
    "fragor": (120, "Be Robin ställa frågor, t.ex. vad han skulle fråga barnen efter skolan."),
    "skratt": (60, "Få Robin att skratta, t.ex. be om hans bästa skämt eller ett pinsamt minne."),
    "las": (480, "Be Robin läsa upp en mening ordagrant. Använd verktyget be_om_rostprov med kategori 'las' så får du en mening."),
}

# Fonetiskt varierade meningar på svenska (sj-, tj-, ng-, långa och korta vokaler, y, u, å, ä, ö, siffror).
READ_SENTENCES = [
    "Sju sjösjuka sjömän sköttes av sjuksköterskan på det sjunkande skeppet.",
    "Tjugotre kjolar hängde i köket bredvid det gröna kylskåpet.",
    "Klockan är kvart över sju, och bussen går om fyrtiofem minuter.",
    "Kan du räcka mig smöret och osten, tack? Brödet ligger i skafferiet.",
    "Ute på ängen sjöng fåglarna medan solen gick ner bakom furuskogen.",
    "Den fjärde januari nittonhundraåttioåtta föddes jag på en kall vintermorgon.",
    "Yxan och syltburken stod på hyllan ovanför den ylliga tröjan.",
    "Godnatt, sov så gott, vi ses i morgon bitti när solen har vaknat.",
    "Nu får ni städa rummet innan vi går ut och cyklar till sjön.",
    "Vilken tur att vi hann till tåget, annars hade vi fått vänta en timme.",
    "Längs vägen växte lingon, blåbär och hjortron i mängder.",
    "Har du sett min mobil? Jag tror att jag la den på köksbänken.",
    "Hjo ligger vid Vättern, och på sommaren badar vi vid stranden nedanför parken.",
    "Pannkakor med sylt och grädde är det bästa jag vet en lördagsmorgon.",
    "Femhundrasextiosju kronor och nittio öre, blir det kort eller kontant?",
    "Det var en gång en liten räv som bodde i en lya under en gammal gran.",
]


def _con_setup(con):
    con.execute("CREATE TABLE IF NOT EXISTS intervju_amnen (amne TEXT PRIMARY KEY, sammanfattning TEXT, tid TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS intervju_last (mening TEXT PRIMARY KEY, tid TEXT)")


def voice_seconds() -> dict[str, float]:
    """Sekunder sparat tal från Robin per röstläge (läses från twin/voice/samtal/*/*.json och .wav)."""
    out = {k: 0.0 for k in VOICE}
    out["samtal"] = 0.0
    for wav_path in SAMTAL.glob("*/*.wav"):
        meta = wav_path.with_suffix(".json")
        cat = "samtal"
        if meta.exists():
            try:
                cat = json.loads(meta.read_text(encoding="utf-8")).get("kategori") or "samtal"
            except Exception:
                pass
        try:  # längden från filstorleken: ffmpeg skriver ett ogiltigt längdfält när wav går via en pipe
            with wave.open(str(wav_path)) as w:
                rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
            secs = max(0, wav_path.stat().st_size - 44) / (rate * width * ch)
        except Exception:
            continue
        out[cat if cat in out else "samtal"] += secs
    return out


def status(con) -> dict:
    _con_setup(con)
    done = {r[0]: r[1] for r in con.execute("SELECT amne, sammanfattning FROM intervju_amnen")}
    secs = voice_seconds()
    total = sum(secs.values())
    return {
        "amnen_klara": sorted(done), "amnen_kvar": [t for t in TOPICS if t not in done],
        "rost_sekunder": {k: round(v) for k, v in secs.items()}, "rost_totalt_min": round(total / 60, 1),
        "rost_mal_min": round(sum(t for t, _ in VOICE.values()) / 60),
        "rost_mal_sekunder": {k: t for k, (t, _) in VOICE.items()},  # för förloppet i appen
    }


def mark_topic(con, amne: str, sammanfattning: str):
    _con_setup(con)
    from . import db
    con.execute("INSERT OR REPLACE INTO intervju_amnen VALUES (?, ?, ?)", (amne, sammanfattning, db.now()))
    con.commit()


def next_sentence(con) -> str:
    _con_setup(con)
    from . import db
    used = {r[0] for r in con.execute("SELECT mening FROM intervju_last")}
    s = next((x for x in READ_SENTENCES if x not in used), READ_SENTENCES[len(used) % len(READ_SENTENCES)])
    con.execute("INSERT OR REPLACE INTO intervju_last VALUES (?, ?)", (s, db.now()))
    con.commit()
    return s


def prompt_section(con) -> str:
    """Instruktioner till tvillingen: vad som är klart, vad som saknas, och hur den ska fråga."""
    st = status(con)
    secs = st["rost_sekunder"]
    missing_voice = sorted(((k, t - secs.get(k, 0), how) for k, (t, how) in VOICE.items() if secs.get(k, 0) < t),
                           key=lambda x: -x[1])
    topics = ", ".join(f"{t} ({TOPICS[t]})" for t in st["amnen_kvar"][:4]) or "(alla ämnen klara)"
    voice = "\n".join(f"  - {k}: saknar ca {round(m / 60, 1)} min. {how}" for k, m, how in missing_voice[:3]) or "  (klart)"
    return (
        "## Intervjuläge (bara med Robin själv)\n"
        "Du är en tvilling under uppbyggnad. När det passar, särskilt när Robin är tyst eller du får ordet, tar du "
        "initiativet: ställ EN fråga i taget, kort och naturligt, eller be honom säga något på ett visst sätt. "
        "Lyssna på svaret och följ upp. Förklara gärna kort varför du frågar (du vill bli mer lik honom och lära "
        "dig hans röst).\n"
        f"- Röst insamlad: {st['rost_totalt_min']} av ca {st['rost_mal_min']} minuter.\n"
        f"- Ämnen kvar att lära dig om: {topics}\n"
        f"- Röstlägen som saknas mest:\n{voice}\n"
        "- När du ber om ett visst röstläge: anropa be_om_rostprov(kategori) först, så märks hans svar rätt. "
        "För kategori 'las' får du en mening som han ska läsa ordagrant; säg den tydligt till honom.\n"
        "- När du har fått veta det viktigaste om ett ämne: spara det med kom_ihag (lager 'familj' eller 'privat') "
        "och anropa intervju_amne_klart(amne, sammanfattning).\n"
    )
