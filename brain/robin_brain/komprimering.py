"""Minneskomprimering: samtal blir minnen (som DeerFlows summarization-krok + DeerMems uppdaterare).

Efter ett samtal (när det har varit tyst en stund) läses det som sagts sedan förra gången, och språkmodellen tar ut
det som är värt att minnas om Robin: fakta, åsikter, beteenden, fraser, relationer, tankestil, mål och rättelser,
var och en med en säkerhet. Rådata ligger kvar i samtalshistoriken och är sökbar. Bara det Robin själv säger blir
minnen om Robin; barnens samtal komprimeras inte.
"""
from . import db, llm

SYSTEM = (
    "Du läser ett samtal mellan Robin och hans digitala tvilling och tar ut det som är värt att minnas om ROBIN "
    "för att tvillingen ska bli mer lik honom. Bara det Robin själv säger eller tydligt bekräftar räknas, aldrig det "
    "tvillingen säger. Skriv varje minne som en kort, självständig mening på korrekt svenska, i tredje person med "
    "namn ('Robin tycker ...', 'Robin säger ofta ...'). Kategorier: kunskap (fakta om honom/familjen), preferens "
    "(gillar/ogillar), asikt (ställningstagande med motivering), beteende (hur han gör/reagerar), fras (ord eller "
    "uttryck han använder, citera exakt), relation (om en familjemedlem och hur han är med den), tankestil (hur han "
    "resonerar), mal (planer), rattelse (Robin rättar något tvillingen sagt eller trott). säkerhet 0.5-0.99: hur "
    "säkert det är att det stämmer och gäller över tid. Hoppa över småprat, hälsningar och tillfälligheter. Ofta finns "
    "inget att spara: svara då med en tom lista."
)


TRAINING = ("\nDet här är ett svar i träningsrummet: Robin svarar för att lära tvillingen, så det finns nästan alltid "
            "1-5 saker att spara. Spara det viktigaste.")


def extract(client, transcript: str, tema: str = "", training: bool = False) -> list[dict]:
    clean = []
    for attempt in range(2 if training else 1):
        out = llm.chat_json(client, SYSTEM + (TRAINING if training else ""),
                            (f"Tema: {tema}\n" if tema else "") + f"Samtalet:\n{transcript}\n\n"
                            'Svara som {"minnen": [{"text": "...", "kategori": "...", "sakerhet": 0.8}]}.',
                            temperature=0.2 + 0.3 * attempt)
        items = (out or {}).get("minnen") if isinstance(out, dict) else out
        for it in items or []:
            if isinstance(it, dict) and len((it.get("text") or "").strip()) > 8:
                conf = it.get("sakerhet", it.get("säkerhet", 0.7))  # modellen skriver ibland nyckeln med ä
                try:
                    conf = float(conf)
                except (TypeError, ValueError):
                    conf = 0.7
                clean.append({"text": it["text"].strip(), "kategori": it.get("kategori") or "kunskap",
                              "sakerhet": min(0.99, max(0.3, conf))})
        if clean:
            break
    return clean[:12]


def save(memory, items: list[dict], kalla: str, tema: str = "") -> list[int]:
    return [memory.add(it["text"], "privat" if it["kategori"] in ("tankestil",) else "familj", "robin",
                       it["kategori"], it["sakerhet"], kalla, tema) for it in items]


def run(con, client, memory, person: str = "robin", min_user_lines: int = 2, quiet_s: int = 45) -> dict:
    """Samtal blir minnen. Sedan minnet v2 görs det av bakgrund.efter_samtal: ett samtal i taget, alla personer,
    med datum, entiteter, källa och motsägelser. (v1 här tog allt på en gång, högst 12 fakta, och markerade ändå hela
    historiken som klar, så det mesta försvann.)"""
    from . import bakgrund
    r = bakgrund.efter_samtal(con, client, memory, quiet_s=quiet_s)
    return {"minnen": r["fakta"], "stangda": r["stangda"], "episoder": r["episoder"]}
