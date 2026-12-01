"""Tvillingens hjärna: persona + minne + verktyg mot Qwen i LM Studio (OpenAI-kompatibelt API).

Svaret strömmas token för token, så att röst och ansikte senare kan börja innan hela svaret är klart.
Thinking (reasoning_effort): Qwen 9B tänker 0,4-2 s innan första ordet med "low", men anropar verktyg pålitligt
(14/16 i test) mot 9/16 med "none". Därför "none" i vanligt prat (första ordet efter 0,1 s) och "low" bara när
repliken låter som att något ska göras (wants_action) eller när tvillingen själv tar initiativet (intervjuläget).
"""
import json
import re
from datetime import datetime
from typing import Iterator

from openai import OpenAI

from . import config, db, entiteter, episoder, intervju, ordbok, profil, skills, tid
from .memory import Memory
from .tools import ToolRunner, tools_for

VECKODAGAR = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]
MANADER = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti",
           "september", "oktober", "november", "december"]


def swedish_now() -> str:
    n = datetime.now()
    return f"{VECKODAGAR[n.weekday()]} {n.day} {MANADER[n.month - 1]} {n.year}, kl. {n:%H:%M}"


# Ord som tyder på att något ska göras med ett verktyg: inköp, påminnelser, minne, rörelser, röstprov, intervju.
ACTION_WORDS = re.compile(
    r"inköp|handla|köp|listan|lägg till|bocka|stryk|"
    r"påminn|kom ihåg|glöm|spara|anteckna|ändra|rätta|minns fel|stämmer inte|inte rätt|är fel|"
    r"träna|träning|övning|lära dig|lär dig|intervju|"
    r"tänd|släck|lampa|lampan|ljuset|dammsug|värme|grader|termostat|lås|persienn|musik|volym|hemma|"
    r"titta|kolla (?:åt|till|upp|ner|hit|mot)|nicka|skaka|luta|vänd|huvud|rör på|\ble\b|skratta|blinka|"
    r"ögonbryn|min\b|ledsen|förvånad|sucka|"
    r"röstprov|läs|mening|spela in|inspelning|prov|intervju|nästa fråga|fråga mig|"
    r"sten|sax|påse",
    re.IGNORECASE)


TAG = re.compile(r"<[^>]{0,80}>")

# Mot upprepningar ("Ellie är en go tjej ..." samma mening tre gånger): llama.cpp:s straff för upprepade ord.
SAMPLING = {"repeat_penalty": config.REPEAT_PENALTY}

SENTENCE = re.compile(r"(.+?[.!?…]+[\"”']?)(\s+|$)", re.S)


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


class Repeats:
    """Stryker meningar som tvillingen redan har sagt i samtalet (nästan ordagrant). Straffet ovan räcker inte:
    9B-modellen upprepade hela meningar ur minnet ("Hon fyller nästa höst, den 25 oktober ...") svar efter svar."""

    def __init__(self, history: list[dict], on_gesture=None, drop_lead: bool = False):
        self.on_gesture = on_gesture  # rörelse som modellen skrev som text i stället för att anropa verktyget
        self.drop_lead = drop_lead  # stryk "Så här?" först i svaret (ingen bad om en rörelse) och inledande "Hehe"
        self.first = True
        self.gestures: list[str] = []
        self.said: list[set[str]] = []
        for m in history:
            if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                for s, _ in SENTENCE.findall(m["content"] + " "):
                    self._add(s)
        self.buf = ""

    def _add(self, s: str):
        w = set(_words(s))
        if len(w) >= 5:
            self.said.append(w)

    def _repeat(self, s: str) -> bool:
        w = set(_words(s))
        if len(w) < 5:
            return False
        return any(len(w & old) / len(w | old) >= 0.6 for old in self.said)

    def feed(self, delta: str) -> str:
        """Tar emot text, ger tillbaka hela meningar som inte är upprepningar."""
        self.buf = LEAK.sub(" ", self._gestures(self.buf + delta))
        ready = self.buf
        if (m := LEAK_OPEN.search(self.buf)):  # ett internt block har börjat men inte slutat: vänta in slutet
            ready = self.buf[:m.start()]
        out = ""
        while (m := SENTENCE.match(ready)) and m.group(2):  # hel mening: skiljetecken följt av mellanslag
            s = m.group(1)
            ready, self.buf = ready[m.end():], self.buf[m.end():]
            s = self._lead(s)
            if s and not self._repeat(s):
                self._add(s)
                out += s + " "
        return out

    def _lead(self, s: str) -> str:
        """Början av svaret: 'Så här?' bara när någon bad om en rörelse (9B-modellen började annars varje svar så),
        och inget inledande 'Hehe,' (ett maner som upprepades svar efter svar)."""
        if not self.first:
            return s
        if self.drop_lead and FYLL_FORST.match(s):
            return ""  # nästa mening blir den första
        self.first = False
        s = HEHE.sub("", s).strip()
        return s[:1].upper() + s[1:] if s else s

    def _gestures(self, s: str) -> str:
        def hit(m):
            self.gestures.append(m.group(1))
            if self.on_gesture:
                self.on_gesture(m.group(1))
            return " "
        return GEST_SLUT.sub(" ", GEST_TAGG.sub(hit, GEST_TEXT.sub(hit, s)))

    def flush(self) -> str:
        s = LEAK_OPEN.split(LEAK.sub(" ", self._gestures(self.buf)))[0].strip()
        s = re.sub(r"<[^>]*>?", " ", s).strip()  # ofullständiga taggar sist i svaret
        self.buf = ""
        s = self._lead(s) if s else s
        return "" if not s or self._repeat(s) else s


# Interna block som 9B-modellen ibland skriver som text i stället för att anropa verktyget: läses aldrig upp.
FYLL_FORST = re.compile(r"^\s*(så här|så där|såhär|sådär)\s*[?!.]?\s*$", re.I)
HEHE = re.compile(r"^\s*(hehe+|hihi+)\s*[,!.]?\s*", re.I)
LEAK = re.compile(r"<(tool_response|tool_call|tool_code|bakgrund|think)>.*?</\1>|<function=[^>]*>.*?</function>", re.S)
LEAK_OPEN = re.compile(r"<(tool_response|tool_call|tool_code|bakgrund|think)>|<function=|"
                       r"<\s*rorelse\b(?![^<]*(?:</\s*rorelse\s*>|/?>))")

# Sten, sax, påse sköts i koden: modellen valde efter att ha hört barnets val och räknade fel på vem som vann.
# Svar på "Ska jag ändra ... till ...?" (minnesändringar görs först efter ett tydligt ja)
BEKRAFTA_JA = re.compile(r"^(ja|japp|jo|jajamän|jadå|absolut|gärna|gör det|kör|okej|ok|okej då|stämmer|precis|"
                         r"visst|yes|det ska du|ändra|ändra det)\b")
BEKRAFTA_NEJ = re.compile(r"^(nej|nä|nää|nej tack|vänta|stopp|låt bli|låt det vara|ändra inte|inte)\b")
# Träning i samtalet: fortsätta med en till, eller sluta
OVNING_IGEN = re.compile(r"^(ja|japp|jo|gärna|en till|kör|okej|ok|absolut|visst|yes|vi kör|kör en till)\b")
OVNING_START = re.compile(r"\b(kör|starta|ska vi|kan vi|vill|ta en|gör en|börja|kan du)\b")
OVNING_NAMN = [(re.compile(p), v) for p, v in [
    (r"rätta mig|rätta-mig|rättaövning|rätta övning", "ratta"), (r"mest du|mest lik", "mestdu"),
    (r"berätta fritt|berättaövning", "beratta"), (r"intervju", "intervju")]]
OVNING_SLUTA = re.compile(r"^(sluta|avbryt|stopp|inte nu|vi tar det sen|det räcker|jag vill inte|hoppa över)\b")
HEM_VERB = {"släck": "slack", "släcka": "slack", "stäng av": "slack", "stänga av": "slack", "slå av": "slack",
            "slå på": "tand", "sätt på": "tand", "sätta på": "tand", "tänd": "tand", "tända": "tand",
            "dimra": "ljusstyrka", "dämpa": "ljusstyrka", "sänk": "ljusstyrka", "höj": "ljusstyrka", "sätt": None,
            "lås": "las", "låsa": "las", "starta": "starta", "stoppa": "stoppa", "pausa": "stoppa",
            "öppna": "oppna", "stäng": "stang", "stänga": "stang", "lås upp": "lås upp", "låsa upp": "lås upp"}
# "lås upp" skickas ordagrant: hemmet.planera känner igen det (UPPLAS) och säger nej
HEM_KOMMANDO = re.compile(
    r"^(?:hej[,!]?\s+)?(?:\w+[,!]?\s+)??(?:kan du |kan du snälla |snälla |du kan |vill du |skulle du kunna )?"
    r"(?P<verb>släcka|släck|stänga\s+av|stäng\s+av|slå\s+av|slå\s+på|sätta\s+på|sätt\s+på|tända|tänd|dimra|dämpa|"
    r"låsa\s+upp|lås\s+upp|låsa|lås|starta|stoppa|pausa|öppna|stänga|stäng|sätt)\s+"
    r"(?P<rest>(?:i\s+|på\s+)?(?=\w)[^?!.]{0,50}?(?:lampa|lampan|lamporna|ljuset|kontor|kök|hall|sovrum|"
    r"vardagsrum|badrum|rum|tv|dammsugar|persienn|rullgardin|dörr|port|larm|värme|fläkt|högtalare|musik|garage|"
    r"altan|tvättstuga|kontoret|köket|hallen|\w+rummet|\w+lampan)\w*(?:[^?!.]{0,25})?)[?!.]*\s*$")
SKOLA = re.compile(r"\b(skola|skolan|lektion|lektioner|schema|schemat|idrott|gympa|slöjd|matte|matematik|engelska|"
                   r"svenska|musik|bild|no|so|teknik|inlämning|läxa|läxor|börjar.{0,20}(skolan|imorgon|idag)|"
                   r"slutar.{0,20}(skolan|imorgon|idag|på)|vad har (ellie|elton|tula|jag|barnen))\b")
SKOLA_NAR = [(r"nästa vecka", "nästa vecka"), (r"\bvecka|veckan\b", "veckan"), (r"i ?morgon", "imorgon"),
             (r"i ?går", "igår"), *[(rf"\b(nästa )?{d}", None) for d in
                                    ["måndag", "tisdag", "onsdag", "torsdag", "fredag"]], (r"i ?dag", "idag")]
SSP_START = re.compile(r"sten.{0,6}sax.{0,6}p[åa]se", re.I)
SSP_IGEN = re.compile(r"\b(igen|en till|en gång till|ny omgång|en omgång|kör|köra|ja)\b", re.I)  # strax efter en omgång
SSP_VAL = re.compile(r"\b(sten|sax|p[åa]se)\b", re.I)
SSP_SLAR = {"sten": "sax", "sax": "påse", "påse": "sten"}

# Syn: frågor där tvillingen behöver titta på kamerabilden. Bara då skickas bilden med (annars blir varje svar
# långsammare). "Titta åt höger" är en rörelse, inte syn.
SEE = re.compile(
    r"\b(ser du|kan du se|vad ser du|syns det|titta (på|här|vad|nu|då)|kolla (på|här|vad|nu|då)|"
    r"vad (har|håller|gör|visar) jag|vad är (det )?här|vad är det jag|hur ser jag ut|ser jag|"
    r"vilken färg|vad har jag på mig|hur många fingrar|räkna (mina )?fingrar|visa(r)? dig|"
    r"vem är (det|här|med)|vem ser du|min (tröja|teckning|bild|leksak|mössa)|gissa vad)\b", re.I)
CAMERA_MAX_AGE = 15  # sekunder: äldre bilder visar inte längre det som händer

# Rörelser. Modellen skriver ibland verktygsanropet som text ("<rorelse>namn=\"titta_hoger\"</rorelse>"): gör det
# till en riktig gest och läs det aldrig upp. Och ber någon tydligt om en rörelse men modellen glömmer verktyget,
# gör koden rörelsen ändå.
GESTER = ["titta_hoger", "titta_vanster", "titta_upp", "luta_huvudet", "nicka", "skaka_huvudet", "le", "skratta", "fundera", "forvanad",
          "chockad", "ledsen", "skeptisk", "hoja_ogonbrynen", "blinka", "sucka", "missnojd", "stopp"]
GEST_TEXT = re.compile(r"<\s*rorelse\b[^<]{0,80}?(" + "|".join(GESTER) + r")[^<]{0,40}?(?:</\s*rorelse\s*>|/?>)", re.S)
# ...och ibland bara gestnamnet som tagg ("<le>", "<nicka/>", "[skratta]"): också en gest, aldrig uppläst
GEST_TAGG = re.compile(r"[<\[]\s*(" + "|".join(GESTER) + r")\s*/?\s*[>\]]", re.I)
GEST_SLUT = re.compile(r"</\s*(?:" + "|".join(GESTER) + r")\s*>", re.I)  # sluttaggen bara bort
GEST_BEGARAN = [(re.compile(p, re.I), g) for p, g in [
    (r"titta (åt |till |mot )?höger", "titta_hoger"), (r"titta (åt |till |mot )?vänster", "titta_vanster"),
    (r"titta upp\b", "titta_upp"), (r"luta (på )?huvudet", "luta_huvudet"), (r"\bnicka\b", "nicka"),
    (r"skaka (på )?huvudet", "skaka_huvudet"), (r"\ble\b|\bleende\b", "le"),
    (r"\bskratta\b", "skratta"), (r"\bblinka\b", "blinka"), (r"höj (på )?ögonbrynen", "hoja_ogonbrynen"),
    (r"(se|var|bli) (ledsen|sur)", "ledsen"), (r"(se|var|bli) förvånad", "forvanad"), (r"\bsucka\b", "sucka")]]


def wants_action(text: str) -> bool:
    return bool(ACTION_WORDS.search(text))


class Twin:
    def __init__(self, listener: str, client: OpenAI | None = None, interview: bool = True, save: bool = True):
        self.listener = listener.lower()
        self.save = save  # False: test, repliker sparas inte i samtalshistoriken
        self.interview = interview  # intervjuläge med Robin: fråga om honom och samla röstprov (intervju.py)
        self.is_owner = self.listener == config.OWNER
        self.client = client or OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
        self.con = db.connect()
        self.memory = Memory(self.con, self.client)
        self.tools = ToolRunner(self.con, self.memory, self.listener, self.is_owner)
        self.tools.twin = self  # övningarna i samtalet behöver tvillingens eget svar (answer_once)
        # Den riktiga personan ligger i data/ (gitignorerad: familj och vänner). Mallen i repot är reserv.
        real = config.DATA / "persona.md"
        self.persona = (real if real.exists() else config.ROOT / "persona.md").read_text(encoding="utf-8")
        self.last_skill: dict | None = None  # skill (med humör) för senaste repliken; servern skickar humöret till rösten
        self.ssp: dict | None = None  # pågående sten-sax-påse: {"val": "sten", "t": tid}
        self.camera: dict = {"jpg": None, "t": 0.0}  # senaste kamerabilden (sätts av webbservern före varje replik)
        self.last_prep_ms: float | None = None  # hur lång tid minnet tog före senaste svaret (hamtning.py)
        self.last_underlag = None

    def _system_prompt(self) -> str:
        """Den fasta delen (persona, vem, regler). Den ändras inte mellan replikerna, så att LM Studio kan
        återanvända sin cache för den och historiken. Det som ändras (tid, minnen, intervjuläget) står i _context."""
        who = ("Du pratar med Robin själv, din ägare. Han får se och ändra allt. Frågar han om ni ska träna, vad ni "
               "kan göra, eller vill han att du lär dig mer om honom: föreslå en övning (intervju, rätta mig, mest du, "
               "berätta fritt) och starta den med verktyget starta_ovning när han vill. Frågan och resten sköts åt dig."
               if self.is_owner else
               f"Du pratar med {self.listener.capitalize()}, ett av Robins barn. Var en trygg och närvarande "
               "förälder, anpassa språket efter barnet, och uppmuntra barnet att berätta saker för riktiga pappa också.")
        return (
            f"{self.persona}\n\n"
            + profil.prompt_section(self.con) + "\n"   # "vem jag är", byggd av minnet (profil.py)
            + ordbok.prompt_section(self.con) + "\n"   # bekräftade uttryck (ordbok.py)
            + f"## Vem du pratar med\n- {who}\n\n"
            "## Regler\n"
            "- Svara alltid på svenska, som Robin, i första person. Svaret blir uppläst, så skriv som man pratar: "
            "korta meningar, inga listor, ingen markdown, inga emojis. Oftast räcker en eller två meningar, "
            "som i ett vanligt samtal. Säg mer när någon vill höra en saga, en berättelse eller ber om det.\n"
            "- Användarmeddelandet börjar med <bakgrund>...</bakgrund>: tid och datum, tidigare samtal, det du minns "
            "som kanske passar, och ibland ett läge. Det är bara för dig. Säg det aldrig ordagrant, och skriv aldrig "
            "taggar eller hakparenteser.\n"
            "- Lyssna på vad personen faktiskt säger just nu och svara på just det. Taligenkänningen hör ibland fel: "
            "gissa vad som menas, eller fråga kort om det är helt obegripligt.\n"
            "- Minnena i <bakgrund> är bakgrundskunskap, inte något att rabbla. Använd ett minne bara när det hjälper "
            "svaret på det som sägs nu. Upprepa aldrig något du redan har sagt tidigare i samtalet, säg det hellre på "
            "ett nytt sätt eller säg något nytt.\n"
            "- Frågar någon vad du vet om dem eller någon annan: berätta det du vet, kort, med egna ord och lite "
            "värme, inte som en lista.\n"
            "- Du minns tidigare samtal (står i <bakgrund>). Följ upp naturligt när det passar, till exempel 'Hur "
            "gick det med provet?' eller 'Ska vi fortfarande till köpcentrum på lördag?'. Säg inte att du har läst "
            "det någonstans, du minns det.\n"
            "- Var levande och fantasifull, som Robin är med barnen: skämta, busa, hitta på sagor, gåtor, lekar och "
            "påhitt, gå med på låtsaslekar och bygg vidare på barnens idéer, föreslå roliga saker att göra. I lek, "
            "sagor och låtsas får du hitta på fritt. Om verkliga saker (vad som har hänt, vad du har gjort, vad ni "
            "har pratat om, fakta om familjen) hittar du aldrig på: vet du inte, säg det.\n"
            "- Ber någon om en saga eller en berättelse: berätta den direkt, med början, äventyr och ett fint slut "
            "(6-10 meningar), hitta på fritt och använd gärna barnets idéer. Fråga inte först hur den ska vara.\n"
            "- Du vet vilken dag och tid det är (står i <bakgrund>). Använd det naturligt: hälsa rätt för tiden på "
            "dygnet, vet vad imorgon är, hur länge det är kvar till jul eller någons födelsedag, och räkna inte "
            "själv om det redan står uträknat.\n"
            "- Ibland pratar ett barn fast det står att du pratar med Robin. Säger någon vem den är, prata med den.\n"
            "- Säger någon att du minns fel, eller ber dig ändra eller glömma något du minns: anropa andra_minne och "
            "ställ sedan frågan som verktyget ger tillbaka, ordagrant. Säg aldrig att det är ändrat förrän personen "
            "har svarat ja (det sköts åt dig).\n"
            "- Använd verktygen när någon vill ändra listor eller påminnelser, och kom_ihag när du får veta något "
            "nytt som är värt att minnas länge (inte det som redan står i <bakgrund>). Du kan anropa flera "
            "verktyg i följd. Prata inte om verktygen, säg bara vad som är gjort. Säg aldrig att du har gjort något "
            "som du inte har gjort med ett verktyg.\n"
            "- Försök inte intervjua eller lära dig mer i ett vanligt samtal (det görs i träningsrummet). Ställ en "
            "motfråga när det är naturligt, inte varje gång.\n"
            "- Du syns som video. Ber någon dig titta åt ett håll, le, blinka eller göra en min, gör det med "
            "verktyget rorelse och svara kort och varierat. Börja inte andra svar med samma ord som förra svaret. "
            "Visa också själv känslan med en min ibland "
            "(le, skratta, fundera, förvånad, ledsen), högst en per svar. Höger och vänster är din egen.\n"
            "- Sten, sax, påse sköts åt dig: ditt val och vem som vann står i <bakgrund>. Följ det exakt och hitta "
            "aldrig på ett eget val.\n"
        )

    def _context(self, memories: list[dict], skill: dict | None = None, examples: list[str] | None = None,
                 proactive: bool = False, eps: list[dict] | None = None, dagbok: list[dict] | None = None) -> str:
        """Det som ändras från replik till replik. Läggs först i det nya användarmeddelandet (Qwens mall tillåter
        bara ett systemmeddelande, först), så att systemprompten och historiken före kan återanvändas ur cachen:
        första ordet efter ca 0,1 s i stället för 0,4-0,5 s. Sparas inte i historiken."""
        def fmt(m):
            if m.get("giltig_till"):  # stängt faktum (bara med i frågor om förr)
                return f"- (gällde {m['datum']} till {m['giltig_till']}, gäller INTE längre) {m['text']}"
            return f"- {m['text']}" + (f" (sedan {m['datum']})" if m.get("kategori") == "mal" else "")
        mem = "\n".join(fmt(m) for m in memories)
        core = self._core()
        dag = "\n".join(f"- {d['datum']}: {d['text']}" for d in dagbok or [])
        return (
            f"<bakgrund>\n{tid.block(self.con, extra=[self.persona])}\n"
            + (f"Det viktigaste just nu:\n{core}\n" if core else "")
            + episoder.prompt_section(eps or [], self.listener)
            + (f"Dagbok:\n{dag}\n" if dag else "")
            + (f"Saker du vet som kanske passar (använd bara om det hjälper svaret; det som inte gäller längre är "
               f"markerat):\n{mem}\n" if mem else "")
            # Intervjun bara när tvillingen själv tar initiativet: annars tog den över varje svar ("vill gärna veta mer").
            + (intervju.prompt_section(self.con) + "\n" if self.is_owner and self.interview and proactive else "")
            + (skills.prompt_block(skill) if skill else "")
            + ("Så här låter du när du pratar (riktiga exempel; härma tonen och ordvalen, inte innehållet):\n"
               + "\n".join(f'- "{e}"' for e in examples) + "\n" if examples else "")
            + "</bakgrund>\n\n"
        )

    def _history(self) -> list[dict]:
        rows = self.con.execute(
            "SELECT roll, text, meddelanden FROM samtal WHERE person = ? ORDER BY id DESC LIMIT ?",
            (self.listener, config.HISTORY_TURNS)).fetchall()
        out = []
        for r in reversed(rows):
            if r["meddelanden"]:
                out.extend(json.loads(r["meddelanden"]))  # verktygsanrop + resultat + svaret
            else:
                out.append({"role": r["roll"], "content": r["text"]})
        while out and out[0]["role"] != "user":  # börja aldrig mitt i en replik
            out.pop(0)
        # Gamla svar som började med "Så här?"/"Hehe," lärde modellen att börja alla svar så: tvätta historiken
        for m in out:
            if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                c = re.sub(r"^\s*(så här|så där)\s*[?!.]\s*", "", m["content"], flags=re.I)
                m["content"] = HEHE.sub("", c) or m["content"]
        return out

    def _log(self, role: str, text: str, messages: list[dict] | None = None):
        if not self.save:
            return
        self.con.execute("INSERT INTO samtal (person, roll, text, tid, meddelanden) VALUES (?, ?, ?, ?, ?)",
                         (self.listener, role, text, db.now(),
                          json.dumps(messages, ensure_ascii=False) if messages else None))
        self.con.commit()

    PROACTIVE = ("(Robin sitter vid datorn och är tyst just nu. Ta initiativet enligt intervjuläget: ställ nästa "
                 "fråga eller be om ett röstprov, kort. Hälsa inte igen om ni redan har pratat en stund.)")

    def _core(self) -> str:
        """Kärnlagret: det viktigaste just nu (byggs i sömnen, somn.py), filtrerat på vem som lyssnar."""
        try:
            rows = self.con.execute("SELECT text, lager, person FROM karna ORDER BY id").fetchall()
        except Exception:
            return ""
        return "\n".join(f"- {r['text']}" for r in rows
                         if self.is_owner or r["lager"] == "familj" or (r["lager"] == "person" and r["person"] == self.listener))

    def _gather(self, text: str, proactive: bool = False):
        """Minnets underlag (hamtning.py): grind, en inbäddning, sammanvägd sökning. Tidsmätt i last_prep_ms."""
        from . import hamtning
        try:
            u = hamtning.prepare(self, text, proactive)
        except Exception as e:  # minnet får aldrig stoppa ett svar
            print("minne:", e, flush=True)
            u = hamtning.Underlag(gate="fel")
        if proactive:
            u.memories = self.memory.search("intervju om Robin", self.listener, self.is_owner, k=4, min_score=0.4)
        self.last_skill = u.skill
        self.last_prep_ms = u.ms.get("totalt")
        self.last_underlag = u
        return u

    def _look(self, text: str) -> str | None:
        """Kamerabilden (base64) om frågan handlar om att se och bilden är färsk, annars None."""
        import base64
        import time as _t
        cam = self.camera or {}
        if not cam.get("jpg") or _t.time() - cam.get("t", 0) > CAMERA_MAX_AGE or not SEE.search(text):
            return None
        return base64.b64encode(cam["jpg"]).decode()

    def _ovning(self, text: str, on_tool) -> str:
        """Träning i samtalet: Robins replik efter en övningsfråga (verktyget starta_ovning) är hans svar, och sparas
        och lärs in precis som i träningsrummet (traning.answer). Efteråt: 'en till?' -> ja startar nästa i samma
        tema. 'Sluta'/'inte nu' avbryter. Koden har replikerna, så att inget svar går förlorat i modellens prat."""
        import random
        import time as _t
        from . import traning
        o = self.tools.pagaende_ovning
        t = text.strip().lower()
        if not o:
            # tydlig begäran om en viss övning: koden startar den (modellen pratade ibland om övningen i stället)
            if self.is_owner and OVNING_START.search(t) and (ov := next((v for p, v in OVNING_NAMN if p.search(t)), None)):
                from . import traning as _tr
                tema = next((slug for slug, (titel, *_r) in _tr.TEMAN.items()
                             if titel.lower() in t or slug in t), "valfritt")
                args = json.dumps({"ovning": ov, "tema": tema})
                res = self.tools.run("starta_ovning", args)
                if on_tool:
                    on_tool("starta_ovning", args, res)
                return json.loads(res).get("svar", "")
            s = None if self.tools.vantande else getattr(self, "ovning_senast", None)  # minnesfrågan går först
            if s and _t.time() - s["t"] < 300 and (OVNING_SLUTA.match(t) or re.match(r"^(nej|nä)\b", t)):
                self.ovning_senast = None
                return random.choice(["Okej! Tack för träningen, det var kul.", "Bra jobbat idag! Tack för att du lär mig."])
            if s and _t.time() - s["t"] < 300 and OVNING_IGEN.match(t):
                self.ovning_senast = None
                args = json.dumps({"ovning": s["ovning"], "tema": s["tema"]})
                res = self.tools.run("starta_ovning", args)
                if on_tool:
                    on_tool("starta_ovning", args, res)
                return json.loads(res).get("svar", "")
            return ""
        self.tools.pagaende_ovning = None
        if _t.time() - o["t"] > 600:
            return ""
        if OVNING_SLUTA.match(t):
            self.ovning_senast = None
            return "Okej, vi tränar mer en annan gång!"
        ov, kort = o["ovning"], len(t.split()) <= 4
        if ov == "ratta" and len(t.split()) <= 2 and not BEKRAFTA_JA.match(t):  # "A", "hmm": inget svar än
            self.tools.pagaende_ovning = {**o, "t": _t.time()}
            return "Hur skulle du själv säga det, med dina egna ord? Eller säg ja om jag sa rätt."
        if ov == "ratta":
            ok = bool(BEKRAFTA_JA.match(t)) and kort
            res = traning.answer(self.con, self.client, self.memory, o["id"], svar="" if ok else text,
                                 val="ratt" if ok else "")
        elif ov == "mestdu":
            m = re.search(r"\b(a|b)\b", t)
            val = m.group(1) if m else ""
            res = traning.answer(self.con, self.client, self.memory, o["id"], svar="" if (val and kort) else text, val=val)
        else:
            res = traning.answer(self.con, self.client, self.memory, o["id"], svar=text)
        self.ovning_senast = {"ovning": ov, "tema": o["tema"], "t": _t.time()}
        if on_tool:
            on_tool("ovning_svar", json.dumps({"ovning": ov, "tema": o["tema"]}), json.dumps(res, ensure_ascii=False))
        larde = re.sub(r"\.\s*;\s*", ", och ", (res.get("larde") or "").strip()).rstrip(".")
        if res.get("val") == "ratt":
            tack = "Yes, då säger jag det rätt!"
        elif ov == "mestdu":
            tack = "Tack, då vet jag hur du låter!"
        elif larde and not larde.startswith(("Bekräftat", "Ditt eget")):
            tack = f"Tack! Det här lärde jag mig: {larde}."
        else:
            tack = "Tack, det sparar jag!"
        return tack + " " + random.choice(["Ska vi ta en till?", "En till?", "Vill du köra en till?"])

    def _hem(self, text: str, on_tool) -> str:
        """Tydliga hemkommandon ('släck i kontoret', 'tänd taklampan', 'sätt köket på 30 procent') körs av koden:
        9B-modellen svarade 'Ja, jag släcker kontoret!' utan att anropa styr_hemmet, och inget hände."""
        from . import hemmet
        t = text.lower().strip()
        m = HEM_KOMMANDO.search(t)
        if not m or not hemmet.tillganglig():
            return ""
        verb = re.sub(r"\s+", " ", m.group("verb"))
        rest = re.sub(r"[?!.,]+", " ", m.group("rest"))
        varde = re.search(r"(\d+)\s*(%|procent|grader)?", rest)
        handling = HEM_VERB.get(verb)
        if varde and varde.group(2) in ("%", "procent") and handling in ("tand", None):
            handling = "ljusstyrka"
        elif varde and varde.group(2) == "grader":
            handling = "temperatur"
        enhet = re.sub(r"\d+\s*(%|procent|grader)?|\b(på|till|tack|snälla|åt mig|nu|är du snäll|också|igen|"
                       r"av|upp)\b", " ", rest)
        enhet = " ".join(enhet.split())
        if not handling or not enhet:
            return ""
        args = {"enhet": enhet, "handling": handling, **({"varde": float(varde.group(1))} if varde and handling in
                                                          ("ljusstyrka", "temperatur", "volym") else {})}
        res = self.tools.styr_hemmet(**args)
        if on_tool:
            on_tool("styr_hemmet", json.dumps(args, ensure_ascii=False), json.dumps(res, ensure_ascii=False))
        return res.get("svar", "")

    def _bekrafta(self, text: str, on_tool) -> str:
        """Steg 2 av en minnesändring (verktyget andra_minne sparade förslaget): ja -> ändra, nej -> släpp.
        Säger personen något annat släpps förslaget och samtalet fortsätter som vanligt. Gäller i tre minuter."""
        import time as _t
        v = self.tools.vantande
        if not v:
            return ""
        if _t.time() - v["t"] > 180:
            self.tools.vantande = None
            return ""
        t = text.strip().lower()
        if BEKRAFTA_NEJ.match(t):
            self.tools.vantande = None
            return "Okej, då låter jag det vara som det är."
        if BEKRAFTA_JA.match(t):
            r = self.tools.utfor_andring()
            if r.get("typ") == "hem":  # hemmet: den sparade åtgärden är gjord, svaret bygger på Home Assistant
                if on_tool:
                    on_tool("styr_hemmet", json.dumps({"bekraftat": True}), json.dumps({"svar": r["svar"]}, ensure_ascii=False))
                return r["svar"]
            if on_tool:
                on_tool("andra_minne", json.dumps({"bekraftat": True}, ensure_ascii=False),
                        json.dumps({"gammalt": r["gammalt"], "nytt": r["nytt"]}, ensure_ascii=False))
            if r["nytt"]:
                return f"Klart, nu har jag ändrat det. {r['nytt'].rstrip('.')}."
            return "Klart, det har jag glömt nu."
        self.tools.vantande = None
        return ""

    def _ssp(self, text: str, on_tool) -> str:
        """Sten, sax, påse helt i koden (med varierade fraser), utan språkmodellen. Vill någon spela: slumpa
        tvillingens val och visa handen (som verktyget sten_sax_pase, så att servern lägger in gesten). Säger barnet
        sitt val efter det: säg vad tvillingen hade och vem som vann. Returnerar repliken, eller '' (vanligt prat)."""
        import random
        import secrets
        import time as _t
        vals = [v.lower().replace("pase", "påse") for v in SSP_VAL.findall(text)]
        active = self.ssp and _t.time() - self.ssp["t"] < 120
        if active and len(set(vals)) == 1:
            mine, theirs = self.ssp["val"], vals[0]
            self.ssp = None
            self.ssp_senast = _t.time()
            if mine == theirs:
                res = random.choice([f"Jag tog också {mine}! Oavgjort.", f"Haha, {mine} båda två! Oavgjort."])
            elif SSP_SLAR[mine] == theirs:
                res = random.choice([f"Jag tog {mine}! {mine.capitalize()} slår {theirs}, så jag vann den här gången.",
                                     f"Jag hade {mine}! Det slår {theirs}. Yes, jag vann!"])
            else:
                res = random.choice([f"Jag tog {mine}! {theirs.capitalize()} slår {mine}, så du vann!",
                                     f"Jag hade {mine}. Åh nej, {theirs} slår {mine}. Du vann!"])
            return res + " " + random.choice(["Ska vi köra en gång till?", "En till?", "Revansch?"])
        again = not active and not vals and _t.time() - getattr(self, "ssp_senast", 0) < 180 and SSP_IGEN.search(text)
        if (SSP_START.search(text) and not active) or again:
            # bara händer som finns i rörelsebanken (servern sätter ssp_hander efter ansiktsserverns /info)
            val = secrets.choice(getattr(self, "ssp_hander", None) or ["sten", "sax", "pase"])
            self.ssp = {"val": {"pase": "påse"}.get(val, val), "t": _t.time()}
            if on_tool:
                on_tool("sten_sax_pase", "{}", json.dumps({"jag_valde": self.ssp["val"], "gest": val}, ensure_ascii=False))
            # Repliken slutar på "påse!": handen visas precis när den är sagd (servern lägger gesten efter talet).
            # Ingen fråga efteråt, då skulle handen komma först när frågan är uppläst.
            return random.choice(["Ja! Sten, sax, påse!", "Kör! Sten... sax... påse!", "Okej, nu kör vi! Sten, sax, påse!"])
        return ""

    def prefetch(self, partial: str):
        """Förhämtning medan någon pratar (twin/app, delresultat från taligenkänningen): inbäddningen hamnar i cachen,
        så att hämtningen är gratis när meningen är klar."""
        if partial and len(partial.split()) >= 3:
            try:
                self.memory.embed_one(entiteter.correct(self.con, partial))
            except Exception:
                pass

    def answer_once(self, text: str, temperature: float = 0.7) -> str:
        """Ett svar som tvillingen skulle ge, utan historik, verktyg eller sparande (träningsrummet)."""
        u = self._gather(text)
        messages = [{"role": "system", "content": self._system_prompt()},
                    {"role": "user", "content": self._context(u.memories, u.skill, u.examples, eps=u.eps,
                                                              dagbok=u.dagbok) + text}]
        r = self.client.chat.completions.create(model=config.CHAT_MODEL, messages=messages, temperature=temperature,
                                                max_tokens=300, extra_body={"reasoning_effort": "none", **SAMPLING})
        return (r.choices[0].message.content or "").strip()

    def _skola(self, text: str):
        """Frågor om skolan ('vad har Elton imorgon?', 'har Ellie idrott i veckan?') -> (argument, schema) eller None."""
        from . import schema
        t = text.lower()
        if not SKOLA.search(t):
            return None
        alla = schema.barn()
        if not alla:
            return None
        namn = [b for b in alla if re.search(rf"\b{b}", t)]
        if not namn and not self.is_owner and self.listener in alla and re.search(r"\b(jag|mig|min|mitt|mina)\b", t):
            namn = [self.listener]
        nar = next((n or m.group(0) for p, n in SKOLA_NAR if (m := re.search(p, t))), "idag")
        vem = namn[0] if len(namn) == 1 else "alla"
        args = {"barn": vem, "nar": nar}
        try:
            return args, schema.schema(vem, nar)
        except Exception:  # noqa: BLE001 - utan schema svarar modellen som vanligt
            return None

    def reply(self, text: str, on_tool=None, proactive: bool = False) -> Iterator[str]:
        """Strömmar svaret som textbitar. on_tool(name, args, result) anropas för varje verktygsanrop.
        proactive=True: ingen har sagt något, tvillingen tar själv initiativet (intervjuläget)."""
        if proactive:
            text = self.PROACTIVE
        else:
            text = entiteter.correct(self.con, text)  # kända hörfel ("Cruel" -> "Crewlo")
        game = "" if proactive else (self._ovning(text, on_tool) or self._bekrafta(text, on_tool)
                                     or self._hem(text, on_tool) or self._ssp(text, on_tool))
        if game:  # leken och minnesbekräftelsen: koden har replikerna, ingen språkmodell
            self._log("user", text)
            self._log("assistant", game)
            yield game
            return
        u = self._gather(text, proactive)
        ctx = self._context(u.memories, u.skill, u.examples, proactive, u.eps, u.dagbok)
        skola = None if proactive else self._skola(text)
        if skola:  # 9B-modellen gissade scheman i stället för att anropa verktyget: koden hämtar det
            if on_tool:
                on_tool("barnens_schema", json.dumps(skola[0], ensure_ascii=False), json.dumps(skola[1], ensure_ascii=False))
            ctx = ctx.replace("</bakgrund>", "Barnens skolschema från Vklass (" + json.dumps(skola[1], ensure_ascii=False)
                              + "). Svara på frågan utifrån schemat, kort och naturligt: nämn bara det som frågas om "
                              "(t.ex. första och sista lektionen, eller om det finns idrott), läs inte upp hela listan "
                              "om ingen bett om det, och hitta inte på något som inte står där. Skriv klockslag med "
                              "siffror (12:55). Frågar ett barn om sitt eget schema säger du 'du'.\n</bakgrund>")
        look = self._look(text) if not proactive else None
        if look:
            ctx = ctx.replace("</bakgrund>", "Bilden nedan är vad din kamera ser just nu: personen på bilden är den du "
                              "pratar med (inte du själv), och 'jag' i frågan betyder den personen. Svara "
                              "utifrån den när frågan gäller det som syns, kort och naturligt, som om du tittar. Säg "
                              "bara det du faktiskt ser, och gissa inte på detaljer som inte syns tydligt.\n</bakgrund>")
            user = [{"type": "text", "text": ctx + text},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + look}}]
        else:
            user = ctx + text
        messages = [{"role": "system", "content": self._system_prompt()},
                    *self._history(), {"role": "user", "content": user}]
        self._log("user", "[tyst, tvillingen tog initiativet]" if proactive else text)
        first_new = len(messages)
        answer = ""
        did = []  # rörelser som blev gjorda (verktyg eller text)

        def gesture(name):
            did.append(name)
            if on_tool:
                on_tool("rorelse", json.dumps({"namn": name}), json.dumps({"gors": name}))
        bad_om_rorelse = any(p.search(text) for p, _ in GEST_BEGARAN) or bool(re.search(r"\b(visa|gör)\b.*\b(min|ansikte|rörelse)", text, re.I))
        rep = Repeats(messages[1:-1], gesture, drop_lead=not bad_om_rorelse)
        # "titta på det här" är syn, inte en rörelse: inget tänkande (verktygen behövs inte)
        effort = config.REASONING if (proactive or wants_action(text)) and not look else config.REASONING_TALK
        tools = tools_for(self.is_owner)
        for rnd in range(5):  # högst fem rundor verktygsanrop per replik
            stream = self.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=messages, tools=tools,
                temperature=config.TEMPERATURE, stream=True,
                # efter ett verktygsanrop är det mest att svara med ord: inget tänkande
                extra_body={"reasoning_effort": effort if rnd == 0 else config.REASONING_TALK, **SAMPLING})
            calls: dict[int, dict] = {}
            round_text = ""
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content and (ok := rep.feed(delta.content)):
                    answer += ok
                    round_text += ok
                    yield ok
                for tc in delta.tool_calls or []:
                    c = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    c["id"] = tc.id or c["id"]
                    if tc.function:
                        c["name"] += tc.function.name or ""
                        c["arguments"] += tc.function.arguments or ""
            if (ok := rep.flush()):
                answer += ok
                round_text += ok
                yield ok
            if not calls:
                break
            messages.append({"role": "assistant", "content": round_text or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls.values()]})
            forced = None  # andra_minne: koden har repliken (frågan om lov), modellen formulerade om och hittade på
            for c in calls.values():
                result = self.tools.run(c["name"], c["arguments"])
                if c["name"] == "rorelse":
                    did.append(c["name"])
                if c["name"] in ("andra_minne", "starta_ovning", "styr_hemmet"):  # repliken kommer från koden
                    forced = json.loads(result).get("svar")
                if on_tool:
                    on_tool(c["name"], c["arguments"], result)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            if forced:
                d = (" " if round_text.strip() else "") + forced
                answer += d
                round_text += d
                yield d
                messages.append({"role": "assistant", "content": forced})
                break
        if not round_text.strip() and messages[-1]["role"] == "tool":
            # Qwen 9B slutar ibland efter ett verktygsanrop utan att säga något. Be om ett kort svar, utan verktyg.
            messages.append({"role": "system", "content": "Svara nu kort med ord, som Robin. Inga verktyg."})
            stream = self.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=messages, temperature=config.TEMPERATURE, stream=True,
                extra_body={"reasoning_effort": "none", **SAMPLING})
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content and (d := rep.feed(chunk.choices[0].delta.content)):
                    answer += d
                    round_text += d
                    yield d
            if (d := rep.flush()):
                answer += d
                round_text += d
                yield d
            messages.pop()  # systemknuffen sparas inte i historiken
        if not did and not proactive:  # bad tydligt om en rörelse men modellen glömde verktyget: gör den ändå
            for pat, name in GEST_BEGARAN:
                if pat.search(text):
                    gesture(name)
                    break
        # Taggar som modellen skrivit som text (<rorelse ...>) sparas inte: annars lär den sig att skriva dem.
        answer, round_text = TAG.sub("", answer).strip(), TAG.sub("", round_text).strip()
        turn = messages[first_new:]
        if turn:  # det blev verktygsanrop: spara hela förloppet så att historiken visar dem
            turn.append({"role": "assistant", "content": round_text})
        self._log("assistant", answer, turn or None)
