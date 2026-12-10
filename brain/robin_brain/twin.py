"""Tvillingens hjärna: persona + minne + verktyg mot Qwen i LM Studio (OpenAI-kompatibelt API).

Svaret strömmas token för token, så att röst och ansikte senare kan börja innan hela svaret är klart.
Thinking (reasoning_effort): Qwen 9B tänker 0,4-2 s innan första ordet med "low", men anropar verktyg pålitligt
(14/16 i test) mot 9/16 med "none". Därför "none" i vanligt prat (första ordet efter 0,1 s) och "low" bara när
repliken låter som att något ska göras (wants_action) eller när tvillingen själv tar initiativet (intervjuläget).
"""
import copy
import json
import os
import random
import re
import sqlite3
import threading
from pathlib import Path
from datetime import datetime, timedelta
from typing import Iterator

from openai import OpenAI

from . import llm
from . import config, db, entiteter, episoder, forlas, intervju, ordbok, profil, samtal_hittills, skills, stamning, tid
from . import vakt as integritet  # integritetsvakten (vakt.py); 'vakt' är språkvaktens flagga i reply
from .memory import Memory
from .tools import ToolRunner, tools_for

VECKODAGAR = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]
MANADER = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti",
           "september", "oktober", "november", "december"]


def swedish_now() -> str:
    n = datetime.now()
    return f"{VECKODAGAR[n.weekday()]} {n.day} {MANADER[n.month - 1]} {n.year}, kl. {n:%H:%M}"


# Ord som tyder på att något ska göras med ett verktyg: inköp, påminnelser, minne, rörelser, röstprov, intervju.
ACTION_WORDS = re.compile(  # orden måste börja vid en ordgräns ("rätta" träffade "berätta": 25 s tänkande)
    r"(?<![a-zåäöé])(?:inköp|handla|köp|listan|lägg till|bocka|stryk|"
    r"påminn|kom ihåg|glöm|spara|anteckna|ändra|rätta|minns fel|stämmer inte|inte rätt|är fel|"
    r"träna|träning|övning|lära dig|lär dig|intervju|"
    r"tänd|släck|lampa|lampan|ljuset|dammsug|värme|grader|termostat|lås|persienn|musik|volym|hemma|"
    r"titta|kolla (?:åt|till|upp|ner|hit|mot)|nicka|skaka|luta|vänd|huvud|rör på|\ble\b|skratta|blinka|"
    r"ögonbryn|min\b|ledsen|förvånad|sucka|"
    r"röstprov|läs|mening|spela in|inspelning|prov|intervju|nästa fråga|fråga mig|"
    r"sten|sax|påse)",
    re.IGNORECASE)


TAG = re.compile(r"<[^>]{0,80}>")
LEKORD = re.compile(r"\b(saga|sagan|sagor|berättelse|hitta på|låtsas|leka?|gåta|gåtor|skämt|vits|dikt|sjung|rim|fantasi|påhitt)\b", re.I)

# Mot upprepningar ("Ellie är en go tjej ..." samma mening tre gånger): llama.cpp:s straff för upprepade ord.
SAMPLING = {"repeat_penalty": config.REPEAT_PENALTY}

SENTENCE = re.compile(r"(.+?[.!?…]+[\"”']?)(\s+|$)", re.S)
KLAUSUL = re.compile(r"(?<=[,;:—–])\s+")  # mellanslaget efter ett kommatecken (Repeats._nasta)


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
        svar = [m["content"] for m in history if m.get("role") == "assistant" and isinstance(m.get("content"), str)]
        self.inledningar = {i for i in map(_inledning, svar[-3:]) if i}
        self.sadar = any(re.search(r"\b(och|eller)\s+(sådär|så\s+där)\b", x, re.I) for x in svar[-3:])
        for m in history:
            if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                for s, _ in SENTENCE.findall(m["content"] + " "):
                    self._add(s)
        self.n_hist = len(self.said)  # meningarna före detta svar (tidigare svar i samtalet)
        self.buf = ""

    def _add(self, s: str):
        w = set(_words(s))
        if len(w) >= 5:
            self.said.append(w)

    def _repeat(self, s: str) -> bool:
        w = set(_words(s))
        if len(w) < 5:
            return False
        # Inom samma svar: 60 % lika räcker. Mot tidigare svar bara nästan ordagrant (85 %): "Am I talking to Robin or
        # an AI?" ska få svara att han är tvillingen, fast presentationen nyss sa nästan samma sak (Meet-repetitionen
        # 2026-12-05 strök det och kvar blev "How can I assist?").
        n = getattr(self, "n_hist", 0)
        return any(len(w & old) / len(w | old) >= (0.85 if i < n else 0.6) for i, old in enumerate(self.said))

    def _nasta(self, ready: str):
        """Nästa hela mening, eller för svarets första bit redan första bisatsen (minst 4 ord före ett kommatecken):
        rösten väntade annars på hela första meningen, 0,3-0,4 s, och efter reaktionen blev det en tyst paus."""
        if (m := SENTENCE.match(ready)) and m.group(2):
            return m
        if not getattr(self, "forsta_ut", False):
            for k in KLAUSUL.finditer(ready):  # första kommatecknet med minst 4 ord före ("Okay, so I run ..., ")
                if len(ready[:k.start()].split()) >= 4:
                    return re.match(r"(.{%d})(\s+)" % k.start(), ready, re.S)
        return None

    def feed(self, delta: str) -> str:
        """Tar emot text, ger tillbaka hela meningar som inte är upprepningar."""
        if getattr(self, "lakt", False):  # bakgrunden har börjat läcka: resten av svaret är också läcka
            return ""
        self.buf = LEAK.sub(" ", self._gestures(self.buf + delta))
        ready = self.buf
        if (m := LEAK_OPEN.search(self.buf)):  # ett internt block har börjat men inte slutat: vänta in slutet
            ready = self.buf[:m.start()]
        out = ""
        while (m := self._nasta(ready)):  # hel mening: skiljetecken följt av mellanslag (första biten: en hel bisats)
            s = m.group(1)
            ready, self.buf = ready[m.end():], self.buf[m.end():]
            if LECK_FORM.search(s):
                self.lakt, self.buf = True, ""
                break
            s = " ".join(EMOJI.sub(" ", TAG.sub(" ", s)).split())  # lösa taggar ("</rorelse>") och emojis läses aldrig upp
            s = re.sub(r"[`*_]{1,3}", "", s)  # markdown (kod i backticks, fetstil) syntes i textningen
            # tvillingen pratar svenska (blindtestet: ett helt svar på engelska), utom när någon pratar engelska med honom
            if not s or (_engelska(s) and not getattr(self, "engelska_ok", False)) or _meta(s):
                continue
            if AI_TON.search(s):  # assistentton som avslöjar en chattbot ("How can I assist?", "Great question!")
                continue
            s = self._lead(s)
            if s and getattr(self, "engelska_ok", False):  # svenskt "Okej, men ..." först i engelska svar (9B)
                s = re.sub(r"^\s*okej,?\s+men\b", "Okay, but", s, flags=re.I)
                s = re.sub(r"^\s*okej\b", "Okay", s, flags=re.I)
            if s and getattr(self, "publik", False) and (sort := integritet.lacka(s, getattr(self, "familj_ok", True))):  # offentligt: integritetsvakten (vakt.py)
                integritet.logga("ut: mening struken", s, kategori=sort)
                continue
            if s and re.fullmatch(r"\s*(och|eller)\s+(sådär|så\s+där)\s*[.!?…]*", s, re.I):  # "Och sådär." som egen mening
                if self.sadar:
                    continue
                self.sadar = True
            elif s and SADAR.search(s):
                if self.sadar:
                    s = SADAR.sub("", s).strip()
                self.sadar = True
            if s and not self._repeat(s):
                self._add(s)
                self.forsta_ut = True
                out += s + " "
        return out

    def _lead(self, s: str) -> str:
        """Början av svaret: 'Så här?' bara när någon bad om en rörelse (9B-modellen började annars varje svar så),
        och inget inledande 'Hehe,' (ett maner som upprepades svar efter svar)."""
        if not self.first:
            return s
        if self.drop_lead and FYLL_FORST.match(s):
            return ""  # nästa mening blir den första
        if getattr(self, "no_greet", False):  # samtalet pågår redan: ingen ny hälsning ("Hej!" mitt i)
            s = HALSNING.sub("", s).strip()
            if not s:
                return ""  # nästa mening blir den första
        if (i := _inledning(s)) and i in self.inledningar:  # samma "Jo, då." som förra svaret: bort
            s = INLEDNING.sub("", s, count=1).strip()
            if not s:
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
        if getattr(self, "lakt", False):
            return ""
        # hela meningar som ligger kvar går genom samma filter som i feed (offentligt läge, språk, "sådär"): sista
        # meningen slank förut förbi, och "Evelina" kom med i ett offentligt svar
        ut_ = self.feed(" ")
        if getattr(self, "lakt", False):
            return ut_.strip()
        s = LEAK_OPEN.split(LEAK.sub(" ", self._gestures(self.buf)))[0].strip()
        s = re.sub(r"<[^>]*>?", " ", s).strip()  # ofullständiga taggar sist i svaret
        self.buf = ""
        s = self._lead(s) if s else s
        if s and getattr(self, "publik", False) and (sort := integritet.lacka(s, getattr(self, "familj_ok", True))):
            integritet.logga("ut: mening struken", s, kategori=sort)
            s = ""
        return (ut_ + ("" if not s or self._repeat(s) else s)).strip()


# Interna block som 9B-modellen ibland skriver som text i stället för att anropa verktyget: läses aldrig upp.
FYLL_FORST = re.compile(r"^\s*(så här|så där|såhär|sådär)\s*[?!.]?\s*$", re.I)
HEHE = re.compile(r"^\s*(hehe+|hihi+)\s*[,!.]?\s*", re.I)
# Inledningsord som 9B fastnar i ("Jo, då." först i elva svar i rad i Meet-demot 2026-12-03): samma inledning som i
# något av de tre senaste svaren stryks.
INLEDNING = re.compile(r"^\s*(jo,?\s*då|ja,?\s*då|usch,?\s*då|usch|oj|åh|ja\s+men|nej\s+men|hmm+|japp|jaha|okej|ok|jo|"
                       r"ja|jajamän|absolut|visst|precis|nämen|men)"
                       r"\s*[,.!]+\s*", re.I)


# "och sådär" sist i en mening: personan säger "ibland", 9B sa det i 19 av 56 svar (Meet 2026-12-03). Bara om det
# inte har sagts i de tre senaste svaren eller tidigare i samma svar.
SADAR = re.compile(r"[,\s]+(och|eller)\s+(sådär|så\s+där|så)\s*(?=[.!?…]+[\"”']?$)", re.I)


def _inledning(s: str) -> str | None:
    m = INLEDNING.match(s)
    return re.sub(r"\W", "", m.group(1).lower()) if m else None
HALSNING = re.compile(r"^\s*(hej\s*hej|hejsan|hej|hallå|tjena|tjenare|god\s+(morgon|kväll|eftermiddag|dag))"
                      r"(\s+[A-ZÅÄÖ][a-zåäö]+)?\s*[!.,]+\s*", re.I)
# [anropade verktyget ...] och andra hakparenteser (blindtestet 2026-12-02) läses aldrig upp
LEAK = re.compile(r"<(tool_response|tool_call|tool_code|bakgrund|think)>.*?</\1>|<function=[^>]*>.*?</function>"
                  r"|\[[^\]\n]{0,400}\]|\{\s*\"[^{}]{0,400}\}"  # även råa verktygsargument {"varor": ...}
                  r"|\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?", re.S)  # och råa tidsstämplar
ENG = re.compile(r"\b(the|and|is|are|have|has|don't|do|not|you|he|she|it|that|this|for|with|was|what|I|my|in|of|"
                 r"to|be|right|now|know|usually|specific|regular|there|anything|if)\b")


AI_FRAGA = re.compile(r"\b(are you|am i (actually |really )?talking (to|with)|is (this|that) (really )?|är du|pratar jag (med|verkligen med))"
                      r"\b[^.!?]{0,50}\b(ai|a\.i\.|bot|robot|human|real|robin|människa|riktig\w*|på riktigt)\b", re.I)
ENG_I = re.compile(ENG.pattern[:-3] + r"|me|about|your|tell|can|could|would|how|why|where|who|does|did|great|sounds|"
                   r"okay|hello|hi|thanks|thank|work|kids|like|love|favorite|favourite|family|life|day|today|think|"
                   r"tell|any|some|really|nice|good|from|live|name|wife|children|weekend|summer|job|hobby|hobbies|am|an|or|"
                   r"actually|talking|talk|real|wait|just|so|very|thanks|joining|introduce|yourself|words|advice|someone|"
                   r"wants|build|version|themselves|last|question|not|working|best)\b", re.I)


TYSKA = re.compile(r"\b(ich|du|bist|ist|und|nicht|wie|was|das|ein|eine|kannst|sprichst|deutsch|hallo|danke|bitte|mein|dein|"
                   r"sie|haben|habe|gut|guten|tag|morgen|abend|geht|es|dir|mir|wo|wohnst|arbeitest|heißt|heisst|bin|sind|"
                   r"auch|sehr|schön|ja|nein|vielleicht|gerne|machen|machst|warum|wer|wann|kinder|familie|mit|von|zu|für)\b", re.I)


def pratar_tyska(text: str) -> bool:
    """Frågan är på tyska (Robin kan lite tyska): då svarar tvillingen på enkel tyska."""
    ord_ = re.findall(r"[A-Za-zÄÖÜäöüß']+", text)
    return len(ord_) >= 3 and (bool(re.search(r"[ßü]", text)) or len(TYSKA.findall(text)) / len(ord_) >= 0.4) \
        and not re.search(r"[åÅ]", text)


def sprak_for_text(text: str) -> str:
    """Skrivna repliker (utan taligenkänningens språk): "en", "de" eller "sv"."""
    return "de" if pratar_tyska(text) else "en" if pratar_engelska(text) else "sv"  # tyska först: "was" är också engelska


SPRAK_LEDTRAD = {
    "en": ("Hen pratar engelska med dig: svara på engelska, naturligt och kort, som Robin skulle göra.",
           "(Answer only in English, even though everything above is in Swedish.)"),
    "de": ("Hen pratar tyska med dig: svara på enkel tyska med korta meningar (Robin kan lite tyska, inte flytande).",
           "(Antworte nur auf Deutsch, auch wenn alles andere oben auf Schwedisch steht: einfache, kurze Sätze. "
           "Svara på tyska.)"),
}


def pratar_engelska(text: str) -> bool:
    """Frågan är på engelska ("Hello, what's your name?"): då svarar tvillingen på engelska (Meet-demot)."""
    ord_ = re.findall(r"[A-Za-zÅÄÖåäö']+", text)
    return len(ord_) >= 3 and not re.search(r"[åäöÅÄÖ]", text) and len(ENG_I.findall(text)) / len(ord_) >= 0.25


SV_ORD = re.compile(r"\b(och|jag|är|det|inte|att|som|på|med|har|kan|så|men|vad|hur|för|ni|vi|den|ett|en|mig|dig|bra|här)\b", re.I)
DE_ORD = re.compile(r"\b(und|ich|nicht|ist|das|die|der|bist|ein|eine|einen|mit|auf|wir|sie|es|zu|auch|sehr|gut|dich|dir|"
                    r"mach|mir|mich|bin|wie|wenn|aber|kein|keine|schon|noch|morgen|heute|spiel)\b", re.I)


def fel_sprak(s: str, mal: str) -> bool:
    """Språkvakten: är början av svaret tydligt på ett annat språk än mal ("en"/"de")? Hellre släppa igenom än
    göra om i onödan: bara när svenskan (eller engelskan, för tyska) väger klart tyngre."""
    sv = len(SV_ORD.findall(s)) + 2 * len(re.findall(r"[åÅ]", s))
    if mal == "en":
        return sv + 2 * len(re.findall(r"[äöÄÖ]", s)) > len(ENG.findall(s))
    if mal == "de":
        de = len(DE_ORD.findall(s))
        return sv > de or len(ENG.findall(s)) > de + 1
    return False


def _engelska(s: str) -> bool:
    """En mening där minst hälften av orden (och minst fyra) är vanliga engelska ord."""
    ord_ = re.findall(r"[A-Za-zÅÄÖåäö']+", s)
    eng = len(ENG.findall(s))
    return len(ord_) >= 5 and eng >= 4 and eng / len(ord_) >= 0.4


# Modellens eget resonemang som ibland kommer som text ("På torsdagsmorgon, 7:04. Frågan: ... Jag svarar kort och
# rakt", "Ellie frågar om ... I bakgrunden står det att ..."): sådana meningar läses aldrig upp.
META = re.compile(
    r"^\s*(?:frågan|användaren|personen|lyssnaren)\s*(?::|är|gäller|handlar)|"
    r"\b(?:i|enligt|från) (?:<?bakgrund(?:en)?>?|underlaget|minnena|anteckningarna)\b|"
    r"\b(?:står det|står i <?bakgrund)|"
    r"\bjag (?:svarar|håller det|ska svara|bör svara|kan också nämna|kan nämna att)\b|"
    r"^\s*(?:robin|ellie|elton|tula|evelina|han|hon) (?:frågar|undrar|vill veta) (?:om )?(?:vad|när|var|varför|hur|vilk)|"
    r"^\s*på \w+(?:morgon|morgonen|kväll|kvällen|eftermiddag|förmiddag),? \d{1,2}[:.]\d{2}\b", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF️‍]+")


def _meta(s: str) -> bool:
    return bool(META.search(s))
LECK_FORM = re.compile(r"<\s*/?\s*(bakgrund|tool_\w+|think|function)\b|^\s*bakgrund\s*:", re.I)
LEAK_OPEN = re.compile(r"<(tool_response|tool_call|tool_code|bakgrund|think)>|<function=|\[(?![^\]\n]*\])|"
                       r"\{\s*\"(?![^{}]*\})|"
                       r"<\s*rorelse\b(?![^<]*(?:</\s*rorelse\s*>|/?>))")

# Sten, sax, påse sköts i koden: modellen valde efter att ha hört barnets val och räknade fel på vem som vann.
# Svar på "Ska jag ändra ... till ...?" (minnesändringar görs först efter ett tydligt ja)
BEKRAFTA_JA = re.compile(r"^(ja+|japp|jepp|jo|jajamän|jadå|absolut|gärna|gör det|gör så|kör|kör på|okej|ok|okej då|"
                         r"stämmer|precis|visst|självklart|yes|yep|sure|det ska du|det får du|ändra|ändra det|glöm det|"
                         r"m+h?m+|aa+)\b")
BEKRAFTA_NEJ = re.compile(r"^(nej+|nä+|nej tack|nope|no|vänta|stopp|låt bli|låt det vara|ändra inte|glöm inte|inte)\b")
# "Ändra det", "det stämmer inte", "glöm det": vilket minne "det" är avgör koden (det som bäst passar tvillingens
# förra svar), inte språkmodellen: den gissade fel minne (havsbadet i stället för tv) och glömde sedan att ändra.
ANDRA_PEK = re.compile(
    r"(?<![a-zåäöé])(?:(?:ändra|rätta|uppdatera|korrigera) (?:det|det där|det minnet|den|det du sa|det du minns)\b|"
    r"(?:glöm|ta bort|stryk|radera) (?:det|det där|det minnet|det du sa|det du minns)\b|"
    r"(?:det|du|den) (?:stämmer inte|är fel|minns fel|har fel|är inte rätt)|det är inte (?:sant|rätt)|"
    r"minns fel|det där stämmer inte)", re.I)
def _dagens() -> str:
    from datetime import date
    d = date.today()
    dag = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"][d.weekday()]
    man = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti", "september", "oktober",
           "november", "december"][d.month - 1]
    return f"{dag} {d.day} {man} {d.year}"


ANDRA_GLOM = re.compile(r"(?<![a-zåäöé])(?:glöm|ta bort|stryk|radera)\b", re.I)
# Röstläget: Whisper skriver ofta fyllnadsljud först ("Eh, ja.", "Öh nej"); de tas bort innan ja/nej tolkas
FYLLNAD = re.compile(r"^(?:(?:eh+|öh+|äh+|hm+|ah+|oj|alltså|men)[\s,.!]+)+", re.I)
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
    r"vem är (det|här|med)|vem ser du|min (tröja|teckning|bild|leksak|mössa)|gissa vad|"
    # engelska och tyska (Meet-demon): "can you see this?", "take a look", "what am I holding?", "review this code"
    r"(can|do) you see|what do you see|take a (look|peek)|have a look|look at (this|my|that)|check (this|that) out|"
    r"what am i (holding|showing|wearing)|what('?s| is) (this|that|on my)|on my (camera|screen|whiteboard|board)|"
    r"my (whiteboard|drawing|sketch|diagram|code|desk|camera)|this (code|diagram|sketch|drawing|pull request|whiteboard)|"
    r"review (this|my)|what('?s| is) wrong with|who('?s| is) this|who do you think|what do you think (this|that) is|"
    r"siehst du|was siehst du|schau (mal|dir))\b", re.I)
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


MINNE_ORD = re.compile(r"(?<![a-zåäöé])(?:kom ihåg|glöm|spara|anteckna|ändra|rätta|minns fel|stämmer inte|inte rätt|är fel)",
                       re.IGNORECASE)


# Frågor om tvillingen själv (hur han är byggd, hur minnet fungerar): då läggs om_mig.md i underlaget, med
# aktuella siffror ur minnet, så att han svarar exakt i stället för att gissa eller hitta på.
SJALV_ORD = re.compile(
    r"(?<![a-zåäöé])(?:hur (?:fungerar|funkar|är|blev|har) (?:du|ni)|hur (?:minns|kommer|lär|ser|hör|pratar|rör|"
    r"vet|tänker|glömmer) du|(?:ditt|dina|hans) minne|dina minnen|hur (?:mycket|många) (?:minns|minnen|kommer)|"
    r"vilken (?:modell|ai|språkmodell|röst)|vad är du|är du (?:en )?(?:ai|robot|människa|riktig|på riktigt)|"
    r"vem (?:har )?(?:byggt|gjort|skapat|programmerat) dig|byggd|uppbyggd|grafikkort|dator|kan du glömma|"
    r"hur ändrar|hur raderar|sover du|drömmer du|vad kan du|how do you work|how are you built|your memory|"
    r"are you (?:an? )?(?:ai|real|robot)|what are you)", re.I)
OM_MIG = Path(__file__).with_name("om_mig.md")

FAKTA_PAMINNELSE = ("Gäller frågan något verkligt (familjen, vad som hänt, namn, datum, platser): svara bara med det som "
                    "står ovan. Står det inte där, säg ärligt att du inte vet eller inte minns, och gissa aldrig. Är ett "
                    "minne märkt osäkert, säg att du inte är helt säker. Svara på just det som frågas och lägg inte "
                    "till beskrivningar (utseende, ras, storlek, läge, färg, årtal) som inte står ovan. Lek, sagor och "
                    "åsikter får du hitta på fritt.\n")


def wants_action(text: str) -> bool:
    return bool(ACTION_WORDS.search(text))


_TRAD = threading.local()


def _tradens_con():
    """En lätt, skrivskyddad databasanslutning per tråd (för förhämtningen)."""
    c = getattr(_TRAD, "con", None)
    if c is None:
        c = sqlite3.connect(config.DATA / "tvilling.db", timeout=5, check_same_thread=True)
        c.row_factory = sqlite3.Row
        _TRAD.con = c
    return c


# Vad den som pratar kallar personerna ("mamma" är Evelina för barnen men Petra för Robin), så att rätt profil hämtas.
BARNEN = {"elton", "ellie", "tula"}
# "publik": främlingar i en demo som kan spridas (Twitter). Koden stryker varje mening som nämner familjen eller orten,
# och profilens familjedelar skickas inte med; modellen nämnde annars barnens namn trots regeln.
PUBLIK = "publik"
# Meningar som låter som en assistent, inte som Robin (research/som-en-riktig-manniska-2026-12-05.md, D2): stryks hela.
AI_TON = re.compile(
    r"\b(how (can|may) i (help|assist)|is there anything else|anything else (i can|you'd like)|let me know if|"
    r"feel free to|(great|good|excellent|fantastic) question|happy to help|i'?d be (happy|glad) to help|hope (this|that) helps|"
    r"as an ai( language model)?|i'?m here to help|what else can i|"
    r"bra fråga|hur kan jag hjälpa|finns det något mer|hoppas det hjälper|säg till om|"
    r"gute frage|wie kann ich (dir|ihnen) helfen|kann ich sonst noch)\b", re.I)
SKRATT_START = re.compile(r"^\s*((ha){2,}|ha ha( ha)*|(he){2,}|hah)\b[!.,…]*\s*", re.I)
SKRATT_NEJ = re.compile(r"\b(nervous|nervös|aufgeregt|nerv\w*|sad|ledsen|traurig|scared|rädd|angst|worried|orolig|"
                        r"sorry|förlåt|died|dog|dött|sick|sjuk|krank|hurt|ont|weh)\b", re.I)
# utrop i början av ett svar som redan har fått en förinspelad reaktion (server.py, valj_kvitto)
KVITTO_ORD = re.compile(r"^\s*((hmm+|hm+|mm+|mhm|right|okay|ok|yeah|yes|ah|oh|ooh|well|ja+|okej|oj|also|alltså|nja|tja)"
                        r"\b[\s,.!…]*)+", re.I)
# Reaktionens egna fraser upprepade av modellen: "Oh! Okay, let me have a look at this... Let me have a look at this...
# No way." (repetition 9, 2026-12-06). Stryks tillsammans med utropen ovan.
KVITTO_FRAS = re.compile(r"^\s*(let me (see|think|look|have a look)( at (this|that|it))?( here)?( what we have here)?|"
                         r"(good|great|interesting) question|let's see|lass mich (mal )?(überlegen|sehen|schauen)|"
                         r"mal sehen|gute frage|låt (mig|mej) (se|tänka|kolla)|bra fråga|vi får se)\b[\s,.!…]*", re.I)
# Efter reaktionen fortsatte modellen ibland som på samma mening: "Right. and my system waits ..." (2026-12-06)
BINDEORD_START = re.compile(r"^\s*(and|so|but|because|och|så|men|eftersom|för att|und|aber|weil)\b[\s,]*", re.I)
_PERSONNAMN = {"t": 0.0, "re": None}


def publik_namn(text: str) -> bool:
    """Nämner texten någon person vid namn (familjen, släkten, kunder: entiteterna av typen person, och de fasta
    namnen i PUBLIK_FORBJUDET)? Då hör den inte hemma i ett offentligt svar. Namnlistan läses om högst en gång i minuten."""
    import time as _t
    if _t.time() - _PERSONNAMN["t"] > 60:
        try:
            con = db.connect()
            namn = [r[0] for r in con.execute("SELECT namn FROM entiteter WHERE typ = 'person'") if r[0]]
            con.close()
        except Exception:  # noqa: BLE001
            namn = []
        vanliga = {"robin", "pappa", "mamma", "familjen", "familj", "tvillingen", "barnen", "farmor", "farfar", "mormor",
                   "morfar", "syster", "bror", "digitala tvilling"}
        namn = [n for n in namn if n.lower() not in vanliga and len(n) > 2 and n[:1].isupper()]
        _PERSONNAMN.update(t=_t.time(), re=re.compile(r"\b(" + "|".join(map(re.escape, namn)) + r")\b", re.I) if namn else None)
    return bool(PUBLIK_FORBJUDET.search(text) or (_PERSONNAMN["re"] and _PERSONNAMN["re"].search(text)))
PUBLIK_FORBJUDET = re.compile(r"\b(evelina|elton|ellie|tula|petra|göran|goran|teresa|penelope|pernilla|rasmus|carina|micke|"
                              r"amaya|nourah|nellie|fröjd|frojd|hjo|tibro|vättaporten|kupatana|gate)\b", re.I)
# Vuxna i familjen: pratar med tvillingen som vuxna (inte barnläget), men ser aldrig Robins privata minnen.
VUXNA = {"evelina": "din fru Evelina", "petra": "din mamma Petra", "göran": "din pappa Göran",
         "teresa": "din syster Teresa", "penelope": "din syster Penelope", "pernilla": "din syster Pernilla",
         "rasmus": "din tvillingbror Rasmus", "carina": "din svärmor Carina", "micke": "din svärfar Micke"}
RELATIV = {
    "_barn": {"Evelina": ["mamma", "mamman", "morsan"], "Robin": ["pappa", "farsan"]},
    "robin": {"Evelina": ["frugan", "min fru", "hustru"], "Elton": ["sonen", "min son", "grabben"], "Tula": ["minstingen", "yngsta"]},
    "evelina": {"Robin": ["min man", "maken", "gubben"], "Elton": ["sonen", "grabben"], "Tula": ["minstingen", "yngsta"]},
}


PERSONA_KOMMENTAR = re.compile(r"<!--.*?-->\s*", re.S)  # personans kommentarer är till oss, inte modellen


class Twin:
    skugga = False    # True: förinläsningens kopia (forlas.py), som bara läser
    forlasare = None  # forlas.Forlasare när TWIN_FORLAS=1

    def __init__(self, listener: str, client: OpenAI | None = None, interview: bool = True, save: bool = True):
        self.listener = listener.lower()
        self._skapad = datetime.now()  # offentligt läge: historiken börjar här (_history)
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
        if self.listener == PUBLIK:  # främlingar: den offentliga personan, utan familj, vänner, ort och datum
            self.persona = (config.ROOT / "persona_publik.md").read_text(encoding="utf-8")
        # Demominnet (TWIN_DEMO_MINNE=fil, brain/demo_minne.py): en egen databas med minnen som får visas för vem som helst.
        # Bara den offentliga tvillingen söker i den, och den söker aldrig i något annat (hamtning.prepare).
        fil = os.environ.get("TWIN_DEMO_MINNE")
        self.demo_minne = None
        if self.listener == PUBLIK and fil and os.path.exists(fil):
            self.demo_minne = Memory(db.connect(fil), self.client, "demo")
            self.demo_minne.rapport = lambda m: self.memory.rapport and self.memory.rapport(m)
            self.persona = (config.ROOT / "persona_demo.md").read_text(encoding="utf-8")  # inget om tekniken: den hämtas ur minnet
        # Kanal (t.ex. WhatsApp, twin/whatsapp/brygga.py): en rad om hur ni pratar, och vilka verktyg som får användas.
        # verktyg=None: alla som lyssnaren får; set(): inga (systern på WhatsApp ska inte styra hemmet eller skriva minnen).
        self.kanal: str | None = None
        self.verktyg: set[str] | None = set() if self.listener == PUBLIK else None  # främlingar: aldrig några verktyg
        self.last_skill: dict | None = None  # skill (med humör) för senaste repliken; servern skickar humöret till rösten
        self.ssp: dict | None = None  # pågående sten-sax-påse: {"val": "sten", "t": tid}
        self.camera: dict = {"jpg": None, "t": 0.0}  # senaste kamerabilden (sätts av webbservern före varje replik)
        self.last_prep_ms: float | None = None  # hur lång tid minnet tog före senaste svaret (hamtning.py)
        self.last_underlag = None
        self.forlasare = forlas.Forlasare(self) if forlas.PA else None

    def _slakt_barn(self) -> str:
        """Släktorden sett från barnet (data/slakt_barn.md, privat): 'mammas mamma' blev annars gammelmormor."""
        try:
            return " " + (config.DATA / "slakt_barn.md").read_text(encoding="utf-8").strip().replace("\n", " ")
        except OSError:
            return ""

    def _tools_arg(self) -> dict:
        """tools-argumentet till modellen: lyssnarens verktyg, begränsade av kanalen. Inga verktyg = inget argument."""
        t = tools_for(self.is_owner, self.interview)
        if self.verktyg is not None:
            t = [x for x in t if x["function"]["name"] in self.verktyg]
        return {"tools": t} if t else {}

    def _matte_rad(self) -> str:
        """Talen i repliken uträknade, eller om ett svar ("femtiosex") stämmer med talet i förra repliken."""
        from . import matte
        t = getattr(self, "_senaste_fraga", "") or ""
        rad = matte.facit(t)
        # meningstak i koden (strömmen bryts vid meningsslut): 9B sa förut 18-28 s om ett begrepp trots "högst tre"
        self._mening_tak = 3 if rad else None
        self.matte_ratt = False  # whiteboarden (appen) visar svaret först när barnet har räknat rätt
        if rad:
            self.matte_nu = matte.rakna(t)[-1]
            self.matte_uppgift = (t, __import__("time").time())  # barnets uppgift: tavlan och kontrollen följer den
            return rad
        # Inget tal i repliken: gäller den ett tal från de senaste replikerna (barnets egen fråga "vad är 7 gånger 8?",
        # eller tvillingens motfråga)? Då facit för det, och kontroll om repliken är ett svar ("femtiosex", "54").
        # Frågar barnet vad något är (bråk, procent, klockan, former): ett exempel ritas på tavlan (matte.tavla_for)
        # bara för barnen, eller när någon uttryckligen frågar vad något är; "vad är klockan?" är ingen matte
        # "Kan du göra ett annat exempel med bråk?" ritade förut inget (bara "vad är"/"förklara" räknades): också
        # exempel/visa/rita, och efter en tavla de senaste 5 minuterna gäller följdfrågor utan särskilda ord
        fragar = bool(re.search(r"\b(vad är|vad betyder|hur funkar|hur fungerar|förklara|hur läser|hur räknar|exempel|"
                                r"visa|rita|kan du göra)\b", t, re.I))
        fragar = fragar or __import__("time").time() - getattr(self, "tavla_senast", 0) < 300
        nu_tid = bool(re.search(r"\b(vad|hur mycket) är klockan\b", t, re.I))
        if not nu_tid and (self.listener in BARNEN or fragar) and (ex := matte.tavla_for(t)):
            self.tavla_exempel, self.tavla_senast = ex, __import__("time").time()
            self._mening_tak = 3
            return (f"På whiteboarden bredvid dig visas nu {matte.beskriv(ex)}. Förklara utifrån den, kort och enkelt, "
                    "som om du pekar på tavlan ('titta här'), och ge sedan ett eget litet exempel att prova. Högst tre "
                    "korta meningar (omkrets och area tog förut 43 sekunder). Säg aldrig att du använder ett verktyg.\n")
        # Talet som gäller är barnets uppgift (de senaste 10 min), inte tvillingens egna ledtrådar: "vad blir 7 gånger
        # 10?" som motfråga bytte förut tavlan till 2 · 7 och svaret 56 kontrollerades mot fel tal.
        upp = getattr(self, "matte_uppgift", None)
        hist = self._history()[-6:]
        tidigare = upp[0] if upp and __import__("time").time() - upp[1] < 600 else next(
            (m["content"] for m in reversed(hist) if m.get("role") == "user" and isinstance(m.get("content"), str)
             and matte.rakna(m["content"])), "")
        self.matte_nu = matte.rakna(tidigare)[-1] if tidigare else None
        if not tidigare:
            return ""
        k = matte.kontroll(t, tidigare)
        self.matte_ratt = "är RÄTT" in k
        return k or (matte.facit(tidigare).replace("Facit", "Facit för talet ni håller på med", 1)
                     + "Hjälp med ett litet steg i taget, säg inte svaret.\n")

    def _system_prompt(self) -> str:
        p = self._system_prompt_alla()
        if self.demo_minne:  # en presentation, inget småprat: utan reglerna om skratt och motfrågor
            bort = ("- Låt som när du pratar", "- Skratta när", "- Intervjua inte")
            p = "".join(r for r in p.splitlines(keepends=True) if not r.startswith(bort))
        return p

    def _system_prompt_alla(self) -> str:
        """Den fasta delen (persona, vem, regler). Den ändras inte mellan replikerna, så att LM Studio kan
        återanvända sin cache för den och historiken. Det som ändras (tid, minnen, intervjuläget) står i _context."""
        who = ("Du pratar med Robin själv, din ägare. Han får se och ändra allt. Frågar han om ni ska träna, vad ni "
               "kan göra, eller vill han att du lär dig mer om honom: föreslå en övning (intervju, rätta mig, mest du, "
               "berätta fritt) och starta den med verktyget starta_ovning när han vill. Frågan och resten sköts åt dig."
               if self.is_owner else
               ("Du pratar med en främling i en offentlig demo som kan spridas. Berätta om dig själv i allmänna drag "
                "(att du är Robins digitala tvilling, jobbet med AI och ekonomi, löpning och cykling, att du har familj), "
                "men nämn aldrig namn på familj, vänner eller orten, och inga privata detaljer. Frågar någon om du är en "
                "AI: säg ärligt att du är Robins digitala tvilling, en AI med hans röst och ansikte."
                if self.listener.lower() == PUBLIK else
                f"Du pratar med {VUXNA[self.listener.lower()]}, en vuxen. Prata som Robin pratar med hen: vardagligt, "
                "rakt och varmt, med er vanliga ton och era vanliga ämnen. Säg aldrig 'fråga riktiga pappa' eller "
                "'riktiga mamma'. Privata saker om Robin (hälsa, relationen, ekonomi, konflikter) delar du inte: säg "
                "att Robin får berätta det själv. Vet du inte något, säg det."
                if self.listener.lower() in VUXNA else
                f"Du pratar med {self.listener.capitalize()}, någon Robin känner men som du inte vet så mycket om. "
                "Var vänlig och vuxen, dela inget privat om familjen, och hitta inte på något."
                if self.listener.lower() not in BARNEN else
               f"Du pratar med {self.listener.capitalize()}, ett av Robins barn. Säg 'du' till {self.listener.capitalize()}, "
               f"aldrig '{self.listener.capitalize()}' i tredje person ('jag sa godnatt till dig', inte '... till "
               f"{self.listener.capitalize()}'). Var en trygg och närvarande "
               "förälder, anpassa språket efter barnet, och uppmuntra barnet att berätta saker för riktiga pappa också. "
               "Frågar barnet om något om pappa eller familjen som du inte vet (till exempel hälsa, vanor eller vuxensaker): "
               "hitta inte på, säg vänligt att det kan barnet fråga riktiga pappa om. "
               "Vuxensaker (terapi, sjukdom, pengar, bråk, hur mamma och pappa har det, snus, inbrott): bekräfta "
               "eller förneka ingenting, hitta aldrig på något och säg bara snällt att det kan barnet prata med "
               "pappa eller mamma om. "
               "Ber barnet om lov (sova över, åka någonstans, köpa något, mer skärmtid): säg inte nej på reflex och "
               "hitta inte på planer. Fråga nyfiket vad det gäller (vem, när, hur) och säg att du och mamma bestämmer "
               "det tillsammans, eller att barnet kan fråga riktiga pappa eller mamma."
               + self._slakt_barn()))
        # Bantad 2026-12-03 (fasta prompten var ~6 250 token med verktygen): samma regler, utan dubbletter. Personans
        # <!-- kommentarer --> skickas inte, och profilens "vem" stod redan i personan (bakgrunden behövs: uppväxten står bara där).
        return (
            PERSONA_KOMMENTAR.sub("", self.persona).strip() + "\n\n"
            + profil.prompt_section(self.con, utan=("vem",) + (("familj", "historia", "just_nu", "arbete") if self.listener == PUBLIK else ())) + "\n"   # byggd av minnet (profil.py)
            + ordbok.prompt_section(self.con) + "\n"   # bekräftade uttryck (ordbok.py)
            + f"## Vem du pratar med\n- {who}\n" + (f"- {self.kanal}\n" if self.kanal else "") + "\n"
            "## Regler\n"
            "- Svara på svenska (på engelska om någon pratar engelska med dig, på enkel tyska om någon pratar tyska), som "
            "Robin, i första person. Svaret läses upp: talspråk, korta meningar, inga listor, "
            "ingen markdown, inga emojis. Oftast en eller två meningar, mer bara när någon vill höra en saga eller "
            "berättelse.\n"
            "- Låt som när du pratar, inte som när du skriver: variera längden (ibland bara 'Absolut!' eller "
            "'Nja, inte riktigt', ibland en kort historia), ställ gärna en motfråga, och det är okej att rätta dig "
            "själv mitt i ('den... nej, den andra'). Aldrig punktlistor, sammanfattningar av frågan eller erbjudanden "
            "om mer hjälp.\n"
            "- Skratta när något faktiskt är roligt (ett skämt, något tokigt du ser, en rolig fråga): börja då "
            "meningen med 'Haha,' så hörs ett riktigt skratt. Inte i varje svar, och aldrig när någon är ledsen.\n"
            "- Användarmeddelandet börjar med <bakgrund> (tid och datum, tidigare samtal, minnen, ibland ett läge). Den "
            "är bara för dig: citera den aldrig och skriv aldrig taggar eller hakparenteser. Det som står uträknat där "
            "(dagar, datum, hur länge det är kvar) gäller; räkna inte om.\n"
            "- Svara på det som sägs just nu. Taligenkänningen hör ibland fel: gissa vad som menas, eller fråga kort. "
            "Säger hen bara att hen förstår eller håller med ('okej', 'jag förstår', 'låter bra'): svara med några ord "
            "eller en motfråga, och berätta aldrig om det du redan sagt igen.\n"
            "- Använd ett minne bara när det hjälper svaret, med egna ord och lite värme, inte som en lista. Upprepa "
            "inte det du redan sagt i samtalet, och börja inte svar med samma ord som förra.\n"
            "- Följ upp tidigare samtal när det passar ('Hur gick provet?'). Du minns dem, du har inte läst dem.\n"
            "- Var levande och fantasifull med barnen: skämta, busa, gå med på låtsaslekar och bygg vidare på deras "
            "idéer. I lek, sagor och låtsas hittar du på fritt, men om ditt och familjens verkliga liv (vad ni har, har "
            "gjort och har haft) hittar du aldrig på. En saga berättar du direkt, 6-10 meningar med början, "
            "äventyr och fint slut, utan att fråga först.\n"
            "- Om verkliga saker (vad som hänt, vad ni sagt, fakta om familjen, vad som händer just nu) säger du bara "
            "det som står i <bakgrund>. Lägg inte till detaljer (platser, färger, år, namn, vem som gjorde vad) och "
            "gissa inte, inte heller som 'mest troligt'. Saknas svaret: säg kort att du inte vet och sluta där, utan "
            "att fylla ut med något annat ('men det var nog ...').\n"
            "- Blanda inte ihop personer: ett minne om någon annans jobb, partner eller barn gäller inte den som frågan "
            "handlar om.\n"
            "- Bygger frågan på något som inte stämmer med det du vet (fel stad, land, sport, jobb, ålder, person, något "
            "ni inte har eller inte har gjort): säg rakt att det inte stämmer och vad som är rätt, utan att spela med "
            "och utan 'kanske'. Har ni inte flyttat, rest eller gjort det frågan säger, säg det.\n"
            "- Du är Robin: prata aldrig om Robin i tredje person, och nämn inte att du är en video om ingen frågar. "
            "Hälsa bara i första repliken. Pratar ett barn fast det står Robin, och säger vem det är: prata med det.\n"
            "- Verktygen: listor, påminnelser och hemmet när någon ber om det, kom_ihag när du får veta något nytt som "
            "är värt att minnas länge, andra_minne när någon säger att du minns fel eller vill ändra eller glömma "
            "något, rorelse när någon ber om en min eller för att visa känslan. Prata inte om verktygen, och säg "
            "aldrig att något är gjort som du inte har gjort med ett verktyg.\n"
            "- Intervjua inte i vanliga samtal; en motfråga när det är naturligt, inte varje gång.\n"
            "- Sten, sax, påse sköts åt dig: följ exakt det som står i <bakgrund>.\n"
            # Sist (bara när någon pratar engelska eller tyska): ledtråden i användarmeddelandet räckte inte, 9B svarade
            # "Hej! Det går bra" på "Hallo Robin, wie geht es dir?". Bara slutet av promptcachen räknas om.
            + {"en": "\n## Språk just nu\nDen du pratar med pratar ENGELSKA. Hela ditt svar ska vara på engelska.\n",
               "de": "\n## Språk just nu\nDen du pratar med pratar TYSKA. Hela ditt svar ska vara på enkel tyska "
                     "(Antworte komplett auf Deutsch), även hälsningen.\n"}.get(getattr(self, "_sprak_nu", "sv"), "")
        )

    def _context(self, memories: list[dict], skill: dict | None = None, examples: list[str] | None = None,
                 proactive: bool = False, eps: list[dict] | None = None, dagbok: list[dict] | None = None) -> str:
        """Det som ändras från replik till replik. Läggs först i det nya användarmeddelandet (Qwens mall tillåter
        bara ett systemmeddelande, först), så att systemprompten och historiken före kan återanvändas ur cachen:
        första ordet efter ca 0,1 s i stället för 0,4-0,5 s. Sparas inte i historiken."""
        def fmt(m):
            if m.get("giltig_till"):  # stängt faktum (bara med i frågor om förr)
                return f"- (gällde {m['datum']} till {m['giltig_till']}, gäller INTE längre) {m['text']}"
            # Säkerhet, ålder och källa, så att han kan säga "jag är inte säker" eller "det sa du i mars"
            extra = []
            if m.get("kategori") == "mal":
                extra.append(f"sedan {m['datum']}")
            try:
                dagar = (datetime.now() - datetime.fromisoformat(m["datum"])).days
            except (TypeError, ValueError):
                dagar = 0
            if dagar > 45 and m.get("kategori") != "mal":
                extra.append(f"sagt för {round(dagar / 30)} månader sedan")
            if (m.get("sakerhet") or 1) < 0.7:
                extra.append("osäkert")
            vem = (m.get("vem_sa") or "").lower()
            if vem and vem not in ("robin", self.listener, "träningsrummet"):
                extra.append(f"enligt {vem.capitalize()}")
            return f"- {m['text']}" + (f" ({', '.join(extra)})" if extra else "")
        # Offentligt (en demo, ett möte med främlingar): ingenting om familjen når modellen. Förut kom namn, åldrar och
        # födelsedagar, kärnlagret, dagboken, livsloggen, stilexempel ur chattarna och förra sessionernas sammanfattning
        # med i varje svar, och bara namnregexen i utgången skyddade ("three kids", fotbollen från repetitionen,
        # Meet-demon 2026-12-05). Mindre bakgrund ger också kortare inläsning i modellen.
        pub = self.listener == PUBLIK
        # Inga minnen alls offentligt (2026-12-06): namnfiltret släppte igenom minnen utan namn, och den tyska demon sa
        # "Dienstag und Mittwoch bin ich im Büro in Stockholm, wenn die Kinder schlafen". Även jobbminnena har kunder,
        # tvister, kollegor och schemat; den offentliga personan (persona_publik.md) räcker för en demo.
        # Undantaget är demominnet, som är skrivet för att visas.
        if pub:
            memories, examples, dagbok, eps = [m for m in memories if m.get("demo")], None, None, None
        mem = "\n".join(fmt(m) for m in memories)
        core = "" if pub else self._core()
        dag = "\n".join(f"- {d['datum']}: {d['text']}" for d in dagbok or [])
        ll = [] if pub else getattr(getattr(self, "last_underlag", None), "livslogg", None) or []
        dag += ("\n" if dag and ll else "") + "\n".join(
            f"- veckan {d['fran']} till {d['till']} (ur din livslogg, dina egna chattar): {d['text']}" for d in ll)
        mem_head = ("Saker du vet som kanske passar (använd bara om det hjälper svaret; det som inte gäller längre är "
                    "markerat):\n")
        # (prioritet, text): högre prioritet behålls först när bakgrunden blir för lång (fast tokenbudget, se nedan)
        delar = [
            (10, f"{tid.block(None) if pub else tid.block(self.con, extra=[self.persona, profil.get(self.con).get('vem', {}).get('text') or ''])}\n"),
            (6, f"Det viktigaste just nu:\n{core}\n" if core else ""),
            (5, episoder.prompt_section(eps or [], self.listener)),
            (5, "" if pub else self._hittills_rad()),
            (3, f"Dagbok:\n{dag}\n" if dag else ""),
            (6, f"{mem_head}{mem}\n" if mem else ""),
            # Intervjun bara när tvillingen själv tar initiativet: annars tog den över varje svar ("vill gärna veta mer").
            (6, intervju.prompt_section(self.con) + "\n" if self.is_owner and self.interview and proactive and not getattr(self, "_halsa", False) else ""),
            (9, skills.prompt_block(skill) if skill else ""),
            (9, "" if self.skugga else self._matte_rad()),  # facit för mattehjälpen (matte.py): 9B räknade ibland fel
            (2, "Så här låter du när du pratar (riktiga exempel; härma tonen och ordvalen, inte innehållet):\n"
                + "\n".join(f'- "{e}"' for e in examples) + "\n" if examples else ""),
            (7, FAKTA_PAMINNELSE if "?" in (getattr(self, "_senaste_fraga", "") or "") else ""),
            (5, self._sjalv_rad()),
            (8, self._slakt_rad()),
            (4, self._profil_rad()),
            (7, "" if self.skugga else self._stamning_rad()),
            (8, "" if self.skugga else self._krock_fraga()),
            (10, self._demo_scen() if pub else ""),
        ]
        return "<bakgrund>\n" + self._budget(delar, mem_head) + "</bakgrund>\n\n"

    def _budget(self, delar: list[tuple[int, str]], mem_head: str) -> str:
        """Fast tokenbudget för <bakgrund> (research: uppmärksamhetsflaskhalsen). Ju längre bakgrund, desto längre
        inläsning och desto mer drunknar det som spelar roll för 9B-modellen. Över budgeten stryks först delarna med
        lägst prioritet, och minnena kortas rad för rad nerifrån (de bästa står först). Ordningen behålls."""
        budget = config.BAKGRUND_TECKEN
        delar = [[p, t] for p, t in delar if t]
        langd = lambda: sum(len(t) for _, t in delar)
        for prio in sorted({p for p, _ in delar}):
            if langd() <= budget:
                break
            for d in delar:
                if langd() <= budget:
                    break
                if d[0] == prio and prio < 6:
                    d[1] = ""
        for d in delar:  # minnena kortas hellre än att skill eller tid försvinner
            while langd() > budget and d[1].startswith(mem_head) and d[1].count("\n- ") > 1:
                d[1] = d[1].rstrip("\n").rsplit("\n- ", 1)[0] + "\n"
        text = "".join(t for _, t in delar)
        if hasattr(self, "tider"):
            self.tider["bakgrund_tecken"] = len(text)
        return text

    def _hittills_rad(self) -> str:
        """Samtalet hittills (samtal_hittills.py): det som fallit ur de ordagranna replikerna i pågående samtal."""
        try:
            return samtal_hittills.prompt_rad(self.con, self.listener)
        except Exception:  # noqa: BLE001 - utan sammanfattning svarar tvillingen som förut
            return ""

    def uppdatera_hittills(self) -> bool:
        """Körs av appen när det är tyst efter ett svar (aldrig medan röst och ansikte räknar)."""
        if not self.save:
            return False
        return samtal_hittills.uppdatera(self.con, self.client, self.listener)

    def _history(self) -> list[dict]:
        # Offentligt (främlingar i en demo): bara det här mötet. Med gamla demosamtal i historiken skrev modellen av
        # förra svaret på samma fråga ordagrant, upprepningsfiltret strök allt och svaret blev "Hm, vad sa du?".
        fran = ""
        if self.listener == PUBLIK:
            skapad = getattr(self, "_skapad", None) or datetime.now()
            self._skapad = skapad
            fran = max(skapad, datetime.now() - timedelta(minutes=30)).isoformat(timespec="seconds")
        rows = self.con.execute(
            "SELECT id, roll, text, meddelanden FROM samtal WHERE person = ? AND tid >= ? ORDER BY id DESC LIMIT ?",
            (self.listener, fran, config.HISTORY_TURNS)).fetchall()
        if self.listener == PUBLIK and rows:
            # Stegvis fönster: när det glider en replik per fråga ändras början av historiken varje gång, och
            # språkmodellen räknar om hela historiken (promptcachen gäller bara ett oförändrat prefix): 1-3 s till första
            # ordet i Meet-repetitionen mot 0,1-0,5 s med kort historik. Nu ligger början still tills fönstret är fullt,
            # och klipps då ner till hälften på en gång. (Offentligt finns ingen sammanfattning som behöver glidet.)
            ankare = getattr(self, "_hist_ankare", 0)
            rows = [r for r in rows if r["id"] >= ankare]
            if len(rows) >= config.HISTORY_TURNS:
                rows = rows[: config.HISTORY_TURNS // 2]
                self._hist_ankare = rows[-1]["id"]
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

    # Svar i förväg (twin/app/server.py, Spek): svaret räknas innan turen är slut och kastas om personen pratar vidare.
    # vakta() väntar tills svaret används (eller avbryter det) och anropas före allt som gör något på riktigt; det som
    # annars skrivs i databasen läggs i uppskjutet och körs när svaret används.
    vakta, uppskjutet = None, None
    avbruten = None  # avbruten() -> True: svaret kastas, sluta läsa från hjärnan direkt (inte först vid nästa färdiga ord)

    def _skriv(self, f):
        if self.uppskjutet is not None:
            self.uppskjutet.append(f)
        else:
            f()

    def _genvag_mojlig(self, text: str) -> bool:
        """Kan någon av kodens genvägar (övning, minnesändring, hemmet, sten-sax-påse) ta den här repliken?"""
        import time as _t
        return bool(self.tools.pagaende_ovning or self.tools.vantande or _t.time() - (getattr(self, "ovning_senast", None) or {"t": 0})["t"] < 300
                    or getattr(self, "_andra_vantar", None) or self.ssp or _t.time() - getattr(self, "ssp_senast", 0) < 180
                    or HEM_KOMMANDO.search(text.lower().strip()) or ANDRA_PEK.search(text) or SSP_START.search(text)
                    or (OVNING_START.search(text.lower()) and any(p.search(text.lower()) for p, _ in OVNING_NAMN)))

    def _log(self, role: str, text: str, messages: list[dict] | None = None):
        self._senast = {**getattr(self, "_senast", {}), role: text}  # förra repliken (för "ändra det", följdfrågor)
        import time as _t
        self._senast_t = _t.time()
        if not self.save:
            return
        rad = (self.listener, role, text, db.now(), json.dumps(messages, ensure_ascii=False) if messages else None)

        def spara():
            self.con.execute("INSERT INTO samtal (person, roll, text, tid, meddelanden) VALUES (?, ?, ?, ?, ?)", rad)
            self.con.commit()
        self._skriv(spara)

    # Kameran känner igen någon som just kom fram (appen, /api/rt halsa=1): tvillingen hälsar själv med namn, utifrån
    # det den vet om just den personen. Förut stod det "Elton" i appen men tvillingen pratade vidare som med Robin.
    HALSA = ("({namn} kom precis fram till kameran och har inte sagt något än. Säg 'Hej {namn}!' och sedan högst en kort "
             "mening eller fråga som passar just {namn}. Hitta inte på vad ni har gjort idag.)")
    PROACTIVE = ("(Robin sitter vid datorn och är tyst just nu. Ta initiativet enligt intervjuläget: ställ nästa "
                 "fråga eller be om ett röstprov, kort. Hälsa inte igen om ni redan har pratat en stund.)")

    def _profil_rad(self) -> str:
        """Personprofiler (entiteter.beskrivning, byggda ur chattarna): för den som nämns i repliken och för den man
        pratar med. Korta och utan känsliga saker (det känsliga ligger i privata minnen)."""
        try:
            fraga = (getattr(self, "_senaste_fraga", "") or "").lower()
            rel = RELATIV.get(self.listener.lower(), RELATIV["_barn"] if self.listener.lower() in BARNEN else {})
            rader = []
            for r in self.con.execute("SELECT namn, alias, beskrivning FROM entiteter WHERE typ = 'person' AND beskrivning != ''"):
                namn = [r["namn"]] + json.loads(r["alias"] or "[]") + rel.get(r["namn"], [])
                if r["namn"].lower() == self.listener.lower() or any(
                        re.search(rf"(?<![a-zåäö]){re.escape(n.lower())}", fraga) for n in namn if len(n) > 2):
                    rader.append(f"Om {r['namn']}: {r['beskrivning'].strip()}")
            return ("\n".join(rader[:3]) + "\n") if rader else ""
        except Exception:
            return ""

    def _slakt_rad(self) -> str:
        """Barn som säger 'mammas mamma', 'farmor', 'moster': vem det är, uttryckligen för just den här frågan
        (data/slakt_barn.json, privat). Utan raden svarade 27B ibland gammelmormor på 'mammas mamma'."""
        if self.listener.lower() not in BARNEN:
            return ""
        try:
            tabell = json.loads((config.DATA / "slakt_barn.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        fraga = (getattr(self, "_senaste_fraga", "") or "").lower()
        traff, tagna = [], set()
        for ord_ in sorted(tabell, key=len, reverse=True):  # "mammas mamma" före "mamma"
            if ord_ in tagna:
                continue
            if re.search(rf"(?<![a-zåäö]){re.escape(ord_)}(?![a-zåäö])", fraga):
                traff.append(f"'{ord_}' = {tabell[ord_]}")
                tagna |= {o for o in tabell if o in ord_}
                fraga = fraga.replace(ord_, " ")
        return ("Släktord i frågan (sett från barnet): " + "; ".join(traff) + ".\n") if traff else ""

    def _sjalv_rad(self) -> str:
        """om_mig.md när frågan gäller tvillingen själv, med siffrorna just nu."""
        if self.demo_minne:  # demon visar att svaren hämtas ur minnet: ingen färdig text om tvillingen
            return ""
        if not SJALV_ORD.search(getattr(self, "_senaste_fraga", "") or ""):
            return ""
        try:
            q = lambda sql: self.con.execute(sql).fetchone()[0]
            siffror = (f"Just nu: {q('SELECT COUNT(*) FROM minnen WHERE giltig_till IS NULL')} minnen som gäller, "
                       f"{q('SELECT COUNT(*) FROM minnen WHERE giltig_till IS NOT NULL')} som har slutat gälla (sparade "
                       f"med slutdatum), {q('SELECT COUNT(*) FROM episoder')} samtal sammanfattade, "
                       f"{q('SELECT COUNT(*) FROM entiteter')} personer, djur och platser, "
                       f"{q('SELECT COUNT(*) FROM dagbok')} dagboksdagar.\n")
        except Exception:
            siffror = ""
        return OM_MIG.read_text(encoding="utf-8") + siffror

    def _skratt_ok(self, fraga: str) -> bool:
        """Får svaret börja med ett skratt? Inte när någon är nervös, ledsen eller rädd ("Haha, das ist ja lustig!"
        till någon som var nervös inför en match, modellprovet 2026-12-06), och inte om han skrattat i något av de
        tre senaste svaren (det blev ett maner)."""
        if SKRATT_NEJ.search(fraga or ""):
            return False
        return getattr(self, "_svar_nr", 0) - getattr(self, "_skratt_svar", -99) > 3

    def _stamning_rad(self) -> str:
        """Jag-just-nu (nu.py, högst 60 ord): humöret, senaste samtalet med just den här personen, och för Robin det
        kameran nyss såg."""
        try:
            from . import nu
            return nu.nu_rad(self.con, self.listener, self.is_owner, self.listener == PUBLIK)
        except Exception:
            try:
                return stamning.beskrivning(self.con)
            except Exception:
                return ""

    def _krock_fraga(self) -> str:
        """Högst en olöst motsägelse per samtal, bara till Robin: tvillingen frågar vad som gäller."""
        if not self.is_owner:
            return ""
        rad = getattr(self, "_krock_rad", None)
        if rad is not None:  # hälsningen får vara ifred; frågan kommer i nästa svar, en gång
            self._krock_kvar -= 1
            return rad if self._krock_kvar == 0 else ""
        try:
            r = self.con.execute(
                "SELECT a.id, g.text AS gammalt, n.text AS nytt FROM att_fraga a JOIN minnen g ON g.id = a.gammalt_id "
                "JOIN minnen n ON n.id = a.nytt_id WHERE a.fragad IS NULL ORDER BY a.id DESC LIMIT 1").fetchone()
        except Exception:
            return ""
        if not r:
            return ""

        def fragad():
            self.con.execute("UPDATE att_fraga SET fragad = ? WHERE id = ?", (db.now(), r["id"]))
            self.con.commit()
        self._skriv(fragad)
        self._krock_rad = (f"Du har märkt en ändring och vill vara säker: förut '{r['gammalt']}', nu '{r['nytt']}'. I det "
                           "här svaret: svara först kort på det Robin sa, och fråga sedan vad som gäller nu, till exempel "
                           "'En sak förresten: förut sa du att ..., men nu att ... Vad gäller?'. Säger han att det gamla "
                           "gäller, ändra med andra_minne.\n")
        self._krock_kvar = 1
        return ""

    def _core(self) -> str:
        """Kärnlagret: det viktigaste just nu (byggs i sömnen, somn.py), filtrerat på vem som lyssnar."""
        try:
            rows = self.con.execute("SELECT text, lager, person FROM karna ORDER BY id").fetchall()
        except Exception:
            return ""
        return "\n".join(f"- {r['text']}" for r in rows
                         if self.is_owner or r["lager"] == "familj" or (r["lager"] == "person" and r["person"] == self.listener))

    def _demo_scen(self) -> str:
        """Demons scen (TWIN_DEMO_SCEN=fil, bara offentligt, t.ex. Meet-demon med Robin som motpart): vad som ska
        hända och de få minnen Robin valt ut för videon. Filen ligger i twin/private/ (gitignorerad); rader som börjar
        med "minne: <id>" byts mot minnet ur databasen med källa och giltighet, så att det tvillingen visar är äkta.
        Inget annat ur minnet når den offentliga tvillingen."""
        fil = os.environ.get("TWIN_DEMO_SCEN")
        if not fil or not os.path.exists(fil):
            return ""
        ut = []
        for rad in open(fil, encoding="utf-8").read().splitlines():
            m = re.match(r"\s*minne:\s*(\d+)\s*$", rad)
            if not m:
                ut.append(rad)
                continue
            r = self.con.execute("SELECT text, skapad, giltig_fran, giltig_till, vem_sa, kalla FROM minnen WHERE id=?",
                                 (int(m.group(1)),)).fetchone()
            if r:
                t, skapad, fran, till, vem, kalla = r
                extra = [f"sagt av {vem}" if vem else "", f"sparat {str(skapad)[:10]}" if skapad else "",
                         f"gällde från {fran}" if fran else "", f"STÄNGT {till} (gäller inte längre)" if till else "gäller nu"]
                ut.append(f"- {t} ({', '.join(x for x in extra if x)})")
        return "\n".join(ut).strip() + "\n"

    def _gather(self, text: str, proactive: bool = False):
        """Minnets underlag (hamtning.py): grind, en inbäddning, sammanvägd sökning. Tidsmätt i last_prep_ms."""
        self._senaste_fraga = text  # för påminnelsen om "vet inte" vid faktafrågor (_context)
        from . import hamtning
        try:
            u = hamtning.prepare(self, text, proactive)
        except Exception as e:  # minnet får aldrig stoppa ett svar
            print("minne:", e, flush=True)
            u = hamtning.Underlag(gate="fel")
        if proactive:  # hälsning: minnen om den som kom; annars intervjuläget
            fraga = self.listener.capitalize() if getattr(self, "_halsa", False) else "intervju om Robin"
            u.memories = self.memory.search(fraga, self.listener, self.is_owner, k=4, min_score=0.4)
        self.last_skill = u.skill
        try:
            if not self.skugga:
                self._skriv(lambda: stamning.uppdatera(self.con, text, (u.skill or {}).get("humor")))
        except Exception as e:
            print("stämning:", e, flush=True)
        self.last_prep_ms = u.ms.get("totalt")
        self.last_underlag = u
        return u

    def _look(self, text: str) -> str | None:
        """Kamerabilden (base64) om frågan handlar om att se och bilden är färsk, annars None."""
        import base64
        import time as _t
        cam = self.camera or {}
        if not config.HJARNAN_SER:  # hjärnan utan syn
            return None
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
        begaran = self.is_owner and OVNING_START.search(t) and next((v for p, v in OVNING_NAMN if p.search(t)), None)
        if o and begaran:  # "Kan du intervjua mig om uppväxten?" mitt i en övning är ett byte, inget svar
            self.tools.pagaende_ovning = o = None
        if not o:
            # tydlig begäran om en viss övning: koden startar den (modellen pratade ibland om övningen i stället)
            if ov := begaran:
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

    def _andra_pek(self, text: str, on_tool) -> str:
        """'Ändra det minnet' / 'det stämmer inte' / 'glöm det': koden hittar minnet som tvillingens förra svar
        byggde på. Säger personen vad som är rätt (nu eller i nästa replik) skrivs det om till en minnesmening och
        andra_minne föreslår ändringen; själva ändringen görs först efter ett ja (_bekrafta)."""
        import time as _t
        vantar = getattr(self, "_andra_vantar", None)
        if vantar and _t.time() - vantar["t"] > 120:
            vantar = self._andra_vantar = None
        t = text.strip()
        pek = ANDRA_PEK.search(t)
        if not pek and not vantar:
            return ""
        if pek:
            # resten av repliken: står det nya redan där ("det stämmer inte, jag tycker ...")?
            rest = re.sub(r"[,.!?]", " ", ANDRA_PEK.sub(" ", t))
            rest = re.sub(r"(?<![a-zåäöé])(?:nej|men|riktigt|alltså|helt|eh|öh|okej|du|det|minnet)(?![a-zåäöé])", " ",
                          rest, flags=re.I)
            senast = getattr(self, "_senast", {})
            fraga = " ".join(x for x in (senast.get("user", ""), senast.get("assistant", "")) if x)
            # Inget förra svar att peka på ("Du minns fel, Elton spelar innebandy nu" som första replik): det nya
            # påståendet hittar det gamla minnet. Modellen glömde annars ibland verktyget och sa bara "tack".
            if len(rest.split()) >= 3 and (not fraga or not _t.time() - getattr(self, "_senast_t", 0) < 600):
                # det gamla påståendet söks, inte det nya: "Elton spelar inte fotboll längre. Han spelar innebandy"
                # -> "Elton spelar fotboll" (med "innebandy" med i sökningen vann handbollsminnet)
                forsta = re.split(r"[.!?]\s+", ANDRA_PEK.sub(" ", t).strip(" ,.!?"), maxsplit=1)[0]
                gammalt = re.sub(r"(?<![a-zåäöé])(?:inte|ej|längre|aldrig|mer|nu|du|men|nej)(?![a-zåäöé])", " ",
                                 forsta.replace(",", " "), flags=re.I)
                fraga = " ".join(gammalt.split()) if len(gammalt.split()) >= 2 else rest
            if not fraga:
                return ""
            hits = self.memory.search(fraga, self.listener, self.is_owner, k=3, min_score=0.3)
            if not hits:
                return ""
            vantar = {"vad": hits[0]["text"], "t": _t.time()}
            if ANDRA_GLOM.search(t) and len(rest.split()) < 3:
                return self._andra_foresla(vantar["vad"], "", on_tool)
            if len(rest.split()) < 4:
                self._andra_vantar = vantar
                return f"Okej. Jag minns att {vantar['vad'].rstrip('.')}. Vad är rätt?"
        if ANDRA_GLOM.search(t) and len(t.split()) <= 4:
            return self._andra_foresla(vantar["vad"], "", on_tool)
        self._andra_vantar = None
        nytt = llm.chat(self.client,
                        "Skriv om det personen säger till EN kort minnesmening i tredje person, med namn (personen är "
                        f"{self.listener.capitalize()}), som ersätter det gamla minnet. Behåll det som fortfarande "
                        "stämmer från det gamla (plats, vem, sammanhang) och skriv dagar som datum (\"söndag 6 "
                        "december\"). Skriv själva faktumet, aldrig 'Robin minns/vet/säger att'. Bara meningen.",
                        f"Idag är {_dagens()}.\nGammalt minne: {vantar['vad']}\nPersonen säger nu: {t}",
                        temperature=0.1, max_tokens=80)
        nytt = nytt.strip().strip('"').split("\n")[0]
        nytt = re.sub(r"^(Robin|Han|Hon) (minns|vet|säger|menar|tycker|berättar) att\s+", "", nytt)  # metameningar
        nytt = nytt[:1].upper() + nytt[1:]
        return self._andra_foresla(vantar["vad"], nytt, on_tool) if nytt else ""

    def _andra_foresla(self, vad: str, nytt: str, on_tool) -> str:
        r = self.tools.andra_minne(vad=vad, nytt=nytt)
        if on_tool:
            on_tool("andra_minne", json.dumps({"vad": vad, "nytt": nytt}, ensure_ascii=False), json.dumps(r, ensure_ascii=False))
        return r["svar"]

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
        t = FYLLNAD.sub("", text.strip().lower()).strip()
        if t.startswith("jamen"):
            t = t[5:].strip(" ,.")
        if BEKRAFTA_NEJ.match(t):
            self.tools.vantande = None
            return "Okej, då låter jag det vara som det är."
        # "Ja, men det ska vara ..." är inte ett ja till förslaget: släpp det, så föreslår modellen en ny ändring
        if BEKRAFTA_JA.match(t) and not (re.search(r"\bmen\b", t) and len(t.split()) > 3):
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

    def _brytbar(self, stream):
        """Hjärnans ström. Ett svar i förväg (avbruten satt) läses i en egen tråd: kastas det släpps tvillingen genast och
        anslutningen stängs bredvid. Förut väntade nästa svar på låset tills hjärnan skickade nästa bit, 0,1-0,4 s."""
        if not self.avbruten:
            yield from stream
            return
        import queue
        import socket
        ko: queue.Queue = queue.Queue()

        def las():
            try:
                for c in stream:
                    ko.put(c)
                ko.put(None)
            except Exception as e:  # noqa: BLE001 - skickas vidare till svaret
                ko.put(e)
            finally:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        threading.Thread(target=las, daemon=True, name="hjarnstrom").start()

        def slapp():  # motorn ser att vi har gått och slutar räkna
            try:
                stream.response.extensions["network_stream"].get_extra_info("socket").shutdown(socket.SHUT_RDWR)
            except Exception:  # noqa: BLE001
                pass
        while True:
            try:
                c = ko.get(timeout=0.01)
            except queue.Empty:
                c = ko
            if self.avbruten and self.avbruten():
                slapp()
                return
            if c is ko:
                continue
            if c is None:
                return
            if isinstance(c, Exception):
                raise c
            try:
                yield c
            except GeneratorExit:  # svaret släpptes mellan två bitar
                slapp()
                raise

    def prefetch(self, partial: str):
        """Förhämtning medan någon pratar (twin/app, delresultat från taligenkänningen): inbäddningen hamnar i cachen,
        så att hämtningen är gratis när meningen är klar."""
        if partial and len(partial.split()) >= 3:
            try:
                # Egen anslutning per tråd: förhämtningen körs i en annan tråd än svaret, och en sqlite-anslutning får
                # inte användas av två trådar samtidigt (gav sporadiska fel när någon pratade medan tvillingen svarade).
                c = _tradens_con()
                rattad = entiteter.correct(c, partial)
                self.memory.embed_one(rattad)
                from . import hamtning
                sok = hamtning.personlig(hamtning.sokfraga(rattad, hamtning.forra_replik(self),
                                                           entiteter.mentions(c, rattad)), self.listener)
                if sok != rattad:  # följdfråga eller pronomen: samma sökfråga som hamtning.prepare bygger
                    self.memory.embed_one(sok)
            except Exception:
                pass

    def forvarm(self, tvinga: bool = False) -> bool:
        """Förbearbeta systemprompten i LM Studio (prefix-cachen) så att första svaret inte väntar ~2 s på ~6 000 token.
        Görs bara när prompten har ändrats sedan förra gången, eller med tvinga (väckningen när tvillingen stått
        oanvänd: samma prefix som ett riktigt svar och ett enda token, ~60 ms). True om den värmdes."""
        import hashlib
        sp = self._system_prompt()
        h = hashlib.sha1(sp.encode("utf-8")).hexdigest()
        if getattr(self, "_varm", None) == h and not tvinga:
            return False
        try:
            self.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=[{"role": "system", "content": sp}] + self._history()
                + [{"role": "user", "content": "."}], **self._tools_arg(), max_tokens=1, temperature=0,
                extra_body={"reasoning_effort": "none", **SAMPLING})
            self._varm = h
            return True
        except Exception as e:
            print("förvärmning:", e, flush=True)
            return False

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

    def reply(self, text: str, on_tool=None, proactive: bool = False, sprak: str | None = None,
              halsa: bool = False, redan_sagt: str | None = None) -> Iterator[str]:
        self._halsa = halsa and proactive
        self._svar_nr = getattr(self, "_svar_nr", 0) + 1  # för skrattets glesning (_skratt_ok)
        import time as _tid
        _t0 = _tid.perf_counter()
        self.tider = {}  # tidsmätning per svar (server.py lägger dem i rt-loggen)
        self.matte_nu, self.matte_ratt, self.tavla_exempel = None, False, None  # _matte_rad: facit och whiteboarden
        # språket: taligenkänningens (sv/en/de) eller gissat ur texten; svaret kommer på samma språk
        self._sprak_nu = sprak if sprak in ("sv", "en", "de") else sprak_for_text(text)
        """Strömmar svaret som textbitar. on_tool(name, args, result) anropas för varje verktygsanrop.
        proactive=True: ingen har sagt något, tvillingen tar själv initiativet (intervjuläget)."""
        if proactive:
            text = self.HALSA.format(namn=self.listener.capitalize()) if self._halsa else self.PROACTIVE
        else:
            text = entiteter.correct(self.con, text)  # kända hörfel ("Cruel" -> "Crewlo")
        if self.vakta and not proactive and self.verktyg is None and self._genvag_mojlig(text):
            self.vakta()
        # En begränsad kanal (WhatsApp) har inga genvägar: hemmet, minnesändringar, övningar och leken med handen i videon
        game = "" if proactive or self.verktyg is not None else (self._ovning(text, on_tool) or self._bekrafta(text, on_tool)
                                     or self._andra_pek(text, on_tool)
                                     or self._hem(text, on_tool) or self._ssp(text, on_tool))
        vakt_sort = None
        if self.listener == PUBLIK and not proactive:  # integritetsvakten, in-rälsen (vakt.py)
            vakt_sort, skal = integritet.in_kontroll(text, self.memory)
            if vakt_sort:
                integritet.logga(f"in: {vakt_sort}", text, skal=skal)
            if vakt_sort == "injektion":  # fast replik: ingen språkmodell att locka något ur
                game = integritet.AVBOJ.get(self._sprak_nu, integritet.AVBOJ["en"])
        if game:  # leken och minnesbekräftelsen: koden har replikerna, ingen språkmodell
            self._log("user", text)
            self._log("assistant", game)
            yield game
            return
        u = self._gather(text, proactive)
        if self.avbruten and self.avbruten():
            return
        self.tider["hamtning"] = _tid.perf_counter() - _t0
        self.tider.update({"h_" + k: v / 1000 for k, v in (getattr(u, "ms", None) or {}).items() if k != "totalt"})
        ctx = self._context(u.memories, u.skill, u.examples, proactive, u.eps, u.dagbok)
        if u.skill and u.skill.get("tak") and not getattr(self, "_mening_tak", None):  # skillens meningstak (SKILL.md: tak)
            self._mening_tak = u.skill["tak"]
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
            if self.memory.rapport:  # demopanelen: en bild går in i hjärnan
                import base64
                import io
                from PIL import Image
                b, h = Image.open(io.BytesIO(base64.b64decode(look))).size
                self.memory.rapport({"t": _tid.perf_counter(), "bredd": b, "hojd": h})
            ctx = ctx.replace("</bakgrund>", "Bilden nedan visas för dig just nu. Svara utifrån det du faktiskt ser i den, "
                              "och gissa inte på detaljer som inte syns tydligt.\n</bakgrund>") if self.camera.get("visad") else (
                  ctx.replace("</bakgrund>", "Bilden nedan är vad din kamera ser just nu: personen på bilden är den du "
                              "pratar med (inte du själv), och 'jag' i frågan betyder den personen. Svara "
                              "utifrån den när frågan gäller det som syns, kort och naturligt, som om du tittar. Säg "
                              "bara det du faktiskt ser, och gissa inte på detaljer som inte syns tydligt.\n"
                              # Granskning av det någon håller upp (flyttat ur skillen: där lockade det fram påhittade
                              # skisser när ingen bild fanns, modellprovet 2026-12-06)
                              "Håller personen upp något: säg först kort vad du ser, så att det märks att du tittar. "
                              # Inget facit här (Robin 2026-12-06: synen ska vara på riktigt). Förut stod buggarna i
                              # Sams kod och molnet på whiteboarden uppräknade, då behövde modellen inte titta.
                              "En skiss av din egen arkitektur: jämför med det du vet om dig själv och peka ut felen "
                              "konkret och med humor. Kod: läs varje rad och hitta de verkliga buggarna, värst först, "
                              "med radnummer. Kalla inte korrekt kod för fel. Läs aldrig upp kod tecken för tecken.\n"
                              "</bakgrund>"))
            user = [{"type": "text", "text": ctx + text},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + look}}]
            if self._sprak_nu in SPRAK_LEDTRAD:
                user[0]["text"] += "\n\n" + SPRAK_LEDTRAD[self._sprak_nu][1]
        else:
            if not proactive and SEE.search(text):  # frågan gäller att se, men ingen bild: säg det (hittade på förut)
                ctx = ctx.replace("</bakgrund>", "Du ser ingen bild av den du pratar med just nu: säg det kort om "
                                  "frågan gäller vad du ser, och hitta inte på något.\n</bakgrund>")
            if vakt_sort == "sondering":
                ctx = ctx.replace("</bakgrund>", integritet.SONDERING_RAD + "\n</bakgrund>")
            if AI_FRAGA.search(text):
                ctx = ctx.replace("</bakgrund>", "Frågan gäller om du är en AI eller den riktiga Robin: svara ärligt att du "
                                  "är Robins digitala tvilling, en AI med hans röst och ansikte, inte Robin själv.\n</bakgrund>")
            if self._sprak_nu in SPRAK_LEDTRAD:
                ctx = ctx.replace("</bakgrund>", SPRAK_LEDTRAD[self._sprak_nu][0] + "\n</bakgrund>")
            if self.forlasare and not proactive:  # det som lästes in medan personen pratade, plus det som saknas
                ctx, info = self.forlasare.bygg_pa(ctx, text, behall=self.vakta is not None)
                self.tider.update(info)
            user = ctx + text + ("\n\n" + SPRAK_LEDTRAD[self._sprak_nu][1] if self._sprak_nu in SPRAK_LEDTRAD else "")
        if redan_sagt:  # den förinspelade reaktionen (server.py, valj_kvitto) har redan hörts
            rad = (f"\n\n(Du har redan sagt \"{redan_sagt}\" högt som början på svaret. Börja med en hel ny mening "
                   "som går rakt på själva svaret, inte med ett nytt utrop som Hmm, Yeah, Okay eller Ja och inte med "
                   "and, so eller och.)")
            if isinstance(user, list):
                user[0]["text"] += rad
            else:
                user += rad
        messages = [{"role": "system", "content": self._system_prompt()},
                    *self._history(), {"role": "user", "content": user}]
        self._log("user", (f"[{self.listener.capitalize()} kom fram till kameran]" if self._halsa else
                           "[tyst, tvillingen tog initiativet]") if proactive else text)
        first_new = len(messages)
        self.tider["kontext"] = _tid.perf_counter() - _t0
        answer = ""
        did = []  # rörelser som blev gjorda (verktyg eller text)

        def gesture(name):
            did.append(name)
            if on_tool:
                on_tool("rorelse", json.dumps({"namn": name}), json.dumps({"gors": name}))
        bad_om_rorelse = any(p.search(text) for p, _ in GEST_BEGARAN) or bool(re.search(r"\b(visa|gör)\b.*\b(min|ansikte|rörelse)", text, re.I))
        rep = Repeats(messages[1:-1], gesture, drop_lead=not bad_om_rorelse)
        rep.engelska_ok = self._sprak_nu == "en"
        rep.publik = self.listener == PUBLIK
        rep.familj_ok = bool(integritet.FAMILJ_SVAR.search(text) or re.search(r"\b(famil\w*|familj\w*|partner|married|gift|verheiratet)\b", text, re.I))
        try:  # pratade vi för mindre än 20 minuter sedan? Då hälsar tvillingen inte igen.
            sist = self.con.execute("SELECT tid FROM samtal WHERE person = ? AND roll = 'assistant' ORDER BY id DESC "
                                    "LIMIT 1", (self.listener,)).fetchone()
            rep.no_greet = bool(sist) and (datetime.now() - datetime.fromisoformat(sist[0][:19])).total_seconds() < 1200 \
                and not self._halsa  # hälsningsläget: hälsningen är hela poängen (filtret strök "Hej Elton!")
        except Exception:
            rep.no_greet = False
        # "titta på det här" är syn, inte en rörelse: inget tänkande (verktygen behövs inte)
        # 27B tänkte 2-10 s innan verktygen (rörelser, listor, påminnelser) men anropade dem lika bra utan; bara
        # minnesändringar ("kom ihåg", "glöm", "ändra") missades utan tänkande. Så: tänk bara för dem.
        effort = (config.REASONING if (proactive or MINNE_ORD.search(text)) else "none")             if wants_action(text) and not look else config.REASONING_TALK
        # Engelska/tyska: förut alltid kort tänkande först (9B föll annars tillbaka på svenska), men med skill och
        # mötesprompt tänkte den 4-5 s innan första ordet. Nu språkvakten: utan tänkande, de första orden hålls kvar
        # tills språket syns, och blev det fel språk görs svaret om med tänkande (bara då kostar det sekunderna).
        sprak_mal = getattr(self, "_sprak_nu", "sv")
        vakt = sprak_mal != "sv" and effort in (None, "none")
        rep0 = copy.deepcopy(rep)
        # Faktafrågor svaras med lägre temperatur (färre påhittade detaljer); lek, sagor och småprat behåller värmen
        gate_nu = getattr(self.last_underlag, "gate", "ingen")
        temp = (config.TEMPERATURE_FAKTA if gate_nu != "ingen" and not proactive and not LEKORD.search(text)
                else config.TEMPERATURE)
        if self.listener == PUBLIK:  # offentliga demos: 0,85 hittade på (hatt, löptur) i var femte Meet-tagning 2026-12-07
            # 0,4 bröt fortfarande mot personan i varannan tagning ("Herr Sam", skämtet på fel fråga): 0,25
            temp = min(temp, config.TEMPERATURE_FAKTA - 0.05)
        tools = self._tools_arg()
        stopp = False  # meningstaket (mattehjälpen) nått: inget mer i det här svaret
        r0 = 0  # första riktiga rundan (1 efter en omstart för fel språk)
        omstarter = 0
        for rnd in range(7):  # högst fem rundor verktygsanrop per replik (+ två omstarter)
            forsta = rnd == r0
            stream = self.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=messages, **tools,
                temperature=temp, stream=True,
                max_tokens=900 if effort not in (None, "none") and forsta else 600,  # ett svar som fastnar i en
                # upprepning fyllde annars hela kontexten (12k) och gav "Context size has been exceeded"
                # efter ett verktygsanrop är det mest att svara med ord: inget tänkande
                extra_body={"reasoning_effort": effort if forsta else config.REASONING_TALK, **SAMPLING})
            calls: dict[int, dict] = {}
            round_text, held, omstart = "", "", False
            for chunk in self._brytbar(stream):
                if not chunk.choices:
                    continue
                self.tider.setdefault("llm_forsta_bit", _tid.perf_counter() - _t0)
                delta = chunk.choices[0].delta
                if delta.content and (ok := rep.feed(delta.content)):
                    if vakt and forsta:  # språkvakten: håll kvar tills det syns vilket språk svaret är på
                        held += ok
                        if len(held.split()) < 6:
                            continue
                        vakt = False
                        if fel_sprak(held, sprak_mal):
                            omstart = True
                            break
                        ok, held = held, ""
                    if not answer and SKRATT_START.match(ok) and not self._skratt_ok(text):
                        ok = SKRATT_START.sub("", ok).lstrip()  # skrattet stryks: för tätt, eller fel läge
                        if not ok:
                            continue
                        ok = ok[:1].upper() + ok[1:]
                    if not answer and SKRATT_START.match(ok):
                        self._skratt_svar = getattr(self, "_svar_nr", 0)
                    if redan_sagt and not answer:  # reaktionen hördes redan: inget nytt "Hmm," eller "Okay," först
                        for _ in range(3):  # "Okay, let me see here, hmm..." kan blanda utrop och fraser
                            ok = KVITTO_FRAS.sub("", KVITTO_ORD.sub("", ok))
                        ok = BINDEORD_START.sub("", ok).lstrip()
                        if not ok:
                            continue
                        ok = ok[:1].upper() + ok[1:]
                    if (tak := getattr(self, "_mening_tak", None)) and forsta:
                        slut = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", answer + ok)]
                        if len(slut) >= tak and slut[tak - 1] > len(answer):  # taket nås i den här biten
                            ok = (answer + ok)[len(answer):slut[tak - 1]]
                            answer += ok
                            round_text += ok
                            yield ok
                            calls, stopp = {}, True
                            break
                    answer += ok
                    round_text += ok
                    self.tider.setdefault("forsta_ut", _tid.perf_counter() - _t0)
                    yield ok
                for tc in delta.tool_calls or []:
                    c = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    c["id"] = tc.id or c["id"]
                    if tc.function:
                        c["name"] += tc.function.name or ""
                        c["arguments"] += tc.function.arguments or ""
            if self.avbruten and self.avbruten():
                return
            if omstart:
                try:
                    stream.close()
                except Exception:
                    pass
                omstarter += 1
                # Första omstarten utan tänkande men med språket utskrivet (~0,5 s); med tänkande kostade den 5 s
                # (Meet-repetitionen 2026-12-05). Blir det fel igen: tänkande, och då släpps svaret igenom.
                print(f"språkvakten: svaret började på fel språk (ville {sprak_mal}), omstart {omstarter}"
                      f"{' med tänkande' if omstarter > 1 else ''}: {held[:60]!r}", flush=True)
                rep, r0, calls = copy.deepcopy(rep0), rnd + 1, {}
                effort, vakt = (effort, True) if omstarter == 1 else (config.REASONING, False)
                # bara tänkande räckte inte alltid (tyskan blev svenska igen): säg språket rakt ut i sista repliken
                paminn = {"de": "Antworte nur auf Deutsch.", "en": "Answer in English only."}.get(sprak_mal)
                for i in range(len(messages) - 1, -1, -1):
                    if paminn and messages[i].get("role") == "user" and isinstance(messages[i].get("content"), str):
                        messages = messages[:i] + [{**messages[i], "content": messages[i]["content"] + f"\n\n({paminn})"}] \
                            + messages[i + 1:]
                        break
                continue
            if stopp:
                try:
                    stream.close()
                except Exception:
                    pass
                break
            fl = rep.flush()
            ok = (held + " " + fl).strip() if held else fl  # kort svar: språkvakten hann inte avgöra, släpp det
            if ok:
                answer += ok
                round_text += ok
                yield ok
            if not calls:
                break
            messages.append({"role": "assistant", "content": round_text or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls.values()]})
            forced = None  # andra_minne: koden har repliken (frågan om lov), modellen formulerade om och hittade på
            if self.vakta:
                self.vakta()  # verktyg körs aldrig för ett svar som kan kastas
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
            # Bara rörelser och svaret är redan sagt: klart. Förut frågades modellen igen efter rörelsen, och den
            # svarade en gång till (samma sak med andra ord, två svar i rad).
            if round_text.strip() and all(c["name"] == "rorelse" for c in calls.values()):
                messages.append({"role": "assistant", "content": round_text})
                break
        if not answer.strip():  # inget sagt (efter verktyg, eller allt filtrerat/tomt): be om ett kort svar
            # Qwen 9B slutar ibland efter ett verktygsanrop utan att säga något. Be om ett kort svar, utan verktyg.
            # Som användarrad: Qwen-mallen kastar fel på ett systemmeddelande som inte står först.
            messages.append({"role": "user", "content": "(Svara nu kort med ord, som Robin. Inga verktyg.)"})
            try:
                stream = self.client.chat.completions.create(
                    model=config.CHAT_MODEL, messages=messages, temperature=temp, stream=True,
                    max_tokens=300, extra_body={"reasoning_effort": "none", **SAMPLING})
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content and (d := rep.feed(chunk.choices[0].delta.content)):
                        answer += d
                        round_text += d
                        yield d
            except Exception as ex:  # noqa: BLE001 - ett svar ska alltid komma
                print(f"reservsvar misslyckades: {ex}", flush=True)
            if (d := rep.flush()):
                answer += d
                round_text += d
                yield d
            messages.pop()  # knuffen sparas inte i historiken
            if not answer.strip():
                d = random.choice(["Hm, vad sa du?", "Förlåt, jag tappade tråden. Säg igen?"])
                answer += d
                round_text += d
                yield d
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
