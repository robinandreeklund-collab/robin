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

from . import config, db, intervju, ordbok, profil, skills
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
    r"påminn|kom ihåg|glöm|spara|anteckna|"
    r"titta|kolla (?:åt|till|upp|ner|hit|mot)|nicka|skaka|luta|vänd|huvud|rör på|"
    r"röstprov|läs|mening|spela in|inspelning|prov|intervju|nästa fråga|fråga mig",
    re.IGNORECASE)


TAG = re.compile(r"<[^>]{0,80}>")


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
        # Den riktiga personan ligger i data/ (gitignorerad: familj och vänner). Mallen i repot är reserv.
        real = config.DATA / "persona.md"
        self.persona = (real if real.exists() else config.ROOT / "persona.md").read_text(encoding="utf-8")
        self.last_skill: dict | None = None  # skill (med humör) för senaste repliken; servern skickar humöret till rösten

    def _system_prompt(self) -> str:
        """Den fasta delen (persona, vem, regler). Den ändras inte mellan replikerna, så att LM Studio kan
        återanvända sin cache för den och historiken. Det som ändras (tid, minnen, intervjuläget) står i _context."""
        who = ("Du pratar med Robin själv, din ägare. Han får se och ändra allt."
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
            "som i ett vanligt samtal. Säg mer bara om någon ber om det.\n"
            "- Användarmeddelandet kan börja med <bakgrund>...</bakgrund>: tid, det du minns som kan vara relevant "
            "och intervjuläget. Det är bara för dig. Säg det aldrig ordagrant, och skriv aldrig taggar eller "
            "hakparenteser.\n"
            "- Använd verktygen när någon vill ändra listor eller påminnelser, och kom_ihag när du får veta något "
            "nytt som är värt att minnas (inte det som redan står bland minnena i <bakgrund>). Du kan anropa flera "
            "verktyg i följd. Prata inte om verktygen, säg bara vad som är gjort. Säg aldrig att du har gjort något "
            "som du inte har gjort med ett verktyg.\n"
            "- Hitta inte på minnen. Vet du inte, säg det.\n"
            "- Svara på det som frågas, med det du vet. Byt inte ämne, och försök inte intervjua eller lära dig mer i "
            "ett vanligt samtal (det görs i träningsrummet). Ställ en motfråga bara när det är naturligt, inte varje gång.\n"
            "- Frågar någon vad du vet om dem eller någon annan: berätta det konkreta du vet ur minnena, kort.\n"
            "- Du syns som video. Ber någon dig titta åt ett håll, nicka eller skaka på huvudet, gör det med "
            "verktyget rorelse och svara kort, till exempel 'Så här?'. Höger och vänster är din egen.\n"
        )

    def _context(self, memories: list[dict], skill: dict | None = None, examples: list[str] | None = None,
                 proactive: bool = False) -> str:
        """Det som ändras från replik till replik. Läggs först i det nya användarmeddelandet (Qwens mall tillåter
        bara ett systemmeddelande, först), så att systemprompten och historiken före kan återanvändas ur cachen:
        första ordet efter ca 0,1 s i stället för 0,4-0,5 s. Sparas inte i historiken."""
        mem = "\n".join(f"- [{m['id']}, {m['datum']}, {m['lager']}] {m['text']}" for m in memories) or "- (inget relevant)"
        return (
            f"<bakgrund>\nDet är {swedish_now()}.\n"
            f"Det du minns som kan vara relevant:\n{mem}\n"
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

    ABOUT = re.compile(r"vad (vet|minns|kan) du (redan )?(om|egentligen om)|vad har du lärt dig|berätta (vad du vet|om mig)",
                       re.IGNORECASE)

    def _memories(self, text: str) -> list[dict]:
        """Minnen till repliken. 'Vad vet du om mig/Evelina?' får många (och de säkraste), inte bara 5 lika ord."""
        if self.ABOUT.search(text):
            found = self.memory.search(text, self.listener, self.is_owner, k=15, min_score=0.3)
            if len(found) < 10:
                ids = {m["id"] for m in found}
                found += [m for m in self.memory.list(limit=60) if m["id"] not in ids and
                          (self.is_owner or m["lager"] == "familj")][:15 - len(found)]
            return found
        return self.memory.search(text, self.listener, self.is_owner)

    def _style(self, text: str, proactive: bool = False):
        """Skill för läget (med humör) och riktiga exempel på hur Robin pratar."""
        self.last_skill = None
        if proactive or not text.strip():
            return None, []
        try:
            self.last_skill = skills.choose(self.memory, text, self.listener, self.is_owner)
            examples = ordbok.examples_for(self.con, self.memory, self.memory._embed([text])[0])
        except Exception as e:  # stilen får aldrig stoppa ett svar
            print("stil:", e, flush=True)
            examples = []
        return self.last_skill, examples

    def answer_once(self, text: str, temperature: float = 0.7) -> str:
        """Ett svar som tvillingen skulle ge, utan historik, verktyg eller sparande (träningsrummet)."""
        memories = self._memories(text)
        skill, examples = self._style(text)
        messages = [{"role": "system", "content": self._system_prompt()},
                    {"role": "user", "content": self._context(memories, skill, examples) + text}]
        r = self.client.chat.completions.create(model=config.CHAT_MODEL, messages=messages, temperature=temperature,
                                                max_tokens=300, extra_body={"reasoning_effort": "none"})
        return (r.choices[0].message.content or "").strip()

    def reply(self, text: str, on_tool=None, proactive: bool = False) -> Iterator[str]:
        """Strömmar svaret som textbitar. on_tool(name, args, result) anropas för varje verktygsanrop.
        proactive=True: ingen har sagt något, tvillingen tar själv initiativet (intervjuläget)."""
        if proactive:
            text = self.PROACTIVE
        memories = self._memories("intervju om Robin" if proactive else text)
        skill, examples = self._style(text, proactive)
        messages = [{"role": "system", "content": self._system_prompt()},
                    *self._history(), {"role": "user", "content": self._context(memories, skill, examples, proactive) + text}]
        self._log("user", "[tyst, tvillingen tog initiativet]" if proactive else text)
        first_new = len(messages)
        answer = ""
        effort = config.REASONING if proactive or wants_action(text) else config.REASONING_TALK
        for rnd in range(5):  # högst fem rundor verktygsanrop per replik
            stream = self.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=messages, tools=tools_for(self.is_owner),
                temperature=0.7, stream=True,
                # efter ett verktygsanrop är det mest att svara med ord: inget tänkande
                extra_body={"reasoning_effort": effort if rnd == 0 else config.REASONING_TALK})
            calls: dict[int, dict] = {}
            round_text = ""
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    answer += delta.content
                    round_text += delta.content
                    yield delta.content
                for tc in delta.tool_calls or []:
                    c = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    c["id"] = tc.id or c["id"]
                    if tc.function:
                        c["name"] += tc.function.name or ""
                        c["arguments"] += tc.function.arguments or ""
            if not calls:
                break
            messages.append({"role": "assistant", "content": round_text or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls.values()]})
            for c in calls.values():
                result = self.tools.run(c["name"], c["arguments"])
                if on_tool:
                    on_tool(c["name"], c["arguments"], result)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
        if not round_text.strip() and messages[-1]["role"] == "tool":
            # Qwen 9B slutar ibland efter ett verktygsanrop utan att säga något. Be om ett kort svar, utan verktyg.
            messages.append({"role": "system", "content": "Svara nu kort med ord, som Robin. Inga verktyg."})
            stream = self.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=messages, temperature=0.7, stream=True,
                extra_body={"reasoning_effort": "none"})
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    d = chunk.choices[0].delta.content
                    answer += d
                    round_text += d
                    yield d
            messages.pop()  # systemknuffen sparas inte i historiken
        # Taggar som modellen skrivit som text (<rorelse ...>) sparas inte: annars lär den sig att skriva dem.
        answer, round_text = TAG.sub("", answer).strip(), TAG.sub("", round_text).strip()
        turn = messages[first_new:]
        if turn:  # det blev verktygsanrop: spara hela förloppet så att historiken visar dem
            turn.append({"role": "assistant", "content": round_text})
        self._log("assistant", answer, turn or None)
