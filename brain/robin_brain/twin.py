"""Tvillingens hjärna: persona + minne + verktyg mot Qwen i LM Studio (OpenAI-kompatibelt API).

Svaret strömmas token för token, så att röst och ansikte senare kan börja innan hela svaret är klart.
Thinking är avstängt (reasoning_effort=none): det halverar svarstiden och behövs inte i samtal.
"""
import json
from datetime import datetime
from typing import Iterator

from openai import OpenAI

from . import config, db
from .memory import Memory
from .tools import ToolRunner, tools_for

VECKODAGAR = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]
MANADER = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti",
           "september", "oktober", "november", "december"]


def swedish_now() -> str:
    n = datetime.now()
    return f"{VECKODAGAR[n.weekday()]} {n.day} {MANADER[n.month - 1]} {n.year}, kl. {n:%H:%M}"


class Twin:
    def __init__(self, listener: str, client: OpenAI | None = None):
        self.listener = listener.lower()
        self.is_owner = self.listener == config.OWNER
        self.client = client or OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")
        self.con = db.connect()
        self.memory = Memory(self.con, self.client)
        self.tools = ToolRunner(self.con, self.memory, self.listener, self.is_owner)
        # Den riktiga personan ligger i data/ (gitignorerad: familj och vänner). Mallen i repot är reserv.
        real = config.DATA / "persona.md"
        self.persona = (real if real.exists() else config.ROOT / "persona.md").read_text(encoding="utf-8")

    def _system_prompt(self, memories: list[dict]) -> str:
        who = ("Du pratar med Robin själv, din ägare. Han får se och ändra allt."
               if self.is_owner else
               f"Du pratar med {self.listener.capitalize()}, ett av Robins barn. Var en trygg och närvarande "
               "förälder, anpassa språket efter barnet, och uppmuntra barnet att berätta saker för riktiga pappa också.")
        mem = "\n".join(f"- [{m['id']}, {m['datum']}, {m['lager']}] {m['text']}" for m in memories) or "- (inget relevant)"
        return (
            f"{self.persona}\n\n"
            "## Läget nu\n"
            f"- Det är {swedish_now()}.\n"
            f"- {who}\n\n"
            "## Det du minns som kan vara relevant\n"
            f"{mem}\n\n"
            "## Regler\n"
            "- Svara alltid på svenska, som Robin, i första person. Svaret blir uppläst, så skriv som man pratar: "
            "korta meningar, inga listor, ingen markdown, inga emojis. Oftast räcker en eller två meningar, "
            "som i ett vanligt samtal. Säg mer bara om någon ber om det.\n"
            "- Använd verktygen när någon vill ändra listor eller påminnelser, och kom_ihag när du får veta något "
            "nytt som är värt att minnas (inte det som redan står bland minnena ovan). Du kan anropa flera verktyg "
            "i följd. Prata inte om verktygen, säg bara vad som är gjort. Säg aldrig att du har gjort något som du "
            "inte har gjort med ett verktyg.\n"
            "- Hitta inte på minnen. Vet du inte, säg det.\n"
            "- Du syns som video. Ber någon dig titta åt ett håll, nicka eller skaka på huvudet, gör det med "
            "verktyget rorelse och svara kort, till exempel 'Så här?'. Höger och vänster är din egen.\n"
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
        self.con.execute("INSERT INTO samtal (person, roll, text, tid, meddelanden) VALUES (?, ?, ?, ?, ?)",
                         (self.listener, role, text, db.now(),
                          json.dumps(messages, ensure_ascii=False) if messages else None))
        self.con.commit()

    def reply(self, text: str, on_tool=None) -> Iterator[str]:
        """Strömmar svaret som textbitar. on_tool(name, args, result) anropas för varje verktygsanrop."""
        memories = self.memory.search(text, self.listener, self.is_owner)
        messages = [{"role": "system", "content": self._system_prompt(memories)},
                    *self._history(), {"role": "user", "content": text}]
        self._log("user", text)
        first_new = len(messages)
        answer = ""
        for _ in range(5):  # högst fem rundor verktygsanrop per replik
            stream = self.client.chat.completions.create(
                model=config.CHAT_MODEL, messages=messages, tools=tools_for(self.is_owner),
                temperature=0.7, stream=True, extra_body={"reasoning_effort": config.REASONING})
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
        turn = messages[first_new:]
        if turn:  # det blev verktygsanrop: spara hela förloppet så att historiken visar dem
            turn.append({"role": "assistant", "content": round_text})
        self._log("assistant", answer, turn or None)
