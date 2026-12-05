"""Skills: hur Robin gör i olika lägen, och med vilket humör (som DeerFlows SKILL.md-paket).

En skill är en mapp med SKILL.md: överst ett huvud med namn, beskrivning, utlösande ord, humör och vem den gäller,
sedan instruktionerna i Robins stil ("Så här tröstar jag ..."). Inför varje replik väljs högst en skill: på ord
(`ord:`) eller på betydelse (bge-m3 mellan repliken och beskrivningen). Den valda skillens text läggs i <bakgrund>,
och dess humör styr rösten (röstservern har en röstinställning och, när det finns, ett eget referensklipp per humör).

Startversionerna ligger i brain/skills/ (i git). Det träningsrummet skriver och förbättrar ligger i
brain/data/skills/ (gitignorerat, kan innehålla privata saker) och går före startversionen med samma namn.
"""
import re
from pathlib import Path

import numpy as np

from . import config, llm

REPO_DIR = config.ROOT / "skills"
DATA_DIR = config.DATA / "skills"
HUMOR = {
    "neutral": "Vanlig, avslappnad röst",
    "glad": "Glad och entusiastisk",
    "lugn": "Lugn, mjuk och tröstande",
    "bestamd": "Bestämd men vänlig",
    "busig": "Busig och lekfull",
    "berattande": "Lugnt berättartempo",
}
MATCH_SCORE = 0.56   # cosinuslikhet bge-m3 mellan repliken och skillens beskrivning (+ utlösande ord)
MARGIN = 0.04        # och så mycket bättre än näst bästa skill
FIELDS = ("name", "title", "description", "humor", "for", "ord", "aktiv", "tak")


def _parse(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2).strip()


def _render(meta: dict, body: str) -> str:
    head = "\n".join(f"{k}: {meta.get(k, '')}" for k in FIELDS)
    return f"---\n{head}\n---\n\n{body.strip()}\n"


def load_all() -> dict[str, dict]:
    out = {}
    for base, source in ((REPO_DIR, "start"), (DATA_DIR, "egen")):
        for f in sorted(base.glob("*/SKILL.md")) if base.exists() else []:
            meta, body = _parse(f.read_text(encoding="utf-8"))
            slug = f.parent.name
            out[slug] = {
                "slug": slug, "title": meta.get("title") or slug, "description": meta.get("description", ""),
                "humor": meta.get("humor") if meta.get("humor") in HUMOR else "neutral",
                "for": meta.get("for") or "alla", "ord": [w.strip().lower() for w in meta.get("ord", "").split(",") if w.strip()],
                "aktiv": meta.get("aktiv", "true").lower() != "false", "body": body, "kalla": source,
                "tak": int(meta["tak"]) if meta.get("tak", "").isdigit() else None,  # högst så många meningar
            }
    return out


def save(slug: str, data: dict) -> dict:
    slug = re.sub(r"[^a-z0-9_-]", "", slug.lower().replace("å", "a").replace("ä", "a").replace("ö", "o").replace(" ", "_"))
    if not slug:
        raise ValueError("namn saknas")
    meta = {"name": slug, "title": data.get("title") or slug, "description": data.get("description", ""),
            "humor": data.get("humor") if data.get("humor") in HUMOR else "neutral", "for": data.get("for") or "alla",
            "ord": ", ".join(data.get("ord") or []) if isinstance(data.get("ord"), list) else data.get("ord", ""),
            "aktiv": "true" if data.get("aktiv", True) else "false", "tak": str(data.get("tak") or "")}
    d = DATA_DIR / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(_render(meta, data.get("body", "")), encoding="utf-8")
    _EMB.clear()
    return load_all()[slug]


_EMB: dict[str, np.ndarray] = {}


def choose(memory, text: str, listener: str, is_owner: bool) -> dict | None:
    """Den skill som passar repliken bäst, eller None."""
    skills = [s for s in load_all().values() if s["aktiv"] and (
        s["for"] == "alla" or (s["for"] == "barn" and not is_owner) or (s["for"] == "robin" and is_owner))]
    if not skills or not text.strip():
        return None
    low = text.lower()
    for s in skills:  # utlösande ord först: säkrast
        if any(re.search(r"(?<![\wåäö])" + re.escape(w) + r"(?![\wåäö])", low) for w in s["ord"]):
            return {**s, "via": "ord"}
    missing = [s for s in skills if s["slug"] not in _EMB]
    if missing:
        vecs = memory._embed([f"{s['title']}: {s['description']} Till exempel: {', '.join(s['ord'])}." for s in missing])
        for s, v in zip(missing, vecs):
            _EMB[s["slug"]] = v
    q = memory._embed([text])[0]
    ranked = sorted(skills, key=lambda s: -float(_EMB[s["slug"]] @ q))
    score = float(_EMB[ranked[0]["slug"]] @ q)
    second = float(_EMB[ranked[1]["slug"]] @ q) if len(ranked) > 1 else 0.0
    # Bara när den passar tydligt bättre än nästa: korta repliker ("Hur mår du?") liknar annars allt lite.
    if score >= MATCH_SCORE and score - second >= MARGIN:
        return {**ranked[0], "via": f"betydelse {score:.2f}"}
    return None


def prompt_block(skill: dict) -> str:
    return (f"Skill just nu: {skill['title']} (humör: {HUMOR.get(skill['humor'], skill['humor']).lower()}). "
            f"Gör så här:\n{skill['body']}\n")


def improve(con, client, slug: str) -> dict:
    """Skriver om en skill med det tvillingen har lärt sig (minnen, rättelser, träningssvar) om just det läget."""
    s = load_all()[slug]
    from .memory import Memory
    mem = Memory(con, client)
    facts = mem.search(f"{s['title']}: {s['description']}", "robin", True, k=25, min_score=0.42)
    lessons = con.execute("SELECT fraga, robin, larde FROM traning WHERE robin IS NOT NULL AND robin != '' "
                          "ORDER BY id DESC LIMIT 200").fetchall()
    rel = []
    if lessons:
        qv = mem._embed([f"{s['title']}: {s['description']}"])[0]
        vecs = mem._embed([f"{r['fraga']} -> {r['robin']}"[:500] for r in lessons])
        order = np.argsort(-(vecs @ qv))
        for i in order[:12]:
            if float(vecs[i] @ qv) < 0.45:
                break
            r = lessons[int(i)]
            rel.append(f"- Läget: {r['fraga']}\n  Robin: {r['robin']}" + (f"\n  Lärdom: {r['larde']}" if r["larde"] else ""))
    known = "\n".join(f"- [{f['kategori']}] {f['text']}" for f in facts) or "(inget)"
    body = llm.chat(
        client,
        "Du skriver en skill (instruktion) för Robins digitala tvilling: hur Robin själv gör i ett visst läge, i "
        "första person ('Jag ...'), konkret, på svenska, max 12 korta punkter. Ta med exakta fraser han använder, "
        "inom citattecken. Bygg bara på det som står i underlaget; behåll det som redan stämmer i nuvarande text.",
        f"Skill: {s['title']}\nBeskrivning: {s['description']}\n\nNuvarande text:\n{s['body']}\n\n"
        f"Det tvillingen vet:\n{known}\n\nTräningssvar från Robin:\n" + ("\n".join(rel) or "(inga än)"),
        temperature=0.3, max_tokens=900)
    return save(slug, {**s, "body": body})


def from_theme(con, client, tema: str, titel: str, beskrivning: str) -> dict:
    """Ny skill från ett träningstema."""
    meta = llm.chat_json(
        client, "Du föreslår en skill för Robins digitala tvilling.",
        f"Tema: {titel} ({beskrivning}). Föreslå namn (gemener, a-z och _), titel, en mening beskrivning av när den "
        f"ska användas, humör (ett av {', '.join(HUMOR)}), vem den gäller (alla/barn/robin) och 3-6 utlösande ord. "
        'Svara som {"name": "", "title": "", "description": "", "humor": "", "for": "", "ord": []}.') or {}
    slug = meta.get("name") or tema
    save(slug, {**meta, "body": "Jag ... (fylls i från träningen)"})
    return improve(con, client, load_all_slug(slug))


def load_all_slug(slug: str) -> str:
    s = re.sub(r"[^a-z0-9_-]", "", slug.lower().replace("å", "a").replace("ä", "a").replace("ö", "o").replace(" ", "_"))
    return s
