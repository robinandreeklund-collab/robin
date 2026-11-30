"""Lokal databas (SQLite). Allt tvillingen sparar ligger här, i den egna plattformen."""
import sqlite3
from datetime import datetime

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS minnen (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    lager TEXT NOT NULL CHECK (lager IN ('familj', 'person', 'privat')),
    person TEXT NOT NULL,          -- vem minnet handlar om / kom från
    skapad TEXT NOT NULL,
    embedding BLOB NOT NULL        -- float32, bge-m3 (1024 dim)
);
CREATE TABLE IF NOT EXISTS inkop (
    id INTEGER PRIMARY KEY,
    vara TEXT NOT NULL,
    tillagd_av TEXT NOT NULL,
    skapad TEXT NOT NULL,
    klar INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS paminnelser (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    nar TEXT NOT NULL,             -- ISO 8601, lokal tid
    for_vem TEXT NOT NULL,
    skapad_av TEXT NOT NULL,
    klar INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS samtal (
    id INTEGER PRIMARY KEY,
    person TEXT NOT NULL,          -- vem tvillingen pratade med
    roll TEXT NOT NULL,            -- user / assistant
    text TEXT NOT NULL,
    tid TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# Träningen (2026-11-30), efter DeerFlows minne (DeerMem): varje minne har en kategori, en säkerhet (0-1),
# en källa och ett tema. Fulltextsökning (FTS5) ihop med vektorerna gör hela minnet sökbart. Se
# research/traning-av-tvillingen.md.
KATEGORIER = ["kunskap", "preferens", "asikt", "beteende", "fras", "relation", "tankestil", "mal", "rattelse"]

SCHEMA_TRANING = """
CREATE VIRTUAL TABLE IF NOT EXISTS minnen_fts USING fts5(text, content='minnen', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS minnen_ai AFTER INSERT ON minnen BEGIN
  INSERT INTO minnen_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS minnen_ad AFTER DELETE ON minnen BEGIN
  INSERT INTO minnen_fts(minnen_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS minnen_au AFTER UPDATE OF text ON minnen BEGIN
  INSERT INTO minnen_fts(minnen_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO minnen_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TABLE IF NOT EXISTS profil (falt TEXT PRIMARY KEY, text TEXT NOT NULL, uppdaterad TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS traning (
    id INTEGER PRIMARY KEY,
    tema TEXT NOT NULL,
    ovning TEXT NOT NULL,          -- intervju / ratta / mestdu / snabbkoll / kansla / beratta
    fraga TEXT,                    -- frågan eller situationen
    tvilling TEXT,                 -- tvillingens svar (ratta), eller svar A (mestdu)
    tvilling_b TEXT,               -- svar B (mestdu)
    robin TEXT,                    -- Robins eget svar eller rättelse
    val TEXT,                      -- ratt / rattad / a / b / ingen
    larde TEXT,                    -- det tvillingen lärde sig
    skapad TEXT NOT NULL,
    besvarad TEXT
);
CREATE TABLE IF NOT EXISTS ordbok (
    fras TEXT PRIMARY KEY,
    antal INTEGER NOT NULL DEFAULT 0,
    poang REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'vantar',   -- vantar / ofta / ibland / aldrig
    egen INTEGER NOT NULL DEFAULT 0,          -- Robin lade till den själv
    uppdaterad TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS exempel (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL UNIQUE,     -- något Robin faktiskt har sagt (för riktiga exempel i prompten)
    kalla TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS likhet (id INTEGER PRIMARY KEY, tid TEXT NOT NULL, resultat TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS komprimering (person TEXT PRIMARY KEY, sista_id INTEGER NOT NULL);
"""


def connect() -> sqlite3.Connection:
    config.DATA.mkdir(parents=True, exist_ok=True)
    # Webbservern hanterar varje anrop i en egen tråd; anropen per tvilling serialiseras där med ett lås.
    con = sqlite3.connect(config.DATA / "tvilling.db", check_same_thread=False, timeout=15)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    # Verktygsanropen i en replik sparas som JSON, så att historiken visar modellen vad som faktiskt gjordes.
    if "meddelanden" not in {r[1] for r in con.execute("PRAGMA table_info(samtal)")}:
        con.execute("ALTER TABLE samtal ADD COLUMN meddelanden TEXT")
    cols = {r[1] for r in con.execute("PRAGMA table_info(minnen)")}
    for col, decl in [("kategori", "TEXT NOT NULL DEFAULT 'kunskap'"), ("sakerhet", "REAL NOT NULL DEFAULT 0.7"),
                      ("kalla", "TEXT NOT NULL DEFAULT ''"), ("tema", "TEXT NOT NULL DEFAULT ''"),
                      ("uppdaterad", "TEXT")]:
        if col not in cols:
            con.execute(f"ALTER TABLE minnen ADD COLUMN {col} {decl}")
    fresh_fts = not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'minnen_fts'").fetchone()
    con.executescript(SCHEMA_TRANING)
    if fresh_fts:  # minnen som fanns innan fulltextsökningen
        con.execute("INSERT INTO minnen_fts(minnen_fts) VALUES ('rebuild')")
    con.commit()
    return con
