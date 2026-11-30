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


def connect() -> sqlite3.Connection:
    config.DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DATA / "tvilling.db")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con
