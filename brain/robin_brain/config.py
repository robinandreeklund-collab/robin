"""Inställningar. Allt kan ändras med miljövariabler."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("ROBIN_DATA", ROOT / "data"))  # gitignorerad: minnen, listor, samtal

# 127.0.0.1, inte localhost: på Windows provas IPv6 (::1) först och varje anrop väntar då ca 2 s.
LMSTUDIO_URL = os.environ.get("LMSTUDIO_URL", "http://127.0.0.1:1234/v1")
# Identifierarna som setup.ps1 laddar modellerna med i LM Studio.
CHAT_MODEL = os.environ.get("ROBIN_CHAT_MODEL", "robin-hjarna")
EMBED_MODEL = os.environ.get("ROBIN_EMBED_MODEL", "robin-minne")

OWNER = os.environ.get("ROBIN_OWNER", "robin")  # den som har ägarrättigheter

MEMORY_TOP_K = 5
MEMORY_MIN_SCORE = 0.45  # cosinuslikhet med bge-m3; under detta räknas minnet som irrelevant
HISTORY_TURNS = 12  # så många tidigare repliker skickas med till modellen
