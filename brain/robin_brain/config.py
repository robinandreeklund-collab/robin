"""Inställningar. Allt kan ändras med miljövariabler."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("ROBIN_DATA", ROOT / "data"))  # gitignorerad: minnen, listor, samtal

# 127.0.0.1, inte localhost: på Windows provas IPv6 (::1) först och varje anrop väntar då ca 2 s.
LMSTUDIO_URL = os.environ.get("LMSTUDIO_URL", "http://127.0.0.1:1234/v1")
# Minnesmodellen: bge-m3 finjusterad på Robins minnen (minnessok/finjustera.py) i minnestjänsten (reranker_server.py,
# port 8799) när den finns, annars grundmodellen i LM Studio. Databasens vektorer måste vara gjorda med samma modell
# (minnessok/omindexera.py); att blanda gör sökningen meningslös.
_FINJUSTERAD = Path(__file__).resolve().parents[1] / "data" / "modeller" / "bge-m3-robin"
EMBED_URL = os.environ.get("ROBIN_EMBED_URL", "http://127.0.0.1:8799/v1" if _FINJUSTERAD.exists() else "http://127.0.0.1:1234/v1")
# Identifierarna som setup.ps1 laddar modellerna med i LM Studio.
CHAT_MODEL = os.environ.get("ROBIN_CHAT_MODEL", "robin-hjarna")
# Tar hjärnan emot bilder? ROBIN_HJARNAN_SER=0 skickar ingen kamerabild (FITQ ser sedan --vision, 2026-12-09)
HJARNAN_SER = os.environ.get("ROBIN_HJARNAN_SER", "1") != "0"
EMBED_MODEL = os.environ.get("ROBIN_EMBED_MODEL", "robin-minne")
# cross-encoder som sorterar om minnesträffarna (brain/reranker_server.py, bge-reranker-v2-m3); tom = av
RERANKER_URL = os.environ.get("ROBIN_RERANKER_URL", "http://127.0.0.1:8799")
# 10 kandidater (rerankern på GPU, ~10 ms): mätt R@1 0,724 och R@5 0,890 mot topp 30:s 0,721 / 0,896 (dense 0,648 / 0,851)
RERANK_N = int(os.environ.get("ROBIN_RERANK_N", "10"))

OWNER = os.environ.get("ROBIN_OWNER", "robin")  # den som har ägarrättigheter

# Hur mycket modellen får "tänka" före svaret. Qwen 27B klarar verktygen med "none" (snabbast). Qwen 9B anropar
# inga verktyg alls med "none" men gör det rätt med "low" (ca 0,7 s), uppmätt 2026-11-30.
REASONING = os.environ.get("ROBIN_REASONING", "low")            # när något ska göras (verktyg)
REASONING_TALK = os.environ.get("ROBIN_REASONING_TALK", "none")  # vanligt prat: första ordet 0,1 s i stället för 0,7-2 s

# Samtalet: lite högre temperatur för mer fantasi och variation, och straff för upprepade ord.
TEMPERATURE = float(os.environ.get("ROBIN_TEMPERATURE", "0.85"))
# faktafrågor (repliker som hämtar minnen, inte lek eller sagor): mätt i påhittstestet, 0,85 -> 0,5 gav rätt svar
# 16 -> 19 av 22, påhittade detaljer 4 -> 2 av 24, rättade felaktiga premisser 10 -> 12 av 14
# 0,5 -> 0,3 (andra mätningen): vid 0,5 blandades födelsedagar ihop med helgdagarna ("fyller på julafton")
TEMPERATURE_FAKTA = float(os.environ.get("ROBIN_TEMPERATURE_FAKTA", "0.3"))
REPEAT_PENALTY = float(os.environ.get("ROBIN_REPEAT_PENALTY", "1.12"))

# Sömnen (somn.py) kör på natten när grafikkortet är ledigt och får använda en större modell (t.ex. Qwen 27B).
SOMN_MODEL = os.environ.get("ROBIN_SOMN_MODEL", "") or None   # tom = samma som CHAT_MODEL

MEMORY_TOP_K = 5
MEMORY_MIN_SCORE = 0.45  # cosinuslikhet med bge-m3; under detta räknas minnet som irrelevant
# Fast budget för <bakgrund> i tecken (~4 tecken per token): över den stryks de minst viktiga delarna och minnena
# kortas (twin._budget). Ungefär 1 500 token; skillen senior utvecklare ensam är ~850.
BAKGRUND_TECKEN = int(os.environ.get("ROBIN_BAKGRUND_TECKEN", "6000"))
HISTORY_TURNS = 12  # så många tidigare repliker skickas med till modellen
