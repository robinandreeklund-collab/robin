"""Handskrivna svåra frågor till testsetet. Facit anges som textmönster (regex) som pekar ut rätt minnen; skriptet
slår upp id:n bland gällande minnen och skriver brain/data/minnessok/handskrivna.json. Frågor vars mönster inte träffar
något skrivs ut som varning (då är frågan eller mönstret fel)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from robin_brain import config, db

F = [  # (fråga, mönster för facit, typ)
    ("När fyller Ellie år?", r"Ellie fyller år den 25 oktober|Ellie fyller 9 år", "datum"),
    ("Hur gammal blir Tula nästa gång?", r"Tula fyller år den 3 juni|Tula fyllde 2 år", "datum"),
    ("Vad heter Penelopes hund?", r"hunden Coco", "namn"),
    ("Var bor Teresa nu för tiden?", r"Teresa bor i Frankrike", "plats"),
    ("Vem är Jojjen?", r"Jojjen", "smeknamn"),
    ("Vad tycker jag är jobbigast med att vara pappa?", r"jobbigast när barnen gnäller|jobbigt när barnen skriker", "inre"),
    ("Vilken tid brukar jag gå och lägga mig?", r"lägger sig oftast mellan halv elva", "vana"),
    ("Hur gick det i Paris när jag sprang?", r"Paris maraton", "händelse"),
    ("Vad gör mamma på jobbet?", r"förste socialsekreterare", "jobb"),
    ("Vad gillar Tula att äta?", r"Tula gillar kvarg", "preferens"),
    ("Vilka är Eltons bästa kompisar?", r"Eltons närmaste kompisar", "relation"),
    ("Vad gjorde vi på Zanzibar?", r"Zanzibar", "händelse"),
    ("Vad heter vår katt?", r"katt som heter Nellie", "namn"),
    ("Vem är barnens moster som bor nära?", r"moster Elin|Elin är barnens moster|barnen kallar moster", "relation"),
    ("Vad jobbar jag med på dagarna?", r"ekonomichef i sin mamma Petras|Robin är ekonomichef", "jobb"),
    ("Vad är Crewlo för något?", r"Crewlo \(crewlo\.ai", "jobb"),
    ("Hur skämtar jag oftast?", r"humor är torr och lakonisk|humor och självironi", "stil"),
    ("Vad säger jag när ett barn har somnat?", r"Najs", "fras"),
    ("Vem skrattar mest åt mina skämt?", r"oftast skrattar åt Robins skämt", "relation"),
    ("Var träffade jag Evelina?", r"Fågelvik", "historia"),
    ("När gifte vi oss?", r"gifte sig den 21 maj 2016|bröllopsdag", "datum"),
    ("Vad heter mina systrar?", r"tre systrar: Teresa, Penelope och Pernilla", "familj"),
    ("Vad ska Ellie inte vara med på i mobilen?", r"TikTok", "regel"),
    ("Vad blir jag gladast av?", r"gladast av kärlek|gladast är att vara nära", "inre"),
    ("Hur bestämmer jag mig när jag tvekar?", r"två av tre frågor|reflex är att säga nej", "beslut"),
    ("Vad gör jag när jag blir stressad?", r"stressad ventilerar han|ventil", "inre"),
    ("Vilka resor har vi gjort?", r"resor i korthet", "händelse"),
    ("Vad önskar sig Elton?", r"Elton önskar sig en ödla", "preferens"),
    ("Vad var Kupatana?", r"Kupatana", "historia"),
    ("Hur pratar jag när jag pratar i stället för skriver?", r"pratar blir han mycket mer utförlig|upprepar ofta frågan", "stil"),
    ("Vad gillar Evelina att baka?", r"Evelina gillar att baka", "preferens"),
    ("När är jag ledig över jul?", r"15 december", "datum"),
    ("Vilken skola går Elton och Ellie på?", r"Estrid Ericsonskolan", "plats"),
    ("Vad heter Pernillas smeknamn?", r"Nillan", "smeknamn"),
    ("Hur gammal är jag?", r"Robin och Rasmus fyller år den 4 januari", "datum"),
    ("Var växte jag upp?", r"Gate|växte upp i ett litet samhälle", "historia"),
    ("Vilken simgrupp går Elton i?", r"gul grupp", "detalj"),
    ("Vem är Tobias?", r"Tobias", "relation"),
    ("Vad tycker jag om AI som gissar?", r"AI ska vara transparent", "åsikt"),
    ("Varför tycker Elton att tvillingen är läskig?", r"läskigt när tvillingen", "händelse"),
]

F2 = [  # (fråga, mönster, typ, vem som frågar)
    ("Pappa, vad gillar mamma att dricka på kvällen?", r"varm choklad|röda viner", "preferens", "ellie"),
    ("Vad jobbar farmor med?", r"Petras vårdverksamhet|Petra André är|driver vårdverksamheten", "jobb", "elton"),
    ("Har mormor en stuga?", r"Carina \(mormor\) och Håkan har en stuga|stuga", "plats", "ellie"),
    ("Vem är morfar gift med?", r"Susanne", "relation", "ellie"),
    ("Varför vaknar Tula på nätterna?", r"Tula vaknar ofta på natten", "vana", "robin"),
    ("Vad heter Ellies kompisar?", r"Ellies kompisar", "relation", "evelina"),
    ("Vilken sport håller Ellie på med?", r"handboll", "fritid", "robin"),
    ("Vad gjorde vi på Liseberg?", r"Liseberg", "händelse", "elton"),
    ("Var bor moster Kajsa?", r"Kajsa bor i Göteborg|Kajsa i Göteborg", "plats", "ellie"),
    ("Vad gillar Elton för mat?", r"Elton tycker om hamburgare|steak on a stick|fattiga riddare", "preferens", "robin"),
    ("Hur mycket tränar du egentligen?", r"springer gärna när Elton|långpass på 25|springer för att få egen tid", "vana", "evelina"),
    ("Vad tycker du om skärmar för barn?", r"skärm", "åsikt", "ellie"),
    ("Får jag sova över hos Sara?", r"Sara", "relation", "ellie"),
    ("När kommer Teresa hem till Sverige?", r"oktober", "datum", "robin"),
    ("Vilken bil drömmer du om?", r"klassiska bilar|Ford", "preferens", "elton"),
    ("Vad heter farbror Rasmus stad?", r"Lamarche", "plats", "elton"),
    ("Vad hände med pappas fot efter loppet?", r"blåsor|ont i vänster fot", "händelse", "evelina"),
    ("Vem lagar mest mat hemma?", r"matsedel|middagar som en matsedel|chili con carne", "vana", "ellie"),
    ("Vad är Ekonomilabbet?", r"Ekonomilabbet", "jobb", "robin"),
    ("Hur gammal är Penelope?", r"Penelope fyllde 50", "datum", "robin"),
    ("Vad är det roligaste du vet?", r"gladast|mest spännande", "inre", "elton"),
    ("Brukar du säga förlåt?", r"förlåt", "stil", "evelina"),
    ("Vad gör du när du är arg?", r"stressad ventilerar|irriterad på saker som strular|alltid något", "inre", "ellie"),
    ("När är du som piggast på dagen?", r"mest aktiva timme|gladast i mobilen", "vana", "robin"),
    ("Varför somnar du när du lägger oss?", r"svårt att hålla sig vaken", "vana", "ellie"),
    ("Vilken serie kollar ni på, du och mamma?", r"Young Sheldon|Stuart Fails", "preferens", "elton"),
    ("Vad heter katten som springer runt på natten?", r"Nellie", "namn", "tula"),
    ("Vad önskade sig Ellie i rummet?", r"elf-gröna|elf-grön", "preferens", "robin"),
    ("Vem hjälper dig med Ekonomilabbet?", r"Pernilla testar|Pernilla är ekonomilärare", "relation", "robin"),
    ("Vad tycker mamma om att du köper prylar?", r"köper för många nya prylar", "relation", "robin"),
    ("Vart reste vi i november?", r"Fuerteventura|Gran Tarajal|Spanien", "händelse", "ellie"),
    ("Hur gick det på provet i maj?", r"alla rätt", "händelse", "elton"),
    ("Vilka djur har Penelope?", r"Coco|höns", "djur", "robin"),
    ("Vad heter din tvillingbror?", r"tvillingbror som heter Rasmus|Rasmus är Robins tvillingbror", "familj", "tula"),
    ("Vad gjorde du innan du fick barn?", r"innan Elton föddes|innan han fick barn|tv-spel", "historia", "evelina"),
    ("Vem är Axel?", r"Axel", "relation", "robin"),
    ("Vad heter mina kusiner?", r"Amaya|Nourah|Max och Theo", "familj", "ellie"),
    ("Vad tycker du om pengar?", r"Pengar i sig", "åsikt", "evelina"),
    ("Var badar vi på sommaren?", r"Hökensås|snorkl|Kroatien", "plats", "elton"),
    ("När lägger sig Tula?", r"Tula blir tokig av hunger|Tula sover ofta i föräldrarnas säng|halv sex", "vana", "robin"),
]

con = db.connect()
rows = con.execute("SELECT id, text FROM minnen WHERE giltig_till IS NULL").fetchall()
ut = []
for fraga, mon, typ, *vem in F + F2:
    rx = re.compile(mon, re.I)
    facit = [r["id"] for r in rows if rx.search(r["text"])]
    if not facit:
        print("VARNING inget facit:", fraga, mon)
        continue
    ut.append({"fraga": fraga, "facit": facit, "typ": typ, "tema": "", "lager": "", "vem": (vem or ["robin"])[0]})
(config.DATA / "minnessok").mkdir(parents=True, exist_ok=True)
(config.DATA / "minnessok" / "handskrivna.json").write_text(json.dumps(ut, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(ut), "handskrivna frågor; facit per fråga:", [len(u["facit"]) for u in ut])
