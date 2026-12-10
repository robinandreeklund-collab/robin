# Våra ändringar i TensorFold

Hjärnan körs i [TensorFold](https://github.com/ashhart/TensorFold) (Apache 2.0) **1.4.2**, byggd för Windows utanför repot i
`%LOCALAPPDATA%\Tvillingen\fitq\inst-1.4.2`. `tvillingen.patch` är alla våra egna ändringar (cirka 800 rader) och läggs direkt
på taggen `v1.4.2`. Morrowmakes patchar behövs inte längre: FITQ-läsaren och FITQ-kärnorna finns i TensorFold.

```powershell
git apply --whitespace=nowarn tvillingen.patch
```

Bygget: Zig 0.17.0, CUDA 13.5 och MSVC 2022 Build Tools,
`zig build native native-dll -Dsm=120 -Doptimize=fast -Dstrip=true`.

| Ändring | Varför |
|---|---|
| FITQ för täta Qwen 3.5 (9B), MTP och ordtabellen i vanligt RAM | 9B-hjärnan i 5,0 bpw, 3 GB mindre grafikminne än Q8_0 |
| Egen FITQ-avkodare för 1–8 rader | cirka 20 % högre ordtakt (195 -> 236 token/s) |
| Den roterade indatan återanvänds mellan lager som delar den | cirka 4 % högre ordtakt |
| Bilder på CUDA | hjärnan ser kamerabilden |
| `TF_CUT_TEXT`, `TF_CUT_REPLY`, `TF_CUT_MIN` | promptcachen sparas där tvillingens prompt faktiskt delar sig |
| `/v1/hold` | hjärnan vilar medan rösten räknar fram sitt första ljud |
| Bruten anslutning märks efter 5 ms i stället för 50 | ett svar som kastas släpper grafikkortet direkt |
| `tensorfold.dll` | hjärnan kan köras i röstens process (`-Hjarna fitqdll`) |

## 1.4.2 mot 1.3.10 (2026-12-10, RTX 5090)

Samma modell och inställningar som tvillingen, motorerna körda växelvis:

| | 1.3.10 | 1.4.2 |
|---|---:|---:|
| Första ordet, tvillingens frågor | 164–176 ms | 168–172 ms |
| Ordtakt, tvillingens frågor | 228–233 token/s | 230–235 token/s |
| Samma svar med temperatur 0 | – | 30 av 30 |

Farten är alltså densamma. Bytet gjordes för att lättare kunna ta in TensorFolds kommande ändringar. Överlappade kärnstarter
(PDL) från den gamla patchen gav 9B-hjärnan inget mätbart och är borttagna.

## Tillbaka till den förra motorn

`$env:TWIN_FITQ_INST = 'inst'` före `start_tvillingen.ps1` startar 1.3.10, som ligger kvar i `fitq\inst`.
`tvillingen-1.3.10.patch` hör till den (TensorFold `2866350d` + Morrowmakes `0001-fitq-qwen4-cuda` och
`0002-qwen4-sampler-and-gdn-optimizations`). Den gamla 35B-hjärnan i FITQ går bara att köra där.

## Nya versioner

`python brain/tensorfold/bevaka.py` visar om TensorFold har släppt något nytt, om våra ändringar går att flytta dit utan krockar
och vilka nyheter som rör vår hjärna. Skriptet läser bara. Det behöver klonen `fitq\tf142` med grenen `tvillingen/1.4.2`.
Efter en flytt: bygg till en ny mapp, jämför svar och fart mot motorn som kör, kopiera mappen till den riktiga
`%LOCALAPPDATA%` från Robins terminal, och byt sedan `inst-1.4.2` i `brain/hjarnan.ps1` och `twin/gpu/fitq_hjarna.py`.
