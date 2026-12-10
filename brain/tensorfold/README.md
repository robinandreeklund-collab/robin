# Våra ändringar i TensorFold

Hjärnan körs i [TensorFold](https://github.com/ashhart/TensorFold) (Apache 2.0), byggd för Windows utanför repot i
`%LOCALAPPDATA%\Tvillingen\fitq`. `tvillingen.patch` är alla våra egna ändringar. Den läggs ovanpå TensorFold `2866350d`
(1.3.10) och FITQ-patcharna från Morrowmake, `0001-fitq-qwen4-cuda` och `0002-qwen4-sampler-and-gdn-optimizations`.

```powershell
git apply --whitespace=nowarn tvillingen.patch
```

Bygget: Zig 0.17.0, CUDA 13.5 och MSVC 2022 Build Tools, `zig build native -Dsm=120 -Doptimize=fast`.

| Ändring | Varför |
|---|---|
| FITQ för täta Qwen 3.5 (9B), MTP och ordtabellen i vanligt RAM | 9B-hjärnan i 5,0 bpw, 3 GB mindre grafikminne än Q8_0 |
| Bilder på CUDA | hjärnan ser kamerabilden |
| `TF_CUT_TEXT`, `TF_CUT_REPLY`, `TF_CUT_MIN` | promptcachen sparas där tvillingens prompt faktiskt delar sig |
| `/v1/hold` | hjärnan vilar medan rösten räknar fram sitt första ljud |
| Bruten anslutning märks efter 5 ms i stället för 50 | ett svar som kastas släpper grafikkortet direkt |
| `tensorfold.dll` | hjärnan kan köras i röstens process (`-Hjarna fitqdll`) |
