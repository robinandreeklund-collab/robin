"""Prata med tvillingen från laptopen: kamera och mikrofon på laptopen, all beräkning på RTX 5090-datorn.

  python tvilling.py                    (5090-datorn på 192.168.50.170)
  python tvilling.py 192.168.50.170     (annan adress)
  python tvilling.py --vem ellie        (som ett av barnen)

Skriptet lyssnar på localhost:8790 och skickar all trafik vidare till 5090-datorn. Webbläsare tillåter bara
kamera och mikrofon på https eller localhost, så på det här sättet behövs inga certifikat. Inga paket behövs,
bara Python 3.8+. Stäng med Ctrl+C.
"""
import argparse
import asyncio
import webbrowser

PORT = 8790


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host", nargs="?", default="192.168.50.170", help="RTX 5090-datorns adress i nätverket")
    ap.add_argument("--vem", default="robin")
    args = ap.parse_args()

    async def handle(client_r, client_w):
        try:
            server_r, server_w = await asyncio.wait_for(asyncio.open_connection(args.host, PORT), timeout=5)
        except (OSError, asyncio.TimeoutError) as e:
            print(f"Når inte {args.host}:{PORT} ({e}). Kör servern där, och är porten öppen i brandväggen?")
            client_w.close()
            return
        await asyncio.gather(pipe(client_r, server_w), pipe(server_r, client_w))

    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(args.host, PORT), timeout=5)
        w.close()
        print(f"Kontakt med tvillingen på {args.host}:{PORT}.")
    except (OSError, asyncio.TimeoutError) as e:
        print(f"Varning: når inte {args.host}:{PORT} ännu ({e}).")
    server = await asyncio.start_server(handle, "127.0.0.1", PORT)
    url = f"http://localhost:{PORT}/" + ("" if args.vem == "robin" else f"?vem={args.vem}")
    print(f"Öppnar {url}  (tillåt kamera och mikrofon när webbläsaren frågar). Ctrl+C stänger.")
    webbrowser.open(url)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
