"""Snabbare anslutningar mellan tvillingens tjänster på samma dator (Windows).

Med en tidsgräns ansluter Python icke-blockerande och väntar sedan i select(), och på Windows vaknar den först vid nästa
klocktick: varje nytt anrop till 127.0.0.1 kostade 14-16 ms (mätt 2026-12-10, alla tjänster: taltolken, rösten, minnet).
Här frågas anslutningen i stället utan väntan, upp till 20 ms (en lokal anslutning tar ~0,15 ms), och först därefter
väntar den som förut med tidsgränsen kvar. "localhost" går direkt till 127.0.0.1: IPv6 (::1) provades först och kostade 2 s.
Andra adresser rörs inte. installera() en gång per process."""
import os
import select
import socket
import time

_ORIG = socket.create_connection
_LOKAL = ("127.0.0.1", "localhost")
_FRAGA_S = 0.02


def _ansluta(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None, **kw):
    host, port = address[0], address[1]
    if host not in _LOKAL or source_address or kw:
        return _ORIG(address, timeout, source_address, **kw)
    if timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
        timeout = socket.getdefaulttimeout()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.setblocking(False)
        t0 = time.perf_counter()
        fel = s.connect_ex(("127.0.0.1", port))
        if fel not in (0, 10035, 115, 36):  # klart, WSAEWOULDBLOCK, EINPROGRESS (Linux, macOS)
            raise OSError(fel, f"anslutning till 127.0.0.1:{port} misslyckades")
        if fel:
            while True:
                _, w, x = select.select([], [s], [s], 0)
                if w or x:
                    break
                kvar = None if timeout is None else timeout - (time.perf_counter() - t0)
                if kvar is not None and kvar <= 0:
                    raise TimeoutError(f"anslutning till 127.0.0.1:{port}: tidsgränsen")
                if time.perf_counter() - t0 > _FRAGA_S:  # något är långsamt: vänta som förut
                    _, w, x = select.select([], [s], [s], kvar)
                    if not (w or x):
                        raise TimeoutError(f"anslutning till 127.0.0.1:{port}: tidsgränsen")
                    break
            fel = s.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            if fel:
                raise ConnectionRefusedError(fel, f"anslutning till 127.0.0.1:{port} nekades")
        s.settimeout(timeout)
        return s
    except BaseException:
        s.close()
        raise


def installera():
    if os.environ.get("TWIN_LOKAL_SNABB", "1") == "1":  # 0: Pythons vanliga anslutning (för jämförelser)
        socket.create_connection = _ansluta
