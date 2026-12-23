# /// script
# requires-python = ">=3.11"
# dependencies = ["aiohttp>=3.9"]
# ///
"""Open the Flyte devbox UI, reports included, from a phone on your tailnet.

The devbox signs every report link for http://localhost:30002. On a laptop a
port forward makes that work; on a phone "localhost" is the phone. This runs two
small relays on the Spark's Tailscale address:

  UI_PORT  -> Flyte UI (localhost:30080). Rewrites localhost:30002 in every response
              to <host>:<s3-port>. The replacement is the SAME LENGTH, because the
              live views are length-prefixed connect streams and a longer string
              would corrupt the framing.
  S3_PORT  -> rustfs (localhost:30002) with Host forced back to localhost:30002, so
              the presigned SigV4 signature (SignedHeaders=host) still matches.

Nothing on the devbox changes; localhost:30080 keeps working everywhere else.

    uv run phone_proxy.py --bind 100.121.165.36 --host spark-85d8
"""
import argparse
import asyncio
import logging

from aiohttp import ClientSession, ClientTimeout, web

OLD = b"localhost:30002"
HOP = {"transfer-encoding", "connection", "keep-alive", "content-encoding", "content-length", "host", "accept-encoding"}


def make_handler(upstream: str, host_header: str | None, old: bytes, new: bytes | None):
    async def handler(req: web.Request) -> web.StreamResponse:
        headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
        # rewriting needs plain bytes; aiohttp would otherwise ask for gzip
        headers["Accept-Encoding"] = "identity"
        if host_header:
            headers["Host"] = host_header
        body = await req.read()
        sess: ClientSession = req.app["sess"]
        async with sess.request(req.method, upstream + req.rel_url.raw_path_qs, headers=headers,
                                data=body or None, allow_redirects=False) as up:
            out = {k: v for k, v in up.headers.items() if k.lower() not in HOP}
            if new:
                for k in out:
                    if k.lower() == "location":
                        out[k] = out[k].replace(old.decode(), new.decode())
            resp = web.StreamResponse(status=up.status, headers=out)
            await resp.prepare(req)
            tail = b""
            async for chunk in up.content.iter_any():
                if not new:
                    await resp.write(chunk)
                    continue
                # hold back only a suffix that could start a match split across chunks;
                # holding a fixed tail stalls streamed RPCs (the action list) mid-message
                buf = (tail + chunk).replace(old, new)
                keep = next((n for n in range(len(old) - 1, 0, -1) if buf.endswith(old[:n])), 0)
                tail, buf = (buf[-keep:], buf[:-keep]) if keep else (b"", buf)
                await resp.write(buf)
            if tail:
                await resp.write(tail)
            await resp.write_eof()
            return resp
    return handler


async def serve(args):
    new = f"{args.host}:{args.s3_port}".encode()
    if len(new) != len(OLD):
        need = len(OLD) - len(args.host) - 1
        raise SystemExit(f"'{new.decode()}' must be {len(OLD)} chars like '{OLD.decode()}'; "
                         f"use a {need}-digit --s3-port for host '{args.host}'")
    sess = ClientSession(timeout=ClientTimeout(total=None), auto_decompress=False)
    relays = ((args.ui_port, args.ui_upstream, None, new),
              (args.s3_port, args.s3_upstream, OLD.decode(), None))
    for port, upstream, host, rewrite in relays:
        app = web.Application(client_max_size=1 << 30)
        app["sess"] = sess
        app.router.add_route("*", "/{tail:.*}", make_handler(upstream, host, OLD, rewrite))
        runner = web.AppRunner(app, access_log=logging.getLogger("access") if args.verbose else None)
        await runner.setup()
        await web.TCPSite(runner, args.bind, port).start()
        print(f"listening {args.bind}:{port} -> {upstream}", flush=True)
    print(f"open http://{args.host}:{args.ui_port}/v2 on your phone", flush=True)
    await asyncio.Event().wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bind", required=True, help="the Spark's Tailscale IP (`tailscale ip -4`)")
    ap.add_argument("--host", required=True, help="the Spark's MagicDNS short name, as the phone resolves it")
    ap.add_argument("--ui-port", type=int, default=8090)
    ap.add_argument("--s3-port", type=int, default=8002)
    ap.add_argument("--ui-upstream", default="http://localhost:30080")
    ap.add_argument("--s3-upstream", default="http://localhost:30002")
    ap.add_argument("-v", "--verbose", action="store_true", help="log every request")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
