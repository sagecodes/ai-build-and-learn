# Flyte reports on my phone

*November 2026*

I wanted to check on a training run from my phone. The Spark is on my tailnet, the Flyte UI is a web page, so this should take thirty seconds. It took an evening, and the fix ended up being about 100 lines of Python. Here's what happened, partly because each wrong turn taught me something about how Flyte reports actually get to your browser.

**TL;DR:** run [`phone_proxy.py`](phone_proxy.py) on the Spark, then open `http://<spark-name>:8090/v2` on the phone. Pinch-zoom out to see the Report tab.

## Step 1: the UI loads, the report doesn't

The devbox publishes its ports on every interface, so `http://<spark-ip>:30080` opened the UI on the phone straight away. Runs, actions, logs: fine.

Two problems. First, there's no Report tab on a narrow screen. Pinch-zooming out until the desktop layout kicks in brings it back, which I found before any of the clever stuff. Second, once the tab was visible, the report itself never loaded.

## Step 2: maybe a newer devbox fixes it?

The devbox image was three months old and a newer `gpu-latest` was out, so I upgraded. That turned into its own lesson:

- `flyte stop devbox` doesn't stop anything; it's `docker pause`. `flyte start` just un-pauses the same container on the same old image.
- Using a new image means re-creating the container. Run history, built images and every report live in a named volume and carried over. Secrets and the 108 GB staged model cache live in anonymous volumes and would have been lost. I moved the cache into the named volume first (a rename on the same disk, so instant) and moved it back afterwards. `HF_TOKEN` had to be re-entered.

The new UI looked the same, report problem included. Worth doing anyway, and the steps are now in the [main guide](../README.md#upgrading-the-devbox-image).

## Step 3: where does a report actually come from?

On my laptop, reports have always needed port **30002** forwarded, and I'd never asked why. The UI calls one API, `DataProxyService/CreateDownloadLink`, and gets back:

```
http://localhost:30002/flyte-data/0v/rlhf/development/<run>/a0/1/report.html
    ?X-Amz-Algorithm=AWS4-HMAC-SHA256 ... &X-Amz-SignedHeaders=host&X-Amz-Signature=...
```

That's a presigned S3 link into rustfs, the devbox's object store, and the report loads in an iframe straight from it. On a laptop with 30002 forwarded, `localhost:30002` leads back to the Spark. **On a phone, `localhost` is the phone.**

The obvious fix is to swap `localhost` for the Spark's address. I tested that with curl:

| request | result |
|---|---|
| link as issued, `Host: localhost:30002` | **200** |
| `localhost` swapped for the Spark's IP | **403** |
| swapped link, but sending `Host: localhost:30002` | **200** |

`X-Amz-SignedHeaders=host` means the signature covers the hostname. Change it and rustfs rejects the request. But rustfs only checks the `Host` *header*, not which address the request actually came in on.

The devbox has no setting for the signing host (an earlier attempt to edit the config showed it gets reverted within seconds), so I couldn't fix it at the source. Instead I fix it in transit.

## Step 4: two relays

`phone_proxy.py` runs on the Spark and listens only on the Tailscale address:

```
phone ──► :8090 ──► localhost:30080  Flyte UI, with "localhost:30002" rewritten
                                     to "spark-85d8:8002" in every response
phone ──► :8002 ──► localhost:30002  rustfs, with Host reset to localhost:30002
```

The phone gets a report link pointing at the Spark, follows it to the second relay, and the relay presents the hostname the signature expects. The devbox is untouched, so my laptop's `localhost:30080` setup works exactly as before.

## Step 5: three bugs on the way

**Gzip.** The first version rewrote nothing. aiohttp's client asks for gzip by default, so the relay was searching compressed bytes for a plain-text string. Fix: send `Accept-Encoding: identity` upstream.

**Length matters.** Live views in the UI (the action list, action details) are connect-protocol server streams, where each message is length-prefixed. Rewrite `localhost:30002` to something longer and every following message is mis-framed. So the replacement must be exactly 15 characters: `spark-85d8:8002` is. MagicDNS short names work from the phone, and the 4-digit port makes the length fit. The script refuses to start if your hostname and port don't add up to 15, and tells you which port length to use.

**Stalled streams.** After that, the UI loaded but the action list stayed empty. The access log showed `WatchActions` never finishing. My rewrite held back the last 14 bytes of every chunk, in case a match was split across two chunks. Fine for a normal response, fatal for a stream: the end of each message sat in the relay waiting for a next chunk that only comes when the run changes. Fix: only hold back a tail that could actually be the start of `localhost:30002`, which is almost never.

Then the action list streamed in, and the report opened on the phone.

## Run it

```bash
uv run phone_proxy.py --bind $(tailscale ip -4) --host <spark-magicdns-name>
# open http://<spark-magicdns-name>:8090/v2 on the phone
```

To keep it running across reboots, install [`flyte-phone-proxy.service`](flyte-phone-proxy.service) as a systemd user unit (instructions at the top of the file).

Limits:

- It only listens on the tailnet address, with no auth of its own, same as the devbox ports.
- The phone must resolve the short MagicDNS name. Tailscale does that by default; if reports stay blank, check that first.
- If a future Flyte UI starts compressing streams end to end, or changes the report URL, the rewrite will need another look. `-v` logs every request, which is how all three bugs above were found.
