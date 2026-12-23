# Chapter 9: TinyAgent with eyes

**Run:** `flyte run pipeline.py ch09_multimodal`  ·  locally `python -m ch09_multimodal.vision`

## The idea

Following the chapter's order:

1. **Encoding modalities**: a photo cut into ViT patches, and what one image actually costs Qwen4 in prompt tokens at five sizes (measured by comparing the server's token counts with and without the image)
2. **Connecting modalities**: CLIP ViT-B/32 (on CPU) puts six photos and ten captions (six right ones, four near misses) in one space; the full similarity matrix
3. **TinyAgent**: the chapter 1 robot again, but after every move it gets a *picture* of the world and nothing else: no coordinates, no text map. Text eyes vs camera eyes on the same levels

Needs the vision-enabled vLLM server (`../../qwen4/serve/vllm_server.py`); the adapter deployments are text-only, and the chapter stops with a clear message if so.

## What the report shows

- the patch grid and the tokens-per-image curve
- the CLIP similarity heatmap with the narrowest call named
- text-vs-camera success heatmap, the picture the camera agent sees, and a replay of a camera run
