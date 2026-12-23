# ZONOS3-Small

## Z1 — audio payloads are preserved, not executed

The `nvfp4` artifact converts the text-generation path of the unified
any-to-any backbone. The checkpoint's audio codec, refcomp, wave encoder and
autoencoder payloads are copied under `pinned/audio/` and counted in
`model.index.json` under `deferred`; they are not loaded by the text model and
no audio generation, ASR, TTS or refcomp path is claimed.

Evidence: `model.index.json` `deferred` block, the converter's deferred-copy
path, and the model report's scope statement. Closing this item requires an
audio execution design, its own kernels and gates; it is not a text-lifecycle
regression.
