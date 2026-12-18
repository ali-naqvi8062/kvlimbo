# kvlimbo

When an LLM agent stops to run a tool, the KV cache for its conversation just sits there.
It's idle, but rebuilding it later is expensive. The server can keep it on the GPU, move it
to host memory, or throw it away and recompute it on the next turn.

kvlimbo is a tool for measuring that on real agent traffic: it replays coding-agent traces
against an OpenAI-compatible server (vLLM, SGLang, etc.) with the tool-call gaps intact.

Work in progress.
