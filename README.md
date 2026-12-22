# kvlimbo

[![tests](https://github.com/ali-naqvi8062/kvlimbo/actions/workflows/tests.yml/badge.svg)](https://github.com/ali-naqvi8062/kvlimbo/actions/workflows/tests.yml)

When an LLM agent stops to run a tool, the KV cache for its conversation just sits there.
It's idle, but rebuilding it later is expensive. The server can keep it on the GPU, move it
to host memory, or drop it and recompute it on the next turn. Which one makes sense depends
mostly on how long the tool takes.

kvlimbo reads traces of real coding agents and shows how long those waits are and how much
KV cache sits idle during them, sized for whatever model you want to serve. It doesn't need
a GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ali-naqvi8062/kvlimbo/main/docs/idle-kv-dark.png">
  <img alt="Column chart of tool waits grouped by length. 89% of waits last under 10 seconds but hold 7% of the idle KV cache. The 3.5% that last over a minute hold 78%." src="https://raw.githubusercontent.com/ali-naqvi8062/kvlimbo/main/docs/idle-kv-light.png">
</picture>

Most tools return almost instantly and barely matter. A small number of slow ones account for
most of the idle memory.

## Install

Python 3.10 or newer.

```
pip install "kvlimbo[plot]"
```

Leave out `[plot]` if you don't need charts. There are no other dependencies.

## Usage

### KV cache size of a model

```
$ kvlimbo kv-size Qwen/Qwen3-8B
Qwen/Qwen3-8B
  layers=36 kv_heads=8 head_dim=128 dtype=bfloat16
  per token: 144.0 KiB
      8,192 tokens: 1.1 GiB
     32,768 tokens: 4.5 GiB
    131,072 tokens: 18.0 GiB
```

The model can be a Hugging Face repo id, a local model directory or a `config.json`. Set
`HF_TOKEN` for gated models.

### Idle KV cache in a trace

Get the [TraceLab](https://github.com/uw-syfi/TraceLab) dataset (54 MB), which has about 4,300
Claude Code and Codex sessions:

```
curl -LO https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
```

Then:

```
$ kvlimbo analyze syfi_coding_trace.jsonl.gz --top 5 --model Qwen/Qwen3-8B --plot idle.png
4,259 sessions, 345,162 steps

waiting for                 count      p50      p90      p99      total
next user message          35,589     117s    24.5m    14.7h  30,380.9h
tool running              304,449    0.20s      10s     3.0m   1,033.2h
tool asking the user          865      78s     9.7m     3.1h     211.2h

tool                        count      p50      p90      p99      total
Bash                       57,285    0.32s      30s     7.0m     509.7h
write_stdin                53,627    5.01s      48s     5.0m     294.2h
exec_command              102,075    0.34s    1.48s      30s      66.6h
Agent                         585      65s     4.5m    25.2m      37.5h
Edit                       15,703    0.09s    1.86s      74s      28.2h

KV cache idle while tools run: Qwen/Qwen3-8B, bfloat16, context capped at 40,960 tokens
wait                        count  % waits   GiB-hours   % idle
0s to 1s                  195,701    64.3%        45.0     0.8%
1s to 10s                  75,846    24.9%       349.8     6.3%
10s to 1m                  22,262     7.3%       841.1    15.2%
1m to 5m                    8,777     2.9%     1,529.6    27.7%
5m to 1h                    1,816     0.6%     1,420.7    25.7%
over 1h                        47     0.0%     1,340.0    24.2%
total                     304,449              5,526.2
the top 1% of sessions account for 55%
saved idle.png
```

It takes about 30 seconds. `kvlimbo analyze --help` lists the rest of the options.

## How it's measured

- A wait runs from the model's last output to the moment the next call has all its input. With
  parallel tool calls that's when the slowest one returns.
- Idle KV is the size of the session's context times the length of the wait. This assumes the
  cache stays in memory the whole time, so it's what a server would hold if it never evicted.
- Contexts are capped at the target model's limit, since the traces come from models with
  longer ones.
- Tools that ask the user something (`AskUserQuestion`, `ExitPlanMode`, `request_user_input`)
  are counted separately from tools that do work.
- Resumed and forked sessions contain copies of the original session's calls. Those are
  dropped, otherwise the longest waits get counted several times.

## Limitations

- TraceLab is the only trace format supported so far.
- Models that don't cache their full context the usual way aren't supported yet. That covers
  DeepSeek-style MLA, sliding windows (gpt-oss, Mistral 7B v0.1) and linear attention.
- Token counts come from the original models' tokenizers, not the target model's.
- A shell command that waited for permission looks the same as one that was slow.
- A few heavy sessions dominate. Without the top 1% of them, waits over a minute hold 64% of
  the idle KV cache instead of 78% (Llama 3.1 8B).
- The sessions come from one research group, so other teams' numbers will differ.

## Next

Measuring what keeping, offloading and recomputing cost on real GPUs, both NVIDIA and AMD, to
find the wait length where each one wins.

## Credits

The trace data is from [TraceLab](https://github.com/uw-syfi/TraceLab) by the UW SyFI lab,
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The numbers and chart
here are derived from it.

kvlimbo is licensed under Apache 2.0.
