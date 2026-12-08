# S4 research: transcription CLI conventions (2026-12-08)

Sources read (raw files, main / master on 2026-12-08): whisper.cpp examples/cli/cli.cpp + examples/server/server.cpp,
llama.cpp tools/mtmd/mtmd-cli.cpp + tools/server (server.cpp, server-chat.cpp `convert_transcriptions_to_chatcmpl`),
openai-python types/audio, openai/whisper transcribe.py, QwenLM/Qwen3-ASR (qwen_asr inference/utils.py, demos),
mlx-audio stt/generate.py, mlx-qwen3-asr cli.py, llama-bench / llama-cli / hyperfine output conventions.

## Findings
- whisper-cli: positional files (several; `-` = stdin), output flags -otxt / -osrt / -ovtt / -oj / -ojf, `-of -` to
  stdout; `--prompt`, `-l auto`, `-nt`, `-pp` (progress on stderr), `-np` (only results); timings on stderr (human, no
  machine-readable stats); exit codes 1 args, 2 no input, 3 model, 10 inference, 11 some input failed.
- OpenAI transcriptions: response_format json | text | srt | vtt | verbose_json (`{language, duration, text,
  segments[{id, start, end, text, ...}], usage}`); `prompt`, `language`. whisper-server and llama-server follow it.
- llama.cpp mtmd-cli: `--audio f -p prompt`, the model's chat template; realtime models log "x realtime" + perf.
- qwen-asr: no CLI; `transcribe(audio, context, language=None, return_time_stamps)` -> {language, text, time_stamps};
  language as a full name ("English"); long audio split at the quietest 100 ms window within +-5 s (cap 1200 s).
- mlx-qwen3-asr: positional audio, `--context`, `--language` (None = auto), `-f txt|json|srt|vtt|tsv|all`,
  `--max-new-tokens`, `--streaming`, `--stream-chunk-sec 2.0`; transcript on stdout, progress on stderr, exit 1 if any
  file failed; JSON {text, language, finish_reason, truncated, segments?}.
- Benchmark CLIs: results on stdout, logs / human timings on stderr, machine stats to a chosen file or stream
  (llama-bench -o json, hyperfine --export-json).

## Adopted for lokinfer-transcribe (S4)
Positional inputs (`-` = stdin), `--model`, `--language auto|<name>` (default English, the reference's), `--context` /
`--context-file` (`--prompt` alias), `--format txt|json|verbose_json` (srt / vtt later: no timestamps yet), `--output`,
`--max-new-tokens`, `--max-pass-seconds`, `--device`, `--stats-json FILE|-` (TTFT / TPOT / stage stamps, RTFx),
`--timings` (human, stderr), `--progress`, `--quiet`; exit codes as lokinfer's other CLIs (0 ok, 1 runtime error, 2
invalid arguments, 130 interrupted), plus "some inputs failed" = 1 with every failure on stderr.
