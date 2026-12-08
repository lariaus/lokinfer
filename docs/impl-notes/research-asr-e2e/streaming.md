# Streaming / real-time speech-to-text for Qwen3-ASR-1.7B in lokinfer: research report

Date: 2026-12-08. Scope: a single-user local dictation app on the Mac GPU and iPhone GPU, running Qwen3-ASR-1.7B in f16.
Each claim carries a source tag [Sx]; the list is at the end. Items marked **(my estimate)** or **(inference)** are my own
reasoning, not a quote from a source. This report contains no MLX or llama.cpp code. It describes ideas only.

---

## 1. How Qwen3-ASR itself streams

### 1.1 Official API (qwen-asr package, vLLM backend only)

- Streaming is vLLM-only. It has no batching and no timestamps: "streaming inference is only available with the vLLM
  backend", and it "does not support batch inference or returning timestamps" [S1].
- The API lives in `qwen_asr/inference/qwen3_asr.py` [S2]:
  - `Qwen3ASRModel.init_streaming_state(context="", language=None, unfixed_chunk_num=2, unfixed_token_num=5, chunk_size_sec=2.0)`
    returns an `ASRStreamingState` dataclass. Its fields are `buffer`, `audio_accum`, `prompt_raw`, `chunk_id`,
    `_raw_decoded`, `text` and `language`.
  - `streaming_transcribe(pcm16k, state)` appends samples to `state.buffer`. For every full chunk it does the following:
    1. It appends the chunk to `audio_accum`. In the code's words, it will "re-feed *all* audio seen so far to the model
       (no padding)". The whole audio is re-encoded at every update, and nothing is cached across calls.
    2. It builds a prefix. If `chunk_id < unfixed_chunk_num`, the prefix is `""`. Otherwise it tokenizes `_raw_decoded`,
       drops the last `unfixed_token_num` tokens and detokenizes. If the cut lands in the middle of a UTF-8 character
       (U+FFFD appears), it drops one more token, in a loop.
    3. It sets `prompt = prompt_raw + prefix`, where `prompt_raw` is the chat template plus the generation prompt, plus
       `language X<asr_text>` if the language is forced. It then calls `vllm.generate` with greedy sampling
       (`temperature 0.0`) and `max_tokens = max_new_tokens`. The example uses 32 tokens, "set a small value for
       streaming" [S3].
    4. It sets `_raw_decoded = prefix + gen_text`, then runs `parse_asr_output` and stores the result in
       `state.text` / `state.language`.
  - `finish_streaming_transcribe(state)` flushes the tail shorter than one chunk with the same rollback, and that
    result is the final text.
- **Partial vs final:** the API has no separate notion of them. `state.text` is the whole current hypothesis. The
  prefix is forced (fed as prompt text), so everything except the last 5 tokens is effectively frozen once
  `chunk_id >= unfixed_chunk_num`. The last 5 tokens, plus anything new, are regenerated at every update. "Final" is
  simply the output of the `finish_` call.
- Defaults differ between the code paths:
  - Library function: 2 s chunks, 2 unfixed chunks, 5 tokens [S2].
  - Browser demo (`qwen_asr/cli/demo_streaming.py`): `--chunk-size-sec 1.0`, `--unfixed-chunk-num 4`,
    `--unfixed-token-num 5`, and `max_new_tokens=32` [S4].
  - Tech report evaluation: "a 2-second chunk size, a 5-token fallback, and keeping the last four chunks unfixed" [S5].
- Accuracy cost of the native streaming mode (2 s chunks) [S1][S5]:

  | Model | Offline avg WER | Streaming avg WER |
  |---|---|---|
  | Qwen3-ASR-1.7B | 2.69 | 3.33 |
  | Qwen3-ASR-0.6B | 3.48 | 4.40 |

  LibriSpeech-other goes from 3.38 to 4.51 for the 1.7B model.
- The native mode falls apart at short chunks. R2T2 measured the base Qwen3-ASR-1.7B at 160 ms chunks with U=1 at a
  21.01 % macro error, versus 5.15 % offline and 5.25 % at 2 s chunks with U=5 [S6]. The native loop needs chunks of
  roughly 1 s or more.
- R2T2 also counts the serial cost: the base model "regenerates five tokens at every update whether or not new speech
  has arrived, which at 160 ms amounts to 31.25 serial steps per second" [S6].
- **vLLM "realtime" for Qwen3-ASR** (`vllm/model_executor/models/qwen3_asr_realtime.py`) is something else again.
  `Qwen3ASRRealtimeBuffer` cuts the stream into non-overlapping 5 s segments (`segment_duration_s = 5.0`), and each
  segment is transcribed as an independent prompt [S7]. The generic vLLM streaming-input mechanism (PR #28973, the
  `/v1/realtime` endpoint) appends input chunks to an "anchor" request and "reuses all cached KV values". That suits
  causal models such as Voxtral Realtime [S8].

### 1.2 Encoder windowing: what can be cached exactly

These facts come from `modeling_qwen3_asr.py` `Qwen3ASRAudioEncoder.forward` and the HF `config.json` [S9][S10].

- **Front end:** a WhisperFeatureExtractor with 128 mel bins, hop 160 (100 frames/s) and n_fft 400 [S10].
- **Convolution stage:** the mel is split into chunks of `n_window*2 = 100` frames (1 s). Each chunk goes through three
  stride-2 conv2d layers independently, giving 13 tokens per second (`_get_feat_extract_output_lengths`: `... + (len//100)*13`).
  - Sinusoidal positional embeddings restart at 0 inside each 1 s chunk.
  - The report describes AuT as 8x downsampling to "a 12.5Hz token rate" [S5].
- **Attention:** `cu_seqlens` gives block-diagonal (bidirectional within a block) attention over windows of
  `13 * (n_window_infer // 100) = 13 * 8 = 104` tokens, which is 8 s of audio (`n_window_infer=800` in the released
  config). Tokens never attend across 8 s windows.
  - The report: "dynamic flash attention window size ranging from 1s to 8s" for unified streaming/offline [S5].
  - R2T2: "Once a window is complete, its outputs no longer depend on later audio and can be cached. Only the active
    window is re-encoded at each update" [S6].
- **Encoder size:** 24 layers, d_model 1024, about 300M parameters, with `output_dim` 2048 projected into the LLM [S5][S10].
- **Decoder (LLM):** 28 layers, hidden size 2048, 16 query heads and 8 KV heads, head_dim 128 [S10].
- **Exactness caveat (inference, supported by [S11]):** the Whisper extractor clamps
  `log_spec = max(log_spec, log_spec.max() - 8.0)` using the maximum over the whole input [S12]. Feature values of old
  audio can therefore change when a louder frame arrives later. The STFT also drops or pads the final frame.
  - Cached windows are bit-exact with offline only if the front end is made streaming-deterministic, for example a
    running max computed causally, or a fixed clamp floor. The alternative is to detect a change of max and rebuild.
  - DEVL does the latter: "if input normalization changes, completed blocks and their decoder state are rebuilt" [S11].

### 1.3 Prompt layout and its effect on KV reuse

- **Message layout:** a `system` message carrying the optional context string, then a `user` message holding the audio,
  then the assistant turn `language X<asr_text>` followed by the text [S2] (`_build_messages`, `_build_text_prompt`).
- **What can be reused:** the audio sits before the transcript. The KV for the system prompt, the context and the
  completed 8 s audio windows is an identical prefix across updates and can be reused.
- **What cannot:** everything after the active window must be re-prefilled at every update, because the transcript's
  positions shift and its tokens attend to the new audio. That is the active-window audio, the prompt tail and the
  transcript so far. R2T2 states this explicitly: committed text "tokens are fixed, but the audio preceding it has
  changed" [S6].

### 1.4 Third-party Qwen3-ASR streaming systems (most relevant prior art)

- **Confucius4-R2T2 (NetEase Youdao, arXiv 2611.06043) [S6]:** a post-trained Qwen3-ASR-1.7B with the encoder and
  projector frozen. It is trained on "Longest Stable Prefix" labels plus a learned `Wait` token, so it "never modifies
  its earlier output".
  - Inference fixes the encoder window at 8 s and caches completed windows. It keeps W=1 old window, so the context is
    bounded to 16 s, and rebuilds the KV once per eviction.
  - Each update re-prefills only the active window, the prompt tail and the retained text.
  - If the first predicted token is `Wait`, the update stops without any serial decoding.
  - With U>0, the previous revisable suffix is "treated as a speculative draft": the longest agreeing prefix is kept
    and the KV is truncated at the first disagreement.
  - Result: 5.76 % macro error at 160 ms with U=1, versus 5.15 % offline.
- **DEVL, "Decode Early, Verify Late" (arXiv 2611.20064) [S11]:** a training-free method evaluated on
  Qwen3-ASR-1.7B.
  - Audio is encoded in fixed blocks counted from the stream start, and each block is prefilled into the KV once.
  - At each checkpoint it copies the KV, prefills the uncached audio and the prompt suffix, "checks the previous draft",
    then decodes past the accepted prefix. The result is shown as the partial and kept as the next draft.
  - At turn end, a single forward pass verifies the latest draft against the full audio and resumes decoding from the
    first mismatch, with KV truncation. "Up to the first mismatch, the draft equals greedy decoding."
  - Finals match offline byte for byte on 95-100 % of turns (98 % for Qwen3-ASR).
  - WER: 1.77 / 4.65 versus offline 1.78 / 4.75 and official streaming 1.94 / 5.14.
  - Median time-to-final for a single stream drops from 115 ms to 24 ms with drafts on, on an A100.
  - The official baseline, as described there: "Every 2 s, it re-decodes all audio so far, with its earlier output as a
    fixed prefix."

---

## 2. Streaming approaches in other systems

| System | How incremental audio is processed | How recompute is bounded | Commit policy |
|---|---|---|---|
| **whisper_streaming** (ufal, LocalAgreement-n) [S13][S14] | Re-runs Whisper on a growing buffer every `--min-chunk-size` (1.0 s). The prompt is up to 200 chars of committed text that has scrolled out of the buffer. | Trims the buffer at completed segments or sentences once it exceeds 15 s (`buffer_trimming=("segment",15)`). No KV or encoder reuse. | `HypothesisBuffer.flush()` commits "the longest common prefix of 2 last inserts" (LA-2). A 1-5-gram dedupe handles the boundary. Reported latency is 3.3 s on long-form. LocalAgreement comes from Liu, Spanakis and Niehues 2020 [S15]. |
| **VAC wrapper** (same repo) [S13] | Silero VAD on 40 ms pieces. Speech start resets the online processor, and the end of speech (500 ms silence) forces `is_currently_final`. | ASR runs only on speech. | The end of an utterance finalizes everything. |
| **SimulStreaming / AlignAtt** (ufal) [S16][S17] | Re-encodes the buffer, up to `audio_max_len=30` s, every `segment_length=1.0` s. Emitted tokens are kept as decoder context (`self.tokens`). | Decodes only new tokens. The cross-attention KV is cleared per update. Old audio segments are dropped past 30 s. | AlignAtt stops decoding when the most-attended encoder frame of the new token is within `frame_threshold=4` frames of the audio end. The last word is truncated unless a CIF end-of-word model says it is complete. Emitted text is never revised. Claimed "~5-times faster" than whisper_streaming. |
| **WhisperLive** (Collabora) [S18] | Transcribes `frames_np[timestamp_offset:]` once at least 1 s is available. | The buffer is capped at 45 s, and 30 s are dropped when it exceeds that. `timestamp_offset` advances past completed segments. | All segments but the last are `completed`. The last is a pending partial. It is force-committed after `same_output_threshold=10` identical repeats or on silence (`no_speech_thresh=0.45`). |
| **whisper.cpp stream example** [S19] | Default `--step 3000 --length 10000 --keep 200`: every step it re-transcribes the last `length` ms, plus `keep` ms of overlap. | Fixed sliding window. `--step 0` switches to a VAD mode with a simple energy VAD (`-vth 0.6`). | In step mode a line is rewritten in place and a new line starts every `length/step - 1` steps. The VAD mode transcribes one block per detected silence. |
| **WhisperKit** (Argmax) [S20] | Masked encoder with block-diagonal 15 s blocks (d750). The c250 block-causal variant needed a KV cache. | "Silence caching": the encoder output for zero-padded blocks is precomputed. Encoder latency on the ANE falls from 612 ms to 218 ms with WER within 1 %. Stateful decoder KV: 8.4 ms to 4.6 ms per forward. | LocalAgreement gives two streams, confirmed and hypothesis. Hypothesis latency is about 0.45 s, confirmed about 1.7 s. Speculative decoding was dropped (only 1.25x). |
| **Moonshine v2** [S21] | Sliding-window "ergodic" encoder with no positional embeddings. Windows are (16,4) in the outer layers and (16,0) inside, so there is 80 ms of look-ahead. | The encoder cost per update is fixed. Provisional encoder states "are overwritten by finalized ones". | Response latency, measured from VAD end of speech on an M3: Tiny 50 ms, Medium 258 ms, versus Whisper large-v3 at 11.3 s. |
| **Kyutai STT** (delayed streams) [S22][S23] | Decoder-only model over time-aligned audio and text streams, with the text delayed (0.5 s for stt-1b-en_fr, 2.5 s for stt-2.6b-en). | Fully causal, so each frame is processed once. An H100 handles "400 streams in real-time". | Text tokens are emitted at a fixed delay with no revisions. The 1B model includes a semantic VAD. |
| **NVIDIA NeMo cache-aware FastConformer** [S24][S25] | Chunked encoder with limited look-ahead. Activations are cached and the model runs "autoregressively". | Caches give "close to zero duplications". About 6 s of left context ≈ unlimited. Multi-look-ahead training via `att_context_size=[[70,13],[70,6],[70,1],[70,0]]`. | Streaming output is identical to offline for these models (trained with limited right context). Uses CTC/RNN-T, so there is no rollback. |
| **Voxtral Mini 4B Realtime** (Mistral) [S26][S8] | Causal encoder and LLM, both with sliding-window attention, so streaming is "infinite". One text token per 80 ms. | Append-only KV (vLLM streaming input). | `transcription_delay_ms` is a multiple of 80 ms; the default 480 ms is the "sweet spot". FLEURS WER: 8.72 % at 480 ms, 6.73 % at 2.4 s, 5.90 % offline. |
| **Apple SpeechAnalyzer / SpeechTranscriber** (iOS/macOS 26) [S27][S28] | On-device model. | n/a | Volatile results (opt-in) are "less accurate guesses" that later results replace. A finalized result is delivered once per audio range: "the transcriber won't deliver any more results for this range of audio". The sample app shows volatile text dimmed and clears it on a final. `audioTimeRange` is sample-precise; community reports say it is on finals only. |
| **Deepgram** [S29] | Server API. | n/a | `interim_results` may change. `is_final` marks a finalized segment. `speech_final` fires on an endpointing pause (default 10 ms; 300-500 ms recommended for conversation). Advice: "Do not use `speech_final: true` alone to capture full transcripts." |
| **AssemblyAI Universal-Streaming** [S30] | Server API. | n/a | `Turn` messages, each of which "supersedes the previous one … do not append". A turn is complete when `end_of_turn` and `turn_is_formatted` are both true. Each word carries `word_is_final`. |

**The three families, in short**

1. **Re-decode the whole buffer and agree.** whisper_streaming, WhisperLive, whisper.cpp and the native Qwen3-ASR mode.
   Simple, but each update repeats all the work, and commits lag by one or two updates.
2. **Attention or alignment-gated emission with no revision.** SimulStreaming/AlignAtt, Kyutai, Voxtral Realtime,
   NeMo and R2T2. These need either a causal, streaming-trained model or a policy.
3. **Draft-and-verify.** DEVL and R2T2 with U>0. The previous hypothesis is a speculative draft, checked in one prefill
   pass. This gives the most compute reuse with offline-exact finals, and it is the best fit for an unmodified
   Qwen3-ASR [S6][S11]. SSBD applies the same idea to streaming translation: "verifies the draft efficiently in a
   single forward pass" and "resumes autoregressive decoding only from the first divergence" [S31].

---

## 3. VAD and endpointing

- **Silero VAD** [S32][S33]:
  - About 2 MB (JIT). One 30+ ms chunk takes under 1 ms on a single CPU thread. Supports 8/16 kHz, MIT license, ONNX
    and JIT formats, with C++, Rust, Go, Java and C# examples.
  - Window is 512 samples at 16 kHz (32 ms).
  - Defaults in `get_speech_timestamps` / `VADIterator`: `threshold=0.5`, `neg_threshold` = threshold - 0.15,
    `min_silence_duration_ms=100`, `speech_pad_ms=30`, `min_speech_duration_ms=250`.
  - Apple ports exist: CoreML exports of v6 with a 32 ms streaming model and a 256 ms "unified" model (input
    [1,1,4160] with LSTM state), and the FluidAudio `VadManager` in Swift [S34].
  - Caveat for lokinfer: these are external models and runtimes. Under the lokinfer "own code only" rule, a VAD would be
    re-implemented from the published weights (a small LSTM plus STFT-like conv), or replaced by an energy VAD (inference).
- **WebRTC VAD** [S35]: 10/20/30 ms frames, 8-48 kHz 16-bit PCM, aggressiveness 0-3. A classic GMM-based detector:
  cheap, but noticeably worse than Silero on noise (general knowledge, not from [S35]).
- **Energy VAD:** the whisper.cpp `vad_simple` (energy over the last 1000 ms against `vad_thold`, with an optional
  high-pass `freq_thold`) [S19].
- **How engines segment on silence:**
  - whisper_streaming VAC: 500 ms of silence ends the utterance and forces a final [S13].
  - WhisperLive: Whisper `no_speech_prob` above 0.45 plus "repeated output" finalization [S18].
  - Deepgram: `endpointing` in ms, with 300-500 ms recommended for natural pauses [S29].
  - AssemblyAI: model-based end-of-turn confidence [S30].
  - Google on-device: an end-of-query endpointer. Endpointer lag "accounts for roughly half or more" of user-perceived
    latency [S36].
- **Dictation-specific (inference):** dictation users pause mid-thought, so a long endpoint (500-800 ms) is safer for
  finalizing a segment. A short endpoint (150-300 ms) can be used to trigger a cheap "speculative final". Push-to-talk
  release is the strongest endpoint of all: on release, run the verify pass immediately (the DEVL "verify late" step).

---

## 4. Metrics: definitions used in the literature

| Metric | Definition | Source |
|---|---|---|
| First-token emission delay / first-partial latency | "time between the start of the user's speech and the first output produced by the system" | [S36] |
| Mean partial delay | "average time before each hypothesized word is first shown on the screen after the beginning of the utterance" | [S37] |
| User-perceived latency (UPL) / finalization latency | "time between when the user finishes speaking and the decision is made to close the microphone" = endpointer lag + decoder catch-up lag. End of speech is human-annotated, with 2 s of silence appended. EP50 / EP90 are the median and 90th percentile of endpointer latency. | [S36][S38] |
| Time-to-final (TTFS) | Time from turn end to the final transcript. Median and p99 are reported. | [S11] |
| Real-time latency (WhisperKit / Deepgram method) | Gap between the audio cursor and the transcript cursor, using ground-truth word timestamps (TIMIT), reported separately for hypothesis and confirmed text | [S20] |
| Emission lag | Audio time at which the output prefix containing a word first becomes *permanently* stable, minus that word's force-aligned end time. Only matched words count. Reported as mean, first and last. | [S6] |
| UPWR (Unstable Partial Word Ratio) | "ratio of total number of unstable words in a test corpus to the total number of words in the final hypotheses". Range [0, ∞); a prefix is stable "iff all future hypotheses contain the same prefix" | [S37] |
| UPSR (Unstable Partial Segment Ratio) | "ratio between the aggregated number of revised segments and the total number of utterances" | [S37] |
| Normalized Erasure (NE) | NE = (1/J) Σ_i (\|o_{i-1}\| − \|LCP(o_i, o_{i-1})\|), where J is the number of final tokens. It counts the suffix deleted per revision. | [S39] |
| Corrections count | Number of hypothesis-text revisions (Fireworks issued "an order of magnitude more corrections" than WhisperKit or Deepgram) | [S20] |
| Streamability | AUC of the normalized longest-stable-prefix length over the normalized time τ | [S6] |
| RTF / per-update deadline | RTF < 1 "requires that every update finishes before the next chunk arrives" | [S6] |
| Streaming WER vs offline WER | Same normalizer applied to the final text. Also "finals byte-identical to offline" (%) | [S1][S11] |

Two findings matter for what to tune:

- Google found that model FLOPs, RTF and chunk size "do not correlate strongly" with user-perceived latency. Token
  emission and endpointing dominate [S36].
- A longer partial emission interval (50 ms to 200 ms) improved UPWR by 71.6 % at a cost of 75 ms of partial delay
  [S37]. Stability and partial latency trade off directly.

---

## 5. Making incremental re-decoding cheap on a GPU

The ideas below are ordered by expected payoff for Qwen3-ASR-1.7B at batch 1.

1. **Encoder window caching (exact).** Encode only the active, partial 8 s window at each update: at most 104 tokens and
   about 62 GFLOP **(my estimate: 2 × 0.3e9 params × 104)**. Never re-encode completed windows [S6][S9].
   - The 1 s conv chunks are independent, so only the newest conv chunk needs the conv stack.
   - The mel front end must be made deterministic (see §1.2) to keep this exact.
2. **Decoder prefix KV cache (exact).** Keep the KV for the system prompt, the context and every completed audio window.
   Truncate the KV back to the end of the last completed window before each update [S6][S11].
   - With a paged or contiguous KV, truncation costs nothing. It only moves the length pointer.
   - DEVL instead copies the KV per checkpoint, because it serves many streams [S11]. A single-user engine can truncate
     in place.
3. **Draft verification in the same prefill (exact for greedy).** Append the previous hypothesis tokens (the draft)
   after `prompt tail`, so the prefill covers active-window audio, tail and draft in one batched pass.
   - The argmax at each draft position verifies the next draft token. Accept the longest agreeing prefix, truncate the
     KV at the first mismatch, and decode greedily from there [S6][S11][S31].
   - This replaces the native "rollback 5 tokens and re-decode them serially" step (5 memory-bound decode steps per
     update) with about 5 more rows in a prefill that runs anyway.
   - Keep the hypothesis as **token IDs**. Never round-trip it through text, as the reference does with
     `tokenizer.encode(decode(...))`. That avoids retokenization drift and the U+FFFD loop [S2].
4. **Bound the re-prefill tail.** Each update re-prefills the active-window audio plus the whole transcript of the
   current utterance, so the transcript length is the growing term.
   - Segment utterances with the VAD and push-to-talk, capped at about 20-30 s.
   - Carry earlier finalized segments forward as the `context` string in the system message. It sits before the audio,
     so its KV is reusable and costs nothing per update (inference; context is a supported Qwen3-ASR input [S2]).
   - R2T2's alternative is a bounded audio window with eviction (W=1, 16 s) and a KV rebuild once per eviction [S6].
5. **Early exit when nothing changed.** If the new audio holds no speech (VAD), skip the update. If the first argmax
   after the draft is EOS and the whole draft was accepted, the update costs one prefill and zero decode steps. That is
   the analogue of R2T2's `Wait` [S6].
6. **Cadence decoupled from compute.** Run an update whenever the previous one finishes and at least one new conv chunk
   (or 80-160 ms) has arrived, as whisper_streaming's `min-chunk-size` loop does. On a fast Mac this gives about
   5-10 updates/s; on the iPhone it degrades gracefully [S13][S16].
7. **Final = verify-late.** At the endpoint or push-to-talk release, flush the tail (the last partial conv chunk), run
   the prefill-plus-verify, and decode the remainder. With the encoder and prefix caches warm, the final costs one small
   prefill plus a handful of decode steps.
   - DEVL measured a 24 ms median on an A100 [S11].
   - The final equals offline greedy output when the front end is deterministic [S11].
8. **Other levers:**
   - Batching does not apply to one user. Batch-1 decode is bandwidth-bound, so tokens decoded are the main cost.
   - Speculative decoding with a separate draft model was a poor fit for WhisperKit (1.25x) [S20]. The previous
     hypothesis is a free, high-acceptance draft.

### Compute per update (my estimate, to be replaced by lokinfer measurements)

- **Decode:** 1.7B f16 is about 3.4 GB of weights read per decoded token.
  - Mac (several hundred GB/s): roughly 5-10 ms per token.
  - iPhone (tens of GB/s): roughly 50-70 ms per token.
  - The native loop's 5 rollback tokens per update therefore cost roughly 0.3 s on the iPhone. Draft verification
    removes most of that.
- **Prefill per update:** 104 audio + ~10 tail + ~100 transcript tokens ≈ 220 tokens ≈ 2 × 1.7e9 × 220 ≈ 0.75 TFLOP.
  That is small on the Mac GPU but a meaningful fraction of a second on the iPhone. Bounding the transcript tail (#4)
  and the window position matters most there.
- **Encoder per update:** about 62 GFLOP (active window only), versus O(total audio) in the native mode.

---

## 6. Recommendations for lokinfer

1. **Don't port the reference loop.** It re-encodes all audio and re-prefills everything per chunk, rolls back 5 tokens
   through text and degrades badly below 1 s chunks [S2][S6]. Implement **cache plus draft-verify** in the style of
   DEVL/R2T2 [S6][S11]. It needs no training, and finals match offline greedy output.
2. **Stream state per session:**
   - a PCM ring buffer, an incremental mel with a deterministic normalization, and conv outputs per completed 1 s chunk;
   - encoder outputs per completed 8 s window, the decoder KV up to the end of the last completed window, the draft
     token IDs, and the committed and finalized segment text.
3. **Update step:**
   1. Encode the active window: at most 8 conv chunks and at most 104 tokens.
   2. Truncate the KV to the completed-window boundary.
   3. Prefill `[active-window audio | </audio> + assistant header + language tag | draft tokens]` in one pass.
   4. Accept the longest prefix whose argmax matches the draft, and truncate there.
   5. Greedy-decode up to N new tokens (8-16) or until EOS.
   6. Publish:
      - **stable** text: the prefix unchanged for the last k updates (LA-k), or the part that ends earlier than the
        active window;
      - **volatile** text: the rest, shown dimmed, as Apple and AssemblyAI do [S27][S30].
4. **Endpointing:**
   - VAD with a 32 ms hop (own Silero-style implementation, or an energy VAD first).
   - Show partials while speech is active. After 500-800 ms of silence, or on push-to-talk release, run the final
     verify and freeze the segment.
   - Start a new utterance with the finalized text moved into `context`, and cap utterances at about 20-30 s.
   - Optional later work: an AlignAtt-style emission gate using the decoder's attention over audio positions. Qwen3-ASR
     has no cross-attention, so the self-attention of text queries over audio keys would stand in for it. This is
     untested and only an idea [S16].
5. **Metrics to record on the dashboard.** Run on recorded audio played at real-time rate and also at "as fast as
   possible", using LibriSpeech or the existing Qwen test set:
   - first-partial latency;
   - mean partial delay;
   - time-to-final from end of speech, as median and p90/p99 (EP50/EP90-style);
   - per-update compute time and its fraction of the cadence (RTF);
   - UPWR and Normalized Erasure for flicker;
   - final WER against the offline lokinfer result, plus the percentage of finals identical to offline.
   - Measure on the Mac and on the iPhone.
   - Compare against Apple SpeechTranscriber (volatile/final) as the on-device reference, and against the official
     qwen-asr streaming as a quality reference (2 s / 5-token / 4-unfixed settings).
6. **Kernel and engine work this implies:**
   - Fast KV truncation and append.
   - Efficient medium-size prefill (100-300 rows), which is neither GEMV nor large GEMM. This is the hot shape for the
     iPhone.
   - Encoder attention over a single block of 104 tokens or fewer.
   - Incremental mel and conv over 1 s chunks.
   - Add these streaming shapes to the Level-1 kernel scorecards before any E2E work.
7. **Expected outcome (estimate):**
   - Mac: about 5-10 updates/s, finals well under 100 ms after the endpoint.
   - iPhone: about 1-3 updates/s, with finals around 100-300 ms dominated by the tail prefill plus a few decode steps.
   - Both: no WER loss against offline (DEVL reports equal WER [S11]), whereas the official streaming mode is 0.6 WER
     points worse [S1].

---

## Sources

- [S1] QwenLM/Qwen3-ASR README: https://github.com/QwenLM/Qwen3-ASR
- [S2] qwen_asr/inference/qwen3_asr.py (`ASRStreamingState`, `init_streaming_state`, `streaming_transcribe`, `finish_streaming_transcribe`, `_build_messages`): https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py
- [S3] examples/example_qwen3_asr_vllm_streaming.py: https://github.com/QwenLM/Qwen3-ASR/blob/main/examples/example_qwen3_asr_vllm_streaming.py
- [S4] qwen_asr/cli/demo_streaming.py: https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/cli/demo_streaming.py
- [S5] Qwen3-ASR Technical Report, arXiv 2601.21337: https://arxiv.org/html/2601.21337
- [S6] Confucius4-R2T2: A Stable-Prefix Streaming ASR Model, arXiv 2611.06043: https://arxiv.org/html/2611.06043v1
- [S7] vLLM qwen3_asr_realtime.py: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_asr_realtime.py and https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/qwen3_asr_realtime/
- [S8] vLLM blog, Streaming Requests & Realtime API: https://vllm.ai/blog/2026-01-31-streaming-realtime
- [S9] modeling_qwen3_asr.py (`Qwen3ASRAudioEncoder.forward`, `_get_feat_extract_output_lengths`): https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py
- [S10] Qwen/Qwen3-ASR-1.7B config.json / preprocessor_config.json: https://huggingface.co/Qwen/Qwen3-ASR-1.7B
- [S11] Decode Early, Verify Late (DEVL), arXiv 2611.20064: https://arxiv.org/html/2611.20064
- [S12] HF WhisperFeatureExtractor: https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/feature_extraction_whisper.py
- [S13] ufal/whisper_streaming whisper_online.py (`HypothesisBuffer`, `OnlineASRProcessor`, `VACOnlineASRProcessor`): https://github.com/ufal/whisper_streaming/blob/main/whisper_online.py
- [S14] Macháček et al., Turning Whisper into Real-Time Transcription System, arXiv 2307.14743: https://arxiv.org/abs/2307.14743
- [S15] Liu, Spanakis, Niehues, Low-Latency Sequence-to-Sequence Speech Recognition and Translation by Partial Hypothesis Selection, arXiv 2005.11185: https://arxiv.org/abs/2005.11185
- [S16] ufal/SimulStreaming README: https://github.com/ufal/SimulStreaming
- [S17] SimulStreaming simul_whisper.py / config.py (`AlignAttConfig`): https://github.com/ufal/SimulStreaming/tree/main/simulstreaming/whisper/simul_whisper
- [S18] collabora/WhisperLive backend/base.py: https://github.com/collabora/WhisperLive/blob/main/whisper_live/backend/base.py
- [S19] whisper.cpp examples/stream (README, stream.cpp): https://github.com/ggml-org/whisper.cpp/tree/master/examples/stream
- [S20] WhisperKit: On-device Real-time ASR with Billion-Scale Transformers, arXiv 2507.10860: https://arxiv.org/html/2507.10860
- [S21] Moonshine v2: Ergodic Streaming Encoder ASR, arXiv 2602.12241: https://arxiv.org/html/2602.12241
- [S22] kyutai-labs/delayed-streams-modeling: https://github.com/kyutai-labs/delayed-streams-modeling
- [S23] Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling, arXiv 2509.08753: https://arxiv.org/abs/2509.08753
- [S24] NeMo ASR models docs (cache-aware streaming Conformer): https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html
- [S25] Noroozi et al., Stateful Conformer with Cache-based Inference for Streaming ASR, arXiv 2312.17279: https://arxiv.org/abs/2312.17279
- [S26] mistralai/Voxtral-Mini-4B-Realtime-2602 model card: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602
- [S27] WWDC25 session 277, Bring advanced speech-to-text to your app with SpeechAnalyzer: https://developer.apple.com/videos/play/wwdc2025/277/
- [S28] Apple forums, audioTimeRange for volatileResults: https://developer.apple.com/forums/thread/794510
- [S29] Deepgram, Endpointing & Interim Results: https://developers.deepgram.com/docs/understand-endpointing-interim-results
- [S30] AssemblyAI streaming message sequence: https://assemblyai.com/docs/streaming/message-sequence.md and https://www.assemblyai.com/docs/speech-to-text/universal-streaming
- [S31] SSBD (self-speculative biased decoding for streaming translation), arXiv 2509.21740: https://arxiv.org/abs/2509.21740
- [S32] snakers4/silero-vad README: https://github.com/snakers4/silero-vad
- [S33] silero-vad utils_vad.py (`get_speech_timestamps`, `VADIterator` defaults): https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py
- [S34] Silero VAD CoreML / FluidAudio: https://huggingface.co/FluidInference/silero-vad-coreml , https://docs.fluidinference.com/vad/getting-started.md
- [S35] py-webrtcvad README: https://github.com/wiseman/py-webrtcvad
- [S36] Shangguan et al., Dissecting User-Perceived Latency of On-Device E2E Speech Recognition, arXiv 2104.02207: https://ar5iv.labs.arxiv.org/html/2104.02207
- [S37] Shangguan et al., Analyzing the Quality and Stability of a Streaming End-to-End On-Device Speech Recognizer, arXiv 2006.01416: https://ar5iv.labs.arxiv.org/html/2006.01416
- [S38] Google, Joint Endpointing and Decoding with End-to-End Models: https://research.google/pubs/joint-endpointing-and-decoding-with-end-to-end-models/
- [S39] Arivazhagan et al., Re-translation versus Streaming for Simultaneous Translation, arXiv 2004.03643: https://ar5iv.labs.arxiv.org/html/2004.03643
