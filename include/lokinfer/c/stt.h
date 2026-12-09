/* lokinfer speech-to-text, C API (S9: what the VoiceDictation app and other non-C++ hosts link; a thin wrapper over
 * lk::speech::SpeechToText / StreamingTranscriber, include/lokinfer/speech/speech_to_text.h).
 *
 * Errors: functions returning a pointer return NULL, functions returning int return 0 on success / -1 on error; the
 * message of the last error on the calling thread is lk_stt_last_error(). Strings returned by the library stay valid
 * until the next call on the same object (copy them). Objects are not thread-safe: use one from one thread at a time
 * (a stream may run on another thread than the one that loaded the model). */
#ifndef LOKINFER_C_STT_H
#define LOKINFER_C_STT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lk_stt lk_stt;                /* a loaded model (SpeechToText) */
typedef struct lk_stt_stream lk_stt_stream;  /* one real-time stream (StreamingTranscriber) */

const char* lk_stt_last_error(void);

/* Where the GPU kernels are (lokinfer.metallib; default: $LOKINFER_METALLIB, else the build's path). An app bundle sets
 * its Resources copy before the first load. */
void lk_stt_set_metallib(const char* path);

/* `model`: a model folder, or a name ("qwen3-asr-1.7b") resolved in `cache_dir` (NULL = ~/.cache/lokinfer); offline:
 * never download (a missing model is an error). warmup: one throwaway pass at load. */
lk_stt* lk_stt_load(const char* model, const char* cache_dir, int offline, int warmup);
void lk_stt_free(lk_stt* stt);

/* One offline transcription of interleaved float32 PCM (any rate / channel count). language: a name ("English") or
 * "auto"; context: optional (NULL = none). Returns the text (valid until the next call on `stt`) or NULL. */
const char* lk_stt_transcribe(lk_stt* stt, const float* pcm, size_t frames, int sample_rate, int channels,
                              const char* language, const char* context);

typedef struct lk_stt_stream_options {
  double chunk_seconds;   /* 0 = 2.0 */
  int unfixed_chunks;     /* < 0 = 2 */
  int unfixed_tokens;     /* < 0 = 5 */
  const char* language;   /* NULL = "English" */
  const char* context;    /* NULL = none */
} lk_stt_stream_options;

/* The latest transcript of a stream after an update: the whole text, split into the part the model keeps (stable) and
 * the part still open to revision (volatile); final = the finish() update. */
typedef struct lk_stt_update {
  const char* text;
  const char* stable_text;
  const char* volatile_text;
  int final;
  double audio_seconds;  /* audio covered by this update */
  double update_ms;      /* wall time of the update */
} lk_stt_update;

lk_stt_stream* lk_stt_stream_new(lk_stt* stt, const lk_stt_stream_options* opts /* NULL = defaults */);
void lk_stt_stream_free(lk_stt_stream* s);
/* Pushes interleaved float32 PCM (the rate / channels fixed for the stream). Runs the updates now due; returns how
 * many ran (>= 0; the newest is lk_stt_stream_latest) or -1. Blocking: call it off the audio thread. */
int lk_stt_stream_push(lk_stt_stream* s, const float* pcm, size_t frames, int sample_rate, int channels);
/* Flushes the tail: returns 1 when a final update ran, 0 when no audio was pending, -1 on error. */
int lk_stt_stream_finish(lk_stt_stream* s);
/* The newest update (all fields zero / "" before the first). */
lk_stt_update lk_stt_stream_latest(const lk_stt_stream* s);
/* Requests the running push / finish to stop at the next token (any thread). */
void lk_stt_stream_cancel(lk_stt_stream* s);

#ifdef __cplusplus
}
#endif
#endif /* LOKINFER_C_STT_H */
