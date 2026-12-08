// Moved to the generic audio front end (lokinfer/audio/audio.h, lk::audio; Qwen3-ASR E2E plan S2, 2026-12-08). These
// names keep the speech layer's existing code and users compiling.
#pragma once
#include "lokinfer/audio/audio.h"

namespace lk::speech {
using audio::downmix;
using audio::Features;
using audio::kModelRate;
using audio::MelExtractor;
using audio::MelSpec;
using audio::qwenAudioTokens;
using audio::readAudioFile;
using audio::readWav;
using audio::readWavFile;
using audio::Resampler;
using audio::splitQuiet;
using audio::toModelInput;
using audio::Wav;
}  // namespace lk::speech
