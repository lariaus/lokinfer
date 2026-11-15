// RIFF/WAVE reader (phase 3 F1). Only what speech input needs; anything else gets a "convert it first" error.
#include <cstring>
#include <fstream>

#include "lokinfer/speech/audio.h"

namespace lk::speech {
namespace {

uint16_t u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

constexpr uint16_t kPcm = 1, kFloat = 3, kExtensible = 0xFFFE;
const char* kConvert = " (convert it first: afconvert -f WAVE -d LEI16@16000 in out.wav, or ffmpeg -i in -ar 16000 -ac 1 out.wav)";

}  // namespace

Expected<Wav> readWav(const uint8_t* b, size_t size) {
  if (size < 12) return Status::error("not a WAV file: too short");
  if (std::memcmp(b, "RIFX", 4) == 0) return Status::error(std::string("big-endian RIFX WAV is not supported") + kConvert);
  // RF64 / BW64 (> 4 GB; ffmpeg switches to it on its own): same layout, the 32-bit sizes are 0xFFFFFFFF and the real
  // ones are in a ds64 chunk; the data chunk then reads to the end of the file (rule below), ds64 is skipped.
  const bool rf64 = std::memcmp(b, "RF64", 4) == 0 || std::memcmp(b, "BW64", 4) == 0;
  if ((std::memcmp(b, "RIFF", 4) != 0 && !rf64) || std::memcmp(b + 8, "WAVE", 4) != 0)
    return Status::error(std::string("not a RIFF/WAVE file") + kConvert);
  bool haveFmt = false;
  uint16_t format = 0, channels = 0, bits = 0, blockAlign = 0;
  uint32_t rate = 0;
  const uint8_t* data = nullptr;
  size_t dataSize = 0;
  size_t off = 12;
  while (off + 8 <= size) {
    const uint8_t* c = b + off;
    const uint32_t len = u32(c + 4);
    const size_t body = off + 8;
    if (std::memcmp(c, "fmt ", 4) == 0) {
      if (len < 16 || body + 16 > size) return Status::error("WAV: truncated fmt chunk");
      format = u16(b + body);
      channels = u16(b + body + 2);
      rate = u32(b + body + 4);
      blockAlign = u16(b + body + 12);
      bits = u16(b + body + 14);
      if (format == kExtensible) {
        // cbSize (2) + validBits (2) + channelMask (4) + sub-format GUID (16): its first 2 bytes are the format code
        if (len < 40 || body + 40 > size) return Status::error("WAV: truncated WAVE_FORMAT_EXTENSIBLE fmt chunk");
        static const uint8_t kGuidTail[14] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80,
                                              0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
        if (std::memcmp(b + body + 26, kGuidTail, 14) != 0)
          return Status::error(std::string("WAV: unknown WAVE_FORMAT_EXTENSIBLE sub-format") + kConvert);
        format = u16(b + body + 24);
      }
      haveFmt = true;
    } else if (std::memcmp(c, "data", 4) == 0) {
      data = b + body;
      // 0 / 0xFFFFFFFF: written by a streaming writer that never patched the size -> to the end of the file
      dataSize = (len == 0 || len == 0xFFFFFFFFu || body + len > size) ? size - body : len;
      break;  // samples are what we need; chunks after `data` (LIST, cue) are ignored
    }
    if (len > size - body) break;  // a chunk size past the end: stop walking
    off = body + len + (len & 1);  // chunks are word-aligned: odd sizes have a pad byte
  }
  if (!haveFmt) return Status::error("WAV: no fmt chunk");
  if (!data) return Status::error("WAV: no data chunk");
  if (channels == 0 || rate == 0) return Status::error("WAV: zero channels or sample rate");
  const bool pcm = format == kPcm && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
  const bool flt = format == kFloat && (bits == 32 || bits == 64);
  if (!pcm && !flt)
    return Status::error("WAV: unsupported encoding (format " + std::to_string(format) + ", " + std::to_string(bits) +
                         " bit)" + kConvert);
  // The container size is blockAlign / channels (ffmpeg; dr_wav decodes ALSA's S24_LE - 24 bits in 4-byte slots,
  // LSB-justified, plain PCM header - as garbage). Only 24-in-32 is accepted besides exact fits.
  if (blockAlign % channels != 0) return Status::error("WAV: block align not a multiple of the channel count");
  const size_t container = blockAlign / channels;
  const bool s24in32 = pcm && bits == 24 && container == 4;
  if (container != bits / 8u && !s24in32)
    return Status::error("WAV: block align " + std::to_string(blockAlign) + " doesn't match " +
                         std::to_string(channels) + " x " + std::to_string(bits) + " bit");
  const size_t bytesPer = container;
  const size_t n = dataSize / bytesPer / channels * channels;  // whole frames only
  Wav w;
  w.rate = static_cast<int>(rate);
  w.channels = channels;
  w.samples.resize(n);
  const uint8_t* p = data;
  float* o = w.samples.data();
  if (flt && bits == 32) {
    std::memcpy(o, p, n * 4);
  } else if (flt) {
    for (size_t i = 0; i < n; ++i) {
      double v;
      std::memcpy(&v, p + 8 * i, 8);
      o[i] = static_cast<float>(v);
    }
  } else if (bits == 8) {
    for (size_t i = 0; i < n; ++i) o[i] = (static_cast<int>(p[i]) - 128) / 128.0f;
  } else if (bits == 16) {
    for (size_t i = 0; i < n; ++i) o[i] = static_cast<int16_t>(u16(p + 2 * i)) / 32768.0f;
  } else if (s24in32) {
    for (size_t i = 0; i < n; ++i) {
      const int32_t v = static_cast<int32_t>(u32(p + 4 * i) << 8) >> 8;  // low 24 bits, sign-extended
      o[i] = v / 8388608.0f;
    }
  } else if (bits == 24) {
    for (size_t i = 0; i < n; ++i) {
      const uint8_t* q = p + 3 * i;
      const int32_t v = static_cast<int32_t>((static_cast<uint32_t>(q[0]) << 8) | (static_cast<uint32_t>(q[1]) << 16) |
                                             (static_cast<uint32_t>(q[2]) << 24)) >> 8;
      o[i] = v / 8388608.0f;
    }
  } else {
    for (size_t i = 0; i < n; ++i) o[i] = static_cast<float>(static_cast<int32_t>(u32(p + 4 * i)) / 2147483648.0);
  }
  return w;
}

Expected<Wav> readWavFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return Status::error("cannot open " + path);
  const std::streamsize size = f.tellg();
  if (size < 0) return Status::error("cannot read " + path + " (not a regular file)");
  f.seekg(0);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  if (!f.read(reinterpret_cast<char*>(bytes.data()), size)) return Status::error("cannot read " + path);
  auto w = readWav(bytes.data(), bytes.size());
  if (!w) return Status::error(path + ": " + w.status().message());
  return w;
}

}  // namespace lk::speech
