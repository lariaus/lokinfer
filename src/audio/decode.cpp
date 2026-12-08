// Audio file decoding (S2): WAV through our own reader, everything else through Apple's ExtAudioFile (AudioToolbox,
// macOS + iOS): m4a / AAC, mp3, flac, aiff, caf ... -> interleaved float32 at the file's own rate and channel count
// (our resampler / downmix do the rest, so the result does not depend on Apple's converter).
//
// Research (docs/impl-notes/research-asr-e2e/, S2 pass 2026-12-08, measured on macOS 27 against ffmpeg 8): WAV / FLAC
// bit-exact; AAC same offsets (priming removed by Core Audio), max |diff| 3e-8; mp3 ~2e-5. One trap: Core Audio
// ignores the gapless Xing / LAME "Info" header that libmp3lame (ffmpeg) writes for MONO mp3 files
// (kAudioFilePropertyPacketTableInfo fails), so its output keeps the encoder delay (576 samples) at the start and the
// padding at the end. We then read the 12-bit delay / padding from the LAME tag ourselves and trim. The length
// property is only a size hint: we read until ExtAudioFileRead returns 0 frames, never seek.
#include <AudioToolbox/AudioToolbox.h>

#include <algorithm>
#include <cstring>
#include <fstream>

#include "lokinfer/audio/audio.h"

namespace lk::audio {
namespace {

std::string osStatus(OSStatus st) {
  char c[5] = {static_cast<char>((st >> 24) & 0xff), static_cast<char>((st >> 16) & 0xff),
               static_cast<char>((st >> 8) & 0xff), static_cast<char>(st & 0xff), 0};
  bool printable = true;
  for (int i = 0; i < 4; ++i) printable = printable && c[i] >= 32 && c[i] < 127;
  return printable ? "'" + std::string(c) + "'" : std::to_string(static_cast<int>(st));
}

bool hasSuffix(const std::string& s, const char* suf) {
  const size_t n = std::strlen(suf);
  if (s.size() < n) return false;
  for (size_t i = 0; i < n; ++i)
    if (std::tolower(static_cast<unsigned char>(s[s.size() - n + i])) != suf[i]) return false;
  return true;
}

// The encoder delay / padding of an mp3's LAME (or ffmpeg "Lavc") tag in its Xing / Info frame: the 3 bytes at
// offset 21 of the tag hold delay (12 bits) and padding (12 bits). Looked for in the first 64 KB (after any ID3v2).
bool lameGapless(const std::string& path, int& delay, int& padding) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::vector<char> b(65536);
  f.read(b.data(), static_cast<std::streamsize>(b.size()));
  const size_t n = static_cast<size_t>(f.gcount());
  size_t xing = std::string::npos;
  for (size_t i = 0; i + 4 <= n; ++i)
    if (!std::memcmp(&b[i], "Xing", 4) || !std::memcmp(&b[i], "Info", 4)) {
      xing = i;
      break;
    }
  if (xing == std::string::npos) return false;
  for (size_t i = xing; i + 24 <= n && i < xing + 512; ++i)
    if (!std::memcmp(&b[i], "LAME", 4) || !std::memcmp(&b[i], "Lavc", 4)) {
      const auto* p = reinterpret_cast<const unsigned char*>(&b[i + 21]);
      delay = (p[0] << 4) | (p[1] >> 4);
      padding = ((p[1] & 0x0f) << 8) | p[2];
      return delay > 0 && delay < 4096;
    }
  return false;
}

}  // namespace

Expected<Wav> readAudioFile(const std::string& path) {
  if (hasSuffix(path, ".wav") || hasSuffix(path, ".wave")) return readWavFile(path);
  CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr, reinterpret_cast<const UInt8*>(path.c_str()),
                                                         static_cast<CFIndex>(path.size()), false);
  if (!url) return Status::error("cannot open " + path);
  ExtAudioFileRef file = nullptr;
  OSStatus st = ExtAudioFileOpenURL(url, &file);
  CFRelease(url);
  if (st) return Status::error(path + ": not a readable audio file (" + osStatus(st) + ")");
  struct Closer {
    ExtAudioFileRef f;
    ~Closer() { ExtAudioFileDispose(f); }
  } closer{file};

  AudioStreamBasicDescription ff{};
  UInt32 sz = sizeof ff;
  if ((st = ExtAudioFileGetProperty(file, kExtAudioFileProperty_FileDataFormat, &sz, &ff)))
    return Status::error(path + ": no data format (" + osStatus(st) + ")");
  const int ch = static_cast<int>(ff.mChannelsPerFrame);
  const double rate = ff.mSampleRate;
  if (ch <= 0 || rate <= 0 || rate != std::floor(rate) || rate > 1e6)
    return Status::error(path + ": unsupported format (" + std::to_string(ch) + " channels, " + std::to_string(rate) + " Hz)");
  SInt64 hint = 0;
  sz = sizeof hint;
  ExtAudioFileGetProperty(file, kExtAudioFileProperty_FileLengthFrames, &sz, &hint);

  // client format: interleaved float32 at the file's own rate (another rate would bring in Apple's resampler)
  AudioStreamBasicDescription cf{};
  cf.mSampleRate = rate;
  cf.mFormatID = kAudioFormatLinearPCM;
  cf.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
  cf.mBitsPerChannel = 32;
  cf.mChannelsPerFrame = static_cast<UInt32>(ch);
  cf.mFramesPerPacket = 1;
  cf.mBytesPerFrame = cf.mBytesPerPacket = 4 * static_cast<UInt32>(ch);
  if ((st = ExtAudioFileSetProperty(file, kExtAudioFileProperty_ClientDataFormat, sizeof cf, &cf)))
    return Status::error(path + ": cannot decode to float (" + osStatus(st) + ")");

  Wav w;
  w.rate = static_cast<int>(rate);
  w.channels = ch;
  if (hint > 0 && hint < (int64_t{1} << 32)) w.samples.reserve(static_cast<size_t>(hint) * static_cast<size_t>(ch));
  constexpr UInt32 kFrames = 8192;
  std::vector<float> buf(static_cast<size_t>(kFrames) * static_cast<size_t>(ch));
  for (;;) {
    AudioBufferList bl;
    bl.mNumberBuffers = 1;
    bl.mBuffers[0].mNumberChannels = static_cast<UInt32>(ch);
    bl.mBuffers[0].mDataByteSize = static_cast<UInt32>(buf.size() * sizeof(float));
    bl.mBuffers[0].mData = buf.data();
    UInt32 n = kFrames;
    if ((st = ExtAudioFileRead(file, &n, &bl))) return Status::error(path + ": decode error (" + osStatus(st) + ")");
    if (!n) break;
    w.samples.insert(w.samples.end(), buf.begin(), buf.begin() + static_cast<ptrdiff_t>(n) * ch);
  }

  // mp3 whose gapless info Core Audio did not apply: trim the encoder delay / padding from the LAME tag
  if (ff.mFormatID == kAudioFormatMPEGLayer3) {
    AudioFileID af = nullptr;
    sz = sizeof af;
    AudioFilePacketTableInfo pti{};
    UInt32 psz = sizeof pti;
    const bool applied = !ExtAudioFileGetProperty(file, kExtAudioFileProperty_AudioFile, &sz, &af) && af &&
                         !AudioFileGetProperty(af, kAudioFilePropertyPacketTableInfo, &psz, &pti);
    int delay = 0, padding = 0;
    if (!applied && lameGapless(path, delay, padding)) {
      const size_t frames = w.frames();
      const size_t keep = frames > static_cast<size_t>(delay + padding) ? frames - static_cast<size_t>(delay + padding) : 0;
      w.samples.erase(w.samples.begin(), w.samples.begin() + static_cast<ptrdiff_t>(std::min(frames, static_cast<size_t>(delay))) * ch);
      w.samples.resize(keep * static_cast<size_t>(ch));
    }
  }
  return w;
}

}  // namespace lk::audio
