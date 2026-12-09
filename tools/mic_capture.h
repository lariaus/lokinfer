// Microphone capture for lokinfer-transcribe --mic (S8, macOS): AVAudioEngine's input node tapped in its hardware
// format (a tap can't change the rate: Apple forums 768684 / 88144), channel-averaged to mono float32 at the hardware
// rate; StreamingTranscriber's streaming resampler takes it to 16 kHz. The tap thread only queues blocks.
#pragma once
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace lk::tools {

class MicCapture {
 public:
  MicCapture();
  ~MicCapture();
  // Starts the engine (asks for the Microphone permission on first use). Returns "" or an error message.
  std::string start();
  void stop();
  int sampleRate() const;
  // Waits up to `timeoutMs` for captured audio and moves it out (mono float32 at sampleRate()). false after stop()
  // once the queue is empty.
  bool pop(std::vector<float>& out, int timeoutMs);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace lk::tools
