// See mic_capture.h.
#include "mic_capture.h"

#import <AVFoundation/AVFoundation.h>

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace lk::tools {

struct MicCapture::Impl {
  AVAudioEngine* engine = nil;
  std::mutex mu;
  std::condition_variable cv;
  std::vector<float> queued;
  bool running = false;
  int rate = 0;
};

MicCapture::MicCapture() : impl_(std::make_unique<Impl>()) {}
MicCapture::~MicCapture() { stop(); }

std::string MicCapture::start() {
  Impl* m = impl_.get();
  m->engine = [[AVAudioEngine alloc] init];
  AVAudioInputNode* input = m->engine.inputNode;
  AVAudioFormat* fmt = [input outputFormatForBus:0];
  if (fmt.sampleRate <= 0 || fmt.channelCount == 0) return "no microphone input (check the Microphone permission)";
  m->rate = static_cast<int>(fmt.sampleRate);
  const AVAudioChannelCount ch = fmt.channelCount;
  // ~50 ms blocks; the format must be the node's own (a different rate crashes the tap)
  AVAudioNodeTapBlock tap = ^(AVAudioPCMBuffer* buf, AVAudioTime*) {
                     const AVAudioFrameCount n = buf.frameLength;
                     float* const* data = buf.floatChannelData;
                     if (!data || n == 0) return;
                     std::lock_guard<std::mutex> lock(m->mu);
                     const size_t at = m->queued.size();
                     m->queued.resize(at + n);
                     for (AVAudioFrameCount i = 0; i < n; ++i) {
                       float s = 0;
                       for (AVAudioChannelCount c = 0; c < ch; ++c) s += data[c][i];
                       m->queued[at + i] = s / static_cast<float>(ch);
                     }
                     m->cv.notify_one();
                   };
  const auto block = static_cast<AVAudioFrameCount>(m->rate / 20);
  NSError* err = nil;
  if (@available(macOS 27.0, iOS 27.0, *)) {  // the block-only variant is deprecated from 27.0
    if (![input installTapOnBus:0 bufferSize:block format:fmt error:&err block:tap])
      return std::string("cannot tap the microphone: ") + (err ? err.localizedDescription.UTF8String : "unknown error");
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    [input installTapOnBus:0 bufferSize:block format:fmt block:tap];
#pragma clang diagnostic pop
  }
  if (![m->engine startAndReturnError:&err]) {
    [input removeTapOnBus:0];
    return std::string("cannot start the microphone: ") + (err ? err.localizedDescription.UTF8String : "unknown error");
  }
  std::lock_guard<std::mutex> lock(m->mu);
  m->running = true;
  return {};
}

void MicCapture::stop() {
  Impl* m = impl_.get();
  if (m->engine) {
    [m->engine.inputNode removeTapOnBus:0];
    [m->engine stop];
    m->engine = nil;
  }
  std::lock_guard<std::mutex> lock(m->mu);
  m->running = false;
  m->cv.notify_all();
}

int MicCapture::sampleRate() const { return impl_->rate; }

bool MicCapture::pop(std::vector<float>& out, int timeoutMs) {
  Impl* m = impl_.get();
  std::unique_lock<std::mutex> lock(m->mu);
  m->cv.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&] { return !m->queued.empty() || !m->running; });
  out.clear();
  out.swap(m->queued);
  return m->running || !out.empty();
}

}  // namespace lk::tools
