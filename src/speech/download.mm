// downloadFile (phase 3 F7): NSURLSession (macOS + iOS; no libcurl on iOS), resumable into `dest.part` (Range), the
// sha256 computed while streaming and checked with the size before the final rename. Hugging Face resolve URLs redirect
// to a signed CDN URL that expires (~1 h): a failed request is retried from the original URL with a Range request.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>

#include <cstdio>
#include <filesystem>

#include "lokinfer/speech/model_store.h"

@interface LkDownload : NSObject <NSURLSessionDataDelegate>
@property(nonatomic) FILE* out;
@property(nonatomic) CC_SHA256_CTX* sha;
@property(nonatomic) uint64_t have;
@property(nonatomic) uint64_t total;
@property(nonatomic) NSInteger status;
@property(nonatomic) BOOL restart;  // a 200 (not 206) to a Range request: start over
@property(nonatomic, strong) NSError* error;
@property(nonatomic, strong) dispatch_semaphore_t done;
@property(nonatomic, copy) void (^progress)(uint64_t, uint64_t);
@end

@implementation LkDownload
- (void)URLSession:(NSURLSession*)s dataTask:(NSURLSessionDataTask*)t didReceiveResponse:(NSURLResponse*)r
    completionHandler:(void (^)(NSURLSessionResponseDisposition))handler {
  self.status = [(NSHTTPURLResponse*)r statusCode];
  if (self.status == 200 && self.have > 0) self.restart = YES;
  handler(self.status == 200 || self.status == 206 ? NSURLSessionResponseAllow : NSURLSessionResponseCancel);
}
- (void)URLSession:(NSURLSession*)s dataTask:(NSURLSessionDataTask*)t didReceiveData:(NSData*)data {
  if (self.restart) {  // the server ignored Range: rewind
    ftruncate(fileno(self.out), 0);
    fseek(self.out, 0, SEEK_SET);
    CC_SHA256_Init(self.sha);
    self.have = 0;
    self.restart = NO;
  }
  [data enumerateByteRangesUsingBlock:^(const void* bytes, NSRange range, BOOL* stop) {
    (void)stop;
    fwrite(bytes, 1, range.length, self.out);
    CC_SHA256_Update(self.sha, bytes, (CC_LONG)range.length);
  }];
  self.have += data.length;
  if (self.progress) self.progress(self.have, self.total);
}
- (void)URLSession:(NSURLSession*)s task:(NSURLSessionTask*)t didCompleteWithError:(NSError*)e {
  self.error = e;
  dispatch_semaphore_signal(self.done);
}
@end

namespace lk::speech {

Status downloadFile(const std::string& url, const std::string& dest, uint64_t size, const std::string& sha256,
                    const std::function<void(uint64_t done, uint64_t total)>& progress) {
  const std::string part = dest + ".part";
  std::error_code ec;
  uint64_t have = std::filesystem::exists(part, ec) ? std::filesystem::file_size(part, ec) : 0;
  if (have > size) {
    std::filesystem::remove(part, ec);
    have = 0;
  }
  CC_SHA256_CTX sha;
  CC_SHA256_Init(&sha);
  if (have) {  // resume: hash what is already there
    FILE* f = std::fopen(part.c_str(), "rb");
    if (!f) return Status::error("cannot read " + part);
    std::vector<uint8_t> buf(1 << 22);
    size_t n;
    while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) CC_SHA256_Update(&sha, buf.data(), (CC_LONG)n);
    std::fclose(f);
  }
  FILE* out = std::fopen(part.c_str(), "ab");
  if (!out) return Status::error("cannot write " + part);
  std::string lastError;
  for (int attempt = 0; attempt < 8 && have < size; ++attempt) {
    @autoreleasepool {
      LkDownload* d = [LkDownload new];
      d.out = out;
      d.sha = &sha;
      d.have = have;
      d.total = size;
      d.done = dispatch_semaphore_create(0);
      if (progress) d.progress = ^(uint64_t a, uint64_t b) { progress(a, b); };
      NSURLSessionConfiguration* cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
      cfg.timeoutIntervalForRequest = 60;
      NSURLSession* session = [NSURLSession sessionWithConfiguration:cfg delegate:d delegateQueue:nil];
      NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:@(url.c_str())]];
      if (have) [req setValue:[NSString stringWithFormat:@"bytes=%llu-", (unsigned long long)have] forHTTPHeaderField:@"Range"];
      [[session dataTaskWithRequest:req] resume];
      dispatch_semaphore_wait(d.done, DISPATCH_TIME_FOREVER);
      [session finishTasksAndInvalidate];
      std::fflush(out);
      have = d.have;
      if (d.status != 200 && d.status != 206)
        lastError = "HTTP " + std::to_string(d.status);
      else if (d.error)
        lastError = d.error.localizedDescription.UTF8String;
      else
        lastError.clear();
      if (d.status == 404 || d.status == 401 || d.status == 403) {
        if (attempt >= 2) break;  // an expired signed URL is re-resolved from `url` on retry; persistent errors stop
      }
    }
  }
  std::fclose(out);
  if (have != size) return Status::error("download of " + url + " incomplete (" + std::to_string(have) + " of " +
                                         std::to_string(size) + " bytes" + (lastError.empty() ? "" : ": " + lastError) + ")");
  uint8_t dg[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(dg, &sha);
  static const char* k = "0123456789abcdef";
  std::string got;
  for (uint8_t c : dg) got += k[c >> 4], got += k[c & 15];
  if (got != sha256) {
    std::filesystem::remove(part, ec);
    return Status::error("download of " + url + ": sha256 mismatch (got " + got + ")");
  }
  std::filesystem::rename(part, dest, ec);
  if (ec) return Status::error("cannot rename " + part + ": " + ec.message());
  return Status::ok();
}

}  // namespace lk::speech
