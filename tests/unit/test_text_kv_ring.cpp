// Prefix reuse over ring KV groups (lk::text::ringReusablePrefix, include/lokinfer/text/pipeline.h).
#include <catch2/catch_test_macros.hpp>

#include "lokinfer/text/pipeline.h"

using lk::text::KvRing;
using lk::text::ringReusablePrefix;

TEST_CASE("text: ring KV prefix reuse", "[text]") {
  const std::vector<KvRing> linear = {{0, 0}};
  const std::vector<KvRing> gemma = {{2048, 1024}, {0, 0}};  // Gemma 4 31B: sliding ring + linear global layers
  // linear groups never limit reuse
  CHECK(ringReusablePrefix(5000, 9000, linear) == 5000);
  // nothing older than the ring was ever written: any lcp works
  CHECK(ringReusablePrefix(1500, 2000, gemma) == 1500);
  CHECK(ringReusablePrefix(0, 2048, gemma) == 0);
  // live 5000: the ring holds positions 2952..4999; lcp needs lcp - 1023 .. lcp - 1
  CHECK(ringReusablePrefix(3975, 5000, gemma) == 3975);  // 3975 - 1023 = 2952: exactly the oldest row kept
  CHECK(ringReusablePrefix(3974, 5000, gemma) == 0);     // needs 2951: overwritten
  CHECK(ringReusablePrefix(4999, 5000, gemma) == 4999);  // the usual multi-turn case: the whole history is a prefix
  // a short lcp (< window) needs position 0, gone once live > rows
  CHECK(ringReusablePrefix(500, 2049, gemma) == 0);
  CHECK(ringReusablePrefix(500, 2048, gemma) == 500);
  // every ring must agree
  CHECK(ringReusablePrefix(3975, 5000, {{2048, 1024}, {4096, 4096}}) == 0);
}
