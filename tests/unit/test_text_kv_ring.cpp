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

TEST_CASE("text: recurrent state prefix reuse + snapshot point", "[text]") {
  using lk::text::stateReusablePrefix;
  using lk::text::stateSnapshotPoint;
  // an exact continuation keeps everything; otherwise the snapshot if it is inside the common prefix, else 0
  CHECK(stateReusablePrefix(100, 100, 0) == 100);
  CHECK(stateReusablePrefix(100, 100, 40) == 100);
  CHECK(stateReusablePrefix(90, 100, 40) == 40);
  CHECK(stateReusablePrefix(90, 100, 90) == 90);
  CHECK(stateReusablePrefix(90, 100, 91) == 0);
  CHECK(stateReusablePrefix(90, 100, 0) == 0);
  CHECK(stateReusablePrefix(0, 0, 0) == 0);
  // the end of the last marker occurrence inside (lo, hi]
  const std::vector<int32_t> ids = {1, 7, 8, 2, 7, 8, 3, 4}, mk = {7, 8};
  CHECK(stateSnapshotPoint(ids, mk, 0, ids.size()) == 6);
  CHECK(stateSnapshotPoint(ids, mk, 0, 5) == 3);   // the later one ends past hi
  CHECK(stateSnapshotPoint(ids, mk, 6, 8) == 0);   // ends at lo: already cached
  CHECK(stateSnapshotPoint(ids, mk, 5, 8) == 6);
  CHECK(stateSnapshotPoint(ids, {}, 0, 8) == 0);
  CHECK(stateSnapshotPoint(ids, {9}, 0, 8) == 0);
  CHECK(stateSnapshotPoint({7, 8}, mk, 0, 2) == 2);
}
