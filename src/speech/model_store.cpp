// Model cache (phase 3 F7): HF checkpoint (safetensors, bf16) + the embedded package -> a speech model folder.
// Fold rules mirror models/qwen3_asr/model.py fold_checkpoint / fold_opt / fold_nk; every constant written is checked
// against the package's sha256, so a rule mistake fails loudly instead of producing a wrong model.
#include "lokinfer/speech/model_store.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>

#include "lokinfer/speech/json.h"
#include "lokinfer/speech/tokenizer.h"

std::span<const uint8_t> qwen3asrPackageFile(std::string_view file);  // generated (cmake/embed_files.cmake)

namespace lk::speech {
namespace {

namespace fs = std::filesystem;

std::string hex(const uint8_t* d, size_t n) {
  static const char* k = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) s += k[d[i] >> 4], s += k[d[i] & 15];
  return s;
}

std::string sha256(const void* p, size_t n) {
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  const auto* b = static_cast<const uint8_t*>(p);
  while (n) {  // CC_LONG is 32-bit
    const size_t k = std::min<size_t>(n, 1u << 30);
    CC_SHA256_Update(&c, b, static_cast<CC_LONG>(k));
    b += k, n -= k;
  }
  uint8_t d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(d, &c);
  return hex(d, sizeof d);
}

// Written to path.part, flushed to the disk (F_FULLFSYNC: a blob that survives a power loss at the right size must
// also hold the right bytes, since a complete folder is trusted by size), then renamed.
Status writeAtomic(const std::string& path, const void* data, size_t n) {
  const std::string tmp = path + ".part";
  const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) return Status::error("cannot write " + tmp);
  const auto* p = static_cast<const char*>(data);
  size_t left = n;
  while (left) {
    const ssize_t w = ::write(fd, p, std::min<size_t>(left, size_t(1) << 30));
    if (w <= 0) {
      ::close(fd);
      return Status::error("write failed: " + tmp);
    }
    p += w, left -= static_cast<size_t>(w);
  }
  if (fcntl(fd, F_FULLFSYNC) != 0) fsync(fd);
  ::close(fd);
  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) return Status::error("cannot rename " + tmp + ": " + ec.message());
  return Status::ok();
}

// ---- safetensors (header: u64 length + JSON {name: {dtype, shape, data_offsets}}; data after it) ----------------

struct Tensor {
  std::string dtype;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

class SafeTensors {
 public:
  ~SafeTensors() {
    if (map_) munmap(map_, size_);
  }
  Status open(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return Status::error("cannot open " + path);
    struct stat st{};
    fstat(fd, &st);
    size_ = static_cast<size_t>(st.st_size);
    map_ = size_ ? mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    ::close(fd);
    if (map_ == MAP_FAILED || !map_) return map_ = nullptr, Status::error("cannot map " + path);
    const auto* b = static_cast<const uint8_t*>(map_);
    if (size_ < 8) return Status::error(path + ": not a safetensors file (too short)");
    uint64_t hlen;
    std::memcpy(&hlen, b, 8);
    if (hlen > size_ - 8) return Status::error(path + ": bad safetensors header length");
    auto h = json::parse(std::string_view(reinterpret_cast<const char*>(b + 8), hlen));
    if (!h) return Status::error(path + ": " + h.status().message());
    const uint8_t* data = b + 8 + hlen;
    const size_t dataSize = size_ - 8 - hlen;
    for (const auto& [name, v] : h->object) {
      if (name == "__metadata__") continue;
      Tensor t;
      t.dtype = v["dtype"].asString();
      for (const auto& d : v["shape"].array) t.shape.push_back(d.asInt());
      const int64_t s = v["data_offsets"][0].asInt(), e = v["data_offsets"][1].asInt();
      if (s < 0 || e < s || static_cast<size_t>(e) > dataSize) return Status::error(path + ": bad offsets for " + name);
      t.data = data + s;
      t.bytes = static_cast<size_t>(e - s);
      const size_t elem = t.dtype == "BF16" || t.dtype == "F16" ? 2 : t.dtype == "F32" ? 4 : 0;
      if (!elem || t.bytes != static_cast<size_t>(t.numel()) * elem)
        return Status::error(path + ": unsupported dtype or size for " + name);
      tensors_[name] = t;
    }
    return Status::ok();
  }
  const Tensor* get(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
  }

 private:
  void* map_ = nullptr;
  size_t size_ = 0;
  std::map<std::string, Tensor> tensors_;
};

// element i of t as f16 bits (bf16 / f32 -> f32 -> f16 round to nearest even, as numpy astype(float16); f16 as is)
inline uint16_t f16At(const Tensor& t, int64_t i) {
  if (t.dtype == "F16") {
    uint16_t v;
    std::memcpy(&v, t.data + 2 * i, 2);
    return v;
  }
  float f;
  if (t.dtype == "BF16") {
    uint16_t v;
    std::memcpy(&v, t.data + 2 * i, 2);
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    std::memcpy(&f, &u, 4);
  } else {
    std::memcpy(&f, t.data + 4 * i, 4);
  }
  const _Float16 h = static_cast<_Float16>(f);
  uint16_t out;
  std::memcpy(&out, &h, 2);
  return out;
}

// f16 bits -> double (exact) and double -> f16 bits rounded to nearest even directly (no float in between: a double
// rounding could differ from numpy's astype(float16) in rare halfway cases).
inline double halfToDouble(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const double v = e == 0 ? std::ldexp(m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024 + m, e - 25);
  return (h & 0x8000) ? -v : v;
}
inline uint16_t halfFromDouble(double v) {
  const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
  const double a = std::fabs(v);
  if (std::isnan(a)) return sign | 0x7E00;
  if (a >= 65520.0) return sign | 0x7C00;  // 65520 is halfway to 2^16: rounds to even = infinity
  int e = 0;
  std::frexp(a, &e);  // a = m 2^e, m in [0.5, 1): leading bit 2^(e-1)
  if (a == 0.0 || e - 1 < -14) return sign | static_cast<uint16_t>(std::nearbyint(std::ldexp(a, 24)));  // subnormal
  double q = std::nearbyint(std::ldexp(a, 10 - (e - 1)));  // [1024, 2048]
  int E = e - 1;
  if (q >= 2048.0) q /= 2.0, ++E;
  if (E > 15) return sign | 0x7C00;
  return sign | static_cast<uint16_t>((E + 15) << 10) | static_cast<uint16_t>(static_cast<int>(q) - 1024);
}

// ---- fold rules: folded weight name -> f16 bytes (model.py) ------------------------------------------------------------

class Folder {
 public:
  explicit Folder(const SafeTensors& st) : st_(st) {}

  Expected<std::vector<uint16_t>> fold(const std::string& name) {
    err_.clear();
    std::vector<uint16_t> out;
    if (!rule(name, out)) return Status::error("cannot fold '" + name + "': " + (err_.empty() ? "no rule" : err_));
    return out;
  }

 private:
  const SafeTensors& st_;
  std::string err_;

  const Tensor* hf(const std::string& key) {
    const Tensor* t = st_.get("model." + key);
    if (!t) err_ = "checkpoint has no " + key;
    return t;
  }
  bool copy(const std::string& key, std::vector<uint16_t>& o) {
    const Tensor* t = hf(key);
    if (!t) return false;
    o.resize(static_cast<size_t>(t->numel()));
    for (int64_t i = 0; i < t->numel(); ++i) o[static_cast<size_t>(i)] = f16At(*t, i);
    return true;
  }
  // out = concat along axis 1 of the transposes of HF Linear weights W_k [N_k, K] -> [K, sum N_k] (model.py "w")
  bool concatT(const std::vector<std::string>& keys, std::vector<uint16_t>& o) {
    std::vector<const Tensor*> ts;
    int64_t K = -1, N = 0;
    for (const auto& k : keys) {
      const Tensor* t = hf(k);
      if (!t || t->shape.size() != 2) return err_.empty() ? (err_ = k + " is not 2-D", false) : false;
      if (K >= 0 && t->shape[1] != K) return err_ = "inner sizes differ", false;
      K = t->shape[1], N += t->shape[0];
      ts.push_back(t);
    }
    o.resize(static_cast<size_t>(K * N));
    int64_t off = 0;
    for (const Tensor* t : ts) {
      const int64_t n = t->shape[0];
      constexpr int64_t B = 64;  // blocked transpose
      for (int64_t r0 = 0; r0 < n; r0 += B)
        for (int64_t c0 = 0; c0 < K; c0 += B)
          for (int64_t r = r0; r < std::min(n, r0 + B); ++r)
            for (int64_t c = c0; c < std::min(K, c0 + B); ++c)
              o[static_cast<size_t>(c * N + off + r)] = f16At(*t, r * K + c);
      off += n;
    }
    return true;
  }
  // out = concat along axis 0 (rows) of HF tensors (the [N, K] GPU layout, "wt"; biases)
  bool concat0(const std::vector<std::string>& keys, std::vector<uint16_t>& o) {
    o.clear();
    for (const auto& k : keys) {
      std::vector<uint16_t> p;
      if (!copy(k, p)) return false;
      o.insert(o.end(), p.begin(), p.end());
    }
    return true;
  }

  // The LM head's 6-bit screening tables (phase 3 P11) = model.py cert_tables, byte for byte: per 64-value group an f16
  // scale f16(max|w| / 31) (1 when 0), codes clip(rint(w / s), -31, 31) + 32 as a little-endian 6-bit stream (12 words
  // per group); norms f32 (||w||, ||w - q s||) from exact int64 sums of squares (values in units of 2^-24), rounded up.
  // Built once for the three names (codes / scales / norms).
  std::vector<uint16_t> certCodes_, certScales_, certNorms_;
  bool cert(const std::string& which, std::vector<uint16_t>& o) {
    if (certCodes_.empty()) {
      const Tensor* t = hf("language_model.embed_tokens.weight");
      if (!t || t->shape.size() != 2 || t->shape[1] % 64 != 0) return err_.empty() ? (err_ = "embed is not [V, D]", false) : false;
      const int64_t V = t->shape[0], D = t->shape[1], G = D / 64;
      std::vector<uint32_t> codes(static_cast<size_t>(V * G * 12), 0);
      certScales_.assign(static_cast<size_t>(V * G), 0);
      std::vector<float> norms(static_cast<size_t>(V * 2));
      std::vector<double> w(64);
      for (int64_t v = 0; v < V; ++v) {
        int64_t ssw = 0, sse = 0;
        for (int64_t g = 0; g < G; ++g) {
          double amax = 0.0;
          for (int k = 0; k < 64; ++k) {
            w[k] = halfToDouble(f16At(*t, v * D + g * 64 + k));
            amax = std::max(amax, std::fabs(w[k]));
          }
          uint16_t sh = halfFromDouble(amax / 31.0);
          if ((sh & 0x7FFF) == 0) sh = 0x3C00;
          certScales_[static_cast<size_t>(v * G + g)] = sh;
          const double sd = halfToDouble(sh);
          uint32_t* cw = codes.data() + static_cast<size_t>((v * G + g) * 12);
          for (int k = 0; k < 64; ++k) {
            const double q = std::clamp(std::nearbyint(w[k] / sd), -31.0, 31.0);
            const uint32_t u = static_cast<uint32_t>(q + 32.0);
            const int bit = 6 * k, wi = bit >> 5, off = bit & 31;
            cw[wi] |= u << off;
            if (off > 26) cw[wi + 1] |= u >> (32 - off);
            const auto iw = static_cast<int64_t>(std::nearbyint(w[k] * 16777216.0));       // exact
            const auto ie = iw - static_cast<int64_t>(std::nearbyint(q * sd * 16777216.0));  // exact
            ssw += iw * iw;
            sse += ie * ie;
          }
        }
        for (int j = 0; j < 2; ++j) {
          const double n = std::sqrt(static_cast<double>(j ? sse : ssw)) * 0x1p-24;
          float f = static_cast<float>(n);
          if (static_cast<double>(f) < n) f = std::nextafter(f, INFINITY);
          norms[static_cast<size_t>(2 * v + j)] = f;
        }
      }
      certCodes_.resize(codes.size() * 2);
      std::memcpy(certCodes_.data(), codes.data(), codes.size() * 4);
      certNorms_.resize(norms.size() * 2);
      std::memcpy(certNorms_.data(), norms.data(), norms.size() * 4);
    }
    if (which == "codes") return o = certCodes_, true;
    if (which == "scales") return o = certScales_, true;
    if (which == "norms") return o = certNorms_, true;
    err_ = "unknown cert table " + which;
    return false;
  }

  bool rule(const std::string& name, std::vector<uint16_t>& o) {
    auto starts = [&](const char* p) { return name.rfind(p, 0) == 0; };
    auto ends = [&](const char* s) {
      const size_t n = std::strlen(s);
      return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
    };
    if (name == "embed") return copy("language_model.embed_tokens.weight", o);
    if (starts("embed.cert.")) return cert(name.substr(11), o);
    if (name == "lm.norm.g") return copy("language_model.norm.weight", o);
    if (name == "enc.ln_post.g") return copy("audio_tower.ln_post.weight", o);
    if (name == "enc.ln_post.b") return copy("audio_tower.ln_post.bias", o);
    if (starts("proj") && name.size() == 7) {  // proj1.w / proj2.b
      const std::string base = std::string("multi_modal_projector.linear_") + name[4];
      return name[6] == 'w' ? concatT({base + ".weight"}, o) : copy(base + ".bias", o);
    }
    if (starts("enc.conv") && (ends(".w") || ends(".b")) && name.size() == 11) {  // enc.conv1.w: [Co, Ci, kf, kt] -> [Co, kt, kf, Ci]
      const std::string base = std::string("audio_tower.conv2d") + name[8];
      if (name[10] == 'b') return copy(base + ".bias", o);
      const Tensor* t = hf(base + ".weight");
      if (!t || t->shape.size() != 4) return false;
      const int64_t Co = t->shape[0], Ci = t->shape[1], KF = t->shape[2], KT = t->shape[3];
      o.resize(static_cast<size_t>(t->numel()));
      for (int64_t a = 0; a < Co; ++a)
        for (int64_t b = 0; b < Ci; ++b)
          for (int64_t c = 0; c < KF; ++c)
            for (int64_t d = 0; d < KT; ++d)
              o[static_cast<size_t>(((a * KT + d) * KF + c) * Ci + b)] = f16At(*t, ((a * Ci + b) * KF + c) * KT + d);
      return true;
    }
    if (name == "enc.conv_out.w") {  // [1024, 480 * 16] (c * 16 + f) -> [16 * 480, 1024] (f * 480 + c)
      const Tensor* t = hf("audio_tower.conv_out.weight");
      if (!t || t->shape.size() != 2) return false;
      const int64_t D = t->shape[0], C = 480, F = t->shape[1] / C;
      o.resize(static_cast<size_t>(t->numel()));
      for (int64_t d = 0; d < D; ++d)
        for (int64_t c = 0; c < C; ++c)
          for (int64_t f = 0; f < F; ++f) o[static_cast<size_t>((f * C + c) * D + d)] = f16At(*t, d * C * F + c * F + f);
      return true;
    }
    if (starts("enc.") && name.size() > 4 && std::isdigit(static_cast<unsigned char>(name[4]))) {
      const size_t dot = name.find('.', 4);
      const std::string i = name.substr(4, dot - 4), rest = name.substr(dot + 1);
      const std::string L = "audio_tower.layers." + i + ".";
      if (rest == "qkv.w")
        return concatT({L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight", L + "self_attn.v_proj.weight"}, o);
      if (rest == "qkv.b")
        return concat0({L + "self_attn.q_proj.bias", L + "self_attn.k_proj.bias", L + "self_attn.v_proj.bias"}, o);
      static const std::map<std::string, std::string> mods{
          {"q", "self_attn.q_proj"}, {"k", "self_attn.k_proj"}, {"v", "self_attn.v_proj"}, {"o", "self_attn.out_proj"},
          {"fc1", "fc1"}, {"fc2", "fc2"}, {"ln1", "self_attn_layer_norm"}, {"ln2", "final_layer_norm"}};
      const size_t d2 = rest.rfind('.');
      auto it = mods.find(rest.substr(0, d2));
      if (it == mods.end()) return false;
      const char kind = rest.back();  // w / b / g
      if (kind == 'w') return concatT({L + it->second + ".weight"}, o);
      if (kind == 'g') return copy(L + it->second + ".weight", o);
      return copy(L + it->second + ".bias", o);
    }
    if (starts("lm.") && name.size() > 3 && std::isdigit(static_cast<unsigned char>(name[3]))) {
      const size_t dot = name.find('.', 3);
      const std::string i = name.substr(3, dot - 3), rest = name.substr(dot + 1);
      const std::string L = "language_model.layers." + i + ".";
      static const std::map<std::string, std::string> norms{{"ln1.g", "input_layernorm.weight"},
                                                            {"ln2.g", "post_attention_layernorm.weight"},
                                                            {"qn.g", "self_attn.q_norm.weight"},
                                                            {"kn.g", "self_attn.k_norm.weight"}};
      if (auto n = norms.find(rest); n != norms.end()) return copy(L + n->second, o);
      const std::string q = L + "self_attn.q_proj.weight", k = L + "self_attn.k_proj.weight",
                        v = L + "self_attn.v_proj.weight", ow = L + "self_attn.o_proj.weight",
                        g = L + "mlp.gate_proj.weight", u = L + "mlp.up_proj.weight", dn = L + "mlp.down_proj.weight";
      if (rest == "qkv.w") return concatT({q, k, v}, o);
      if (rest == "gateup.w") return concatT({g, u}, o);
      if (rest == "qkv.wt") return concat0({q, k, v}, o);
      if (rest == "gateup.wt") return concat0({g, u}, o);
      if (rest == "o.wt") return copy(ow, o);
      if (rest == "down.wt") return copy(dn, o);
      static const std::map<std::string, std::string> ws{{"q.w", "self_attn.q_proj"}, {"k.w", "self_attn.k_proj"},
                                                         {"v.w", "self_attn.v_proj"}, {"o.w", "self_attn.o_proj"},
                                                         {"gate.w", "mlp.gate_proj"}, {"up.w", "mlp.up_proj"},
                                                         {"down.w", "mlp.down_proj"}};
      if (auto w = ws.find(rest); w != ws.end()) return concatT({L + w->second + ".weight"}, o);
    }
    return false;
  }
};

std::string homeDir() {
  const char* h = std::getenv("HOME");
  return h ? h : ".";
}

std::string hfHubDir(const StoreOptions& o) {
  if (!o.hfCacheDir.empty()) return o.hfCacheDir;
  if (const char* c = std::getenv("HF_HUB_CACHE"); c && *c) return c;
  if (const char* c = std::getenv("HF_HOME"); c && *c) return std::string(c) + "/hub";
  return homeDir() + "/.cache/huggingface/hub";
}

// The marker a complete folder holds: the sha256 of the package it was built from.
std::string completeMarker() {
  auto f = qwen3asrPackageFile("package.json");
  return "package " + sha256(f.data(), f.size()) + "\n";
}

bool folderComplete(const std::string& dir) {
  std::ifstream f(dir + "/.complete");
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return s == completeMarker();
}

Expected<json::Value> package(const std::string& name) {
  if (name != "qwen3-asr-1.7b") return Status::error("unknown model '" + name + "' (available: qwen3-asr-1.7b)");
  auto f = qwen3asrPackageFile("package.json");
  if (f.empty()) return Status::error("this build has no model package for " + name);
  return json::parse(std::string_view(reinterpret_cast<const char*>(f.data()), f.size()));
}

bool fileHasSize(const std::string& p, uint64_t size) {
  std::error_code ec;
  return fs::is_regular_file(p, ec) && fs::file_size(p, ec) == size;
}

}  // namespace

std::vector<std::string> ModelStore::available() { return {"qwen3-asr-1.7b"}; }

Status ModelStore::convert(const std::string& name, const std::string& safetensors, const std::string& tokenizerJson,
                           const std::string& outDir, const StoreOptions& opts) {
  auto pkg = package(name);
  if (!pkg) return pkg.status();
  std::error_code ec;
  fs::create_directories(outDir + "/blobs", ec);
  if (ec) return Status::error("cannot create " + outDir + ": " + ec.message());
  fs::remove(outDir + "/.complete", ec);
  {  // the tokenizer is not covered by the folds' hashes: check its pinned sha256 (a modified HF cache file)
    const json::Value& want = (*pkg)["hf"]["files"]["tokenizer.json"]["sha256"];
    std::ifstream f(tokenizerJson, std::ios::binary);
    std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (want.isString() && sha256(b.data(), b.size()) != want.string)
      return Status::error(tokenizerJson + ": not the pinned tokenizer.json (sha256 differs)");
  }
  auto tok = convertTokenizerJson(tokenizerJson);
  if (!tok) return tok.status();
  LK_RETURN_IF_ERROR(writeAtomic(outDir + "/tokenizer.lktok", tok->data(), tok->size()));
  SafeTensors st;
  LK_RETURN_IF_ERROR(st.open(safetensors));
  Folder folder(st);
  json::Value manifest;
  manifest.kind = json::Value::Kind::Object;
  auto str = [](const std::string& s) {
    json::Value v;
    v.kind = json::Value::Kind::String;
    v.string = s;
    return v;
  };
  // lokinfer-text/1 (S3; the same manifest models/qwen3_asr/export.py text_manifest writes): the package's text
  // section + the speech recipe; graph aliases (prefill.gpu = generate.gpu with a media input) added below
  const json::Value& text = (*pkg)["text"];
  if (!text.isObject()) return Status::error("package has no text section (re-export models/qwen3_asr)");
  for (const auto& [k, v] : text.object)
    if (k != "graph_aliases") manifest.object[k] = v;
  manifest.object["format"] = str("lokinfer-text/1");
  manifest.object["model"] = str(name);
  manifest.object["hf"] = (*pkg)["hf"];
  manifest.object["hf"].object.erase("files");
  manifest.object["tokenizer"] = str("tokenizer.lktok");
  manifest.object["recipe"] = (*pkg)["recipe"];
  {
    auto ct = qwen3asrPackageFile(text["chat_template"].asString());
    if (ct.empty()) return Status::error("package has no " + text["chat_template"].asString());
    LK_RETURN_IF_ERROR(writeAtomic(outDir + "/" + text["chat_template"].asString(), ct.data(), ct.size()));
    if (text["e2e_options"].isString()) {  // S6: the E2E knob defaults
      auto eo = qwen3asrPackageFile(text["e2e_options"].asString());
      if (eo.empty()) return Status::error("package has no " + text["e2e_options"].asString());
      LK_RETURN_IF_ERROR(writeAtomic(outDir + "/" + text["e2e_options"].asString(), eo.data(), eo.size()));
    }
  }
  json::Value graphs;
  graphs.kind = json::Value::Kind::Object;
  size_t total = 0, done = 0;
  for (const auto& [g, info] : (*pkg)["graphs"].object) total += info["constants"].array.size();
  std::map<std::string, bool> written;  // sha256 -> done (the CPU / GPU graphs share constants)
  for (const auto& [g, info] : (*pkg)["graphs"].object) {
    const std::string skel = info["skeleton"].asString();
    auto sk = qwen3asrPackageFile(skel);
    if (sk.empty()) return Status::error("package has no " + skel);
    LK_RETURN_IF_ERROR(writeAtomic(outDir + "/" + skel, sk.data(), sk.size()));
    json::Value entry, consts;
    entry.kind = json::Value::Kind::Object;
    consts.kind = json::Value::Kind::Array;
    for (const auto& c : info["constants"].array) {
      const std::string cname = c["name"].asString(), want = c["sha256"].asString();
      const auto bytes = static_cast<uint64_t>(c["bytes"].asInt());
      const std::string blob = "blobs/" + want;
      consts.array.push_back(str(blob));
      ++done;
      if (written.count(want) || fileHasSize(outDir + "/" + blob, bytes)) {  // written atomically: complete if present
        written[want] = true;
        continue;
      }
      std::vector<uint16_t> data;
      if (const json::Value& lit = (*pkg)["literals"][cname]; lit.isObject()) {
        auto f = qwen3asrPackageFile(lit["file"].asString());
        data.assign(reinterpret_cast<const uint16_t*>(f.data()), reinterpret_cast<const uint16_t*>(f.data() + f.size()));
      } else {
        auto d = folder.fold(cname);
        if (!d) return d.status();
        data = d.take();
      }
      const size_t n = data.size() * 2;
      if (n != bytes) return Status::error("fold of " + cname + ": " + std::to_string(n) + " bytes, expected " + std::to_string(bytes));
      const std::string got = sha256(data.data(), n);
      if (got != want) return Status::error("fold of " + cname + " differs from the pinned result (sha256 " + got + ")");
      LK_RETURN_IF_ERROR(writeAtomic(outDir + "/" + blob, data.data(), n));
      written[want] = true;
      if (opts.onProgress) opts.onProgress(StoreProgress{"convert", done, total});
    }
    entry.object["skeleton"] = str(skel);
    entry.object["constants"] = consts;
    graphs.object[g] = entry;
  }
  for (const auto& [alias, a] : text["graph_aliases"].object) {
    const auto it = graphs.object.find(a["graph"].asString());
    if (it == graphs.object.end()) continue;
    json::Value e = it->second;
    e.object["inputs"] = a["inputs"];
    graphs.object[alias] = e;
  }
  manifest.object["graphs"] = graphs;
  const std::string m = json::dump(manifest);
  LK_RETURN_IF_ERROR(writeAtomic(outDir + "/manifest.json", m.data(), m.size()));
  const std::string mark = completeMarker();
  return writeAtomic(outDir + "/.complete", mark.data(), mark.size());
}

Expected<std::string> ModelStore::ensure(const std::string& name, const StoreOptions& opts) {
  auto pkg = package(name);
  if (!pkg) return pkg.status();
  const std::string cache = opts.cacheDir.empty() ? homeDir() + "/.cache/lokinfer" : opts.cacheDir;
  const std::string dir = cache + "/models/" + name;
  if (folderComplete(dir)) return dir;
  std::error_code ec;
  fs::create_directories(cache + "/models", ec);
  // one converter at a time per model (another process may be building it right now)
  const std::string lockPath = dir + ".lock";
  const int lock = ::open(lockPath.c_str(), O_CREAT | O_RDWR, 0644);
  if (lock < 0) return Status::error("cannot open " + lockPath);
  flock(lock, LOCK_EX);
  struct Unlock {
    int fd;
    ~Unlock() { flock(fd, LOCK_UN), ::close(fd); }
  } unlock{lock};
  if (folderComplete(dir)) return dir;  // built while we waited
  const json::Value& hf = (*pkg)["hf"];
  const std::string id = hf["id"].asString(), rev = hf["revision"].asString();
  std::string repo;  // the HF cache folder: models--<org>--<name>
  for (char ch : id) repo += ch == '/' ? std::string("--") : std::string(1, ch);
  const std::string snap = hfHubDir(opts) + "/models--" + repo + "/snapshots/" + rev + "/";
  std::map<std::string, std::string> src;
  for (const auto& [f, info] : hf["files"].object) {
    const auto size = static_cast<uint64_t>(info["size"].asInt());
    if (fileHasSize(snap + f, size)) {  // the HF cache (size check; the folds' hashes check the content)
      src[f] = snap + f;
      continue;
    }
    const std::string dl = cache + "/downloads/" + info["sha256"].asString();
    if (!fileHasSize(dl, size)) {
      if (opts.offline)
        return Status::error(name + ": " + f + " is not in the Hugging Face cache (" + snap + ") and --offline is set");
      fs::create_directories(cache + "/downloads", ec);
      const std::string url = "https://huggingface.co/" + id + "/resolve/" + rev + "/" + f;
      LK_RETURN_IF_ERROR(downloadFile(url, dl, size, info["sha256"].asString(), [&](uint64_t d, uint64_t t) {
        if (opts.onProgress) opts.onProgress(StoreProgress{"download " + f, d, t});
      }));
    }
    src[f] = dl;
  }
  LK_RETURN_IF_ERROR(convert(name, src["model.safetensors"], src["tokenizer.json"], dir, opts));
  for (const auto& [f, p] : src)  // the converted folder replaces our own downloads (not the HF cache's files)
    if (p.rfind(cache + "/downloads/", 0) == 0) fs::remove(p, ec);
  return dir;
}

}  // namespace lk::speech
