// docs/impl-notes/beating-llama-cpp.md section 3: llama.cpp's K-quant / Q8_0 matmuls (Q4_K, Q5_K, Q6_K, Q8_0 weights x
// f32 activations, as ggml-metal-ops.cpp ggml_metal_op_mul_mat_impl dispatches them for ne11 = M on an M2-class GPU:
// simdgroup matrices, no Metal 4 tensor path) vs ours (f16_gpu.cpp runGemmQ8NoRes = gemm_q4k / q5k / q6k / q80_opt with
// the prepareQBits(41 / 51 / 61 / 80) defaults) on the Qwen3.8 27B projection shapes at M = 1 / 16 / 128 / 512 / 2048.
//
// llama.cpp's choice (baseline master 3c7ab9a: ggml-metal-common.cpp + ggml-metal-device.cpp + ggml-metal-ops.cpp):
// - M = 1: ggml_metal_op_mul_mat_mv, kernel_mul_mv_<t>_f32 (nsg / nr0: q4_K 2 / 2, q5_K 2 / 1, q6_K 2 / 2, q8_0 4 / 2
//   with 32 nr0 floats of threadgroup memory); constants 600.. {nsg, -, ne12, r2, r3, split = false}; grid ceil(N /
//   (nr0 nsg)) (q8_0: ceil(N / nr0)) x M, threads 32 x nsg.
// - ggml_metal_op_mul_mat_use_mma (rows_min q4_K 3, else 2 <= M <= 16) comes first: kernel_mul_mv_mma_<t>_f32_nt<NT>_rt<RT>
//   (RT 2 above 8 rows; kind: q5_K its own kernel, q8_0 at RT 1 the block kernel, else the generic one), K step 64 (q8_0 at
//   RT 1: 32), NSG = 8 (N > 6144) / 16 / 32 (N <= 64) halved to K / step, NT = 4 halved to min(16384 / (NSG RT 256),
//   N / 1024), NSG halved while the pipeline's max threads < NSG 32; constants 2300.. {nsg, ne12, r2, r3, ne00 = K for
//   the specialized kinds else 0, add = false}; threadgroup memory NSG NT RT 256 B; grid ceil(N / 8NT) x ceil(M / 8RT),
//   threads 32 x NSG. (mul_mv_ext covers K-quants at 4..8 rows only, after the MMA test: it never runs here.)
// - else M > 8: kernel_mul_mm_<t>_f32 (64 x 32 tile, 4 simdgroups), constants 700.. {bc_inp, bc_out, 1, 1, 1, 1},
//   threadgroup memory 6144 (8192 with bc_out); grid ceil(M / 32) x ceil(N / 64), threads 32 x 4.
// Ours (defaults; the M2 has no Apple10 tensor kernels):
// - M = 1: encodeGemvQ8, lk_<p>_gemv_ks_4x4s (K-quants: f16.q4k_gemv / q5k_gemv / q6k_gemv default "4x4s") or
//   lk_q80_gemv_ks_8x1 (Q8_0), params {k, n, has_res}; ceil(N / R) threadgroups of SG x 32
// - 2 <= M <= 16: encodeFewRowsQ8, lk_<p>_gemm_fr_<NT>x<RT>_hd (K-quants: f16.qk_fr_sn = 1, the subnormal decode) /
//   lk_q80_gemm_fr_<NT>x<RT> (NSG / NT rule as in f16_gpu.cpp), params {m, n, k, nsg, has_res}
// - M <= 1024 (f16.q8_direct_max_rows): encodeGemmQ8, lk_<p>_gemm_64x64x32_2x2 when M >= 64 and the 64-tile grid >= 128,
//   else lk_<p>_gemm_32x32x32_2x2; function constant 40 when M % BM == N % BN == 0
// - above: lk_f16_dequant_<p> into an f16 [N, K] scratch + lk_f16o_gemm_64x64_nt / 32x32_nt (constant 41 when aligned);
//   both dispatches timed together
// --alts adds alternatives (other GEMV shapes, other few-row NT / non-_hd, other direct tiles, the other side of the
// direct / dequant switch).
//
// Weights: random but valid llama.cpp blocks (block_q4_K 144 B, block_q5_K 176 B, block_q6_K 210 B per 256 values,
// block_q8_0 34 B per 32), converted on the CPU to our planar layouts as models/llama3/gguf.py does (planar_q4_k: q
// nibbles u8 [N, K / 2] + meta [N, K / 256 * 20]; planar_q5_k: q + h 5th bits [N, K / 8] + meta; planar_q6_k: q + h
// 2-bit highs [N, K / 4] + meta; split_q8_0: q i8 [N, K] + d f16 [N, K / 32]); kernel buffers x 0, q 1, sc 2, bi 3, out
// 4, res 5 with (sc, bi) = (meta, meta) / (h, meta) / (h, meta) / (d, d). Activations f16-representable (f32 for
// llama.cpp). Checked once per (shape, M) before timing: llama.cpp and every variant of ours against a CPU reference (the
// weights decoded from the llama.cpp blocks) on up to 3 rows (2e-2 of max |ref|), every variant of ours against
// llama.cpp's output on all M x N values (2e-2 of max |llama|); a failure aborts. Timing: cold weights (distinct copies
// >= 256 MB per side, rotated per dispatch), variants alternating in each round, serial dispatches, GPU timestamps,
// median of 7 rounds (5 at M >= 2048).
//
// args: llama metallib (mul_mv.metal + mul_mv_mma.metal + mul_mm.metal), lokinfer metallib, format (q4k | q5k | q6k |
//       q80), [NxK | all], [M[,M...] | all] [--check-only] [--alts]
import Foundation
import Metal

var argv = CommandLine.arguments
let checkOnly = argv.contains("--check-only"), withAlts = argv.contains("--alts")
argv.removeAll { $0.hasPrefix("--") }
guard argv.count >= 4 else {
  print("usage: mm_qk_vs_llama <llama.metallib> <lokinfer.metallib> <q4k|q5k|q6k|q80> [NxK|all] [M[,M...]|all] [--check-only] [--alts]")
  exit(2)
}
let dev = MTLCreateSystemDefaultDevice()!
let llamaLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: argv[1]))
let ourLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: argv[2]))
let fmt = argv[3]
guard ["q4k", "q5k", "q6k", "q80"].contains(fmt) else { fatalError("format must be q4k, q5k, q6k or q80") }
let onlyShape = argv.count > 4 && argv[4] != "all" ? argv[4] : nil
let onlyM: Set<Int>? = argv.count > 5 && argv[5] != "all" ? Set(argv[5].split(separator: ",").map { Int($0)! }) : nil
let queue = dev.makeCommandQueue()!

// ---- format tables ----
let isQ80 = fmt == "q80"
let tname = ["q4k": "q4_K", "q5k": "q5_K", "q6k": "q6_K", "q80": "q8_0"][fmt]!
let blkVals = isQ80 ? 32 : 256
let blkBytes = ["q4k": 144, "q5k": 176, "q6k": 210, "q80": 34][fmt]!
let mvNsg = isQ80 ? 4 : 2                     // N_SG_<T>
let mvNr0 = fmt == "q5k" ? 1 : 2              // N_R0_<T>
let mvSmem = isQ80 ? 32 * 4 * 2 : 0           // q8_0: 32 sizeof(float) N_R0_Q8_0
let mmaRowsMin = fmt == "q4k" ? 3 : 2          // ggml_metal_mul_mv_mma_rows_min
let P = "lk_\(fmt)_"

struct MvArgs {  // ggml_metal_kargs_mul_mv
  var ne00: Int32, ne01: Int32, ne02: Int32
  var nb00: UInt64, nb01: UInt64, nb02: UInt64, nb03: UInt64
  var ne10: Int32, ne11: Int32, ne12: Int32
  var nb10: UInt64, nb11: UInt64, nb12: UInt64, nb13: UInt64
  var ne0: Int32, ne1: Int32, nr0: Int32
  var r2: Int16, r3: Int16
}
struct MvExtArgs {  // ggml_metal_kargs_mul_mv_ext (the MMA kernels' args)
  var ne00: Int32, ne01: Int32, ne02: Int32
  var nb00: UInt64, nb01: UInt64, nb02: UInt64, nb03: UInt64
  var ne10: Int32, ne11: Int32, ne12: Int32
  var nb10: UInt64, nb11: UInt64, nb12: UInt64, nb13: UInt64
  var ne0: Int32, ne1: Int32
  var r2: Int16, r3: Int16
}
struct MmArgs {  // ggml_metal_kargs_mul_mm
  var ne00: Int32, ne02: Int32
  var nb01: UInt64, nb02: UInt64, nb03: UInt64
  var ne12: Int32
  var nb10: UInt64, nb11: UInt64, nb12: UInt64, nb13: UInt64
  var ne0: Int32, ne1: Int32
  var r2: Int16, r3: Int16
}
struct GemmParams {  // LkF16oGemmParams
  var m: Int32, n: Int32, k: Int32, lda: Int32, ldb: Int32, ldd: Int32, ldr: Int32, tilesN: Int32, tilesM: Int32,
      swizzleLog: Int32, kIters: Int32
  var hasBias: UInt32 = 0, act: UInt32 = 0, hasRes: UInt32 = 0, hasClamp: UInt32 = 0
  var lim: Float = 0
  var shiftM: UInt32 = 0
}
struct FrParams { var m: UInt32, n: UInt32, k: UInt32, nsg: UInt32, hasRes: UInt32 }  // LkF16oFrParams
struct GemvParams { var k: UInt32, n: UInt32, hasRes: UInt32 }  // LkQ8GemvParams
struct DqParams { var n: UInt32, k: UInt32, transpose: UInt32 }  // LkQkDequantParams / LkF16DequantQ8Params

func fn(_ lib: MTLLibrary, _ name: String, _ setup: (MTLFunctionConstantValues) -> Void = { _ in }) -> MTLComputePipelineState {
  let fc = MTLFunctionConstantValues()
  setup(fc)
  guard let f = try? lib.makeFunction(name: name, constantValues: fc) else { fatalError("missing kernel \(name)") }
  return try! dev.makeComputePipelineState(function: f)
}
func ours(_ name: String, aligned: Int? = nil) -> MTLComputePipelineState {  // aligned: function constant index (40 / 41)
  fn(ourLib, name) { fc in
    if let i = aligned { var t = true; fc.setConstantValue(&t, type: .bool, index: i) }
  }
}
let llamaMv = fn(llamaLib, "kernel_mul_mv_\(tname)_f32") { fc in
  var s = Int16(mvNsg), one: Int16 = 1, split = false
  fc.setConstantValue(&s, type: .short, index: 600)
  fc.setConstantValue(&one, type: .short, index: 602)
  fc.setConstantValue(&one, type: .short, index: 603)
  fc.setConstantValue(&one, type: .short, index: 604)
  fc.setConstantValue(&split, type: .bool, index: 605)
}
var llamaMma: [String: MTLComputePipelineState] = [:]
func llamaMmaPso(nt: Int, rt: Int, nsg: Int, ne00: Int) -> MTLComputePipelineState {
  let key = "\(nt)_\(rt)_\(nsg)_\(ne00)"
  if let p = llamaMma[key] { return p }
  let p = fn(llamaLib, "kernel_mul_mv_mma_\(tname)_f32_nt\(nt)_rt\(rt)") { fc in
    var s = Int16(nsg), one: Int16 = 1, k = Int32(ne00), add = false
    fc.setConstantValue(&s, type: .short, index: 2300)
    fc.setConstantValue(&one, type: .short, index: 2301)
    fc.setConstantValue(&one, type: .short, index: 2302)
    fc.setConstantValue(&one, type: .short, index: 2303)
    fc.setConstantValue(&k, type: .int, index: 2304)
    fc.setConstantValue(&add, type: .bool, index: 2305)
  }
  llamaMma[key] = p
  return p
}
func llamaMmPso(bcOut: Bool) -> MTLComputePipelineState {
  fn(llamaLib, "kernel_mul_mm_\(tname)_f32") { fc in
    var bci = false, bco = bcOut, one: Int16 = 1
    fc.setConstantValue(&bci, type: .bool, index: 700)
    fc.setConstantValue(&bco, type: .bool, index: 701)
    for i in 702...705 { fc.setConstantValue(&one, type: .short, index: i) }
  }
}
let llamaMm = [false: llamaMmPso(bcOut: false), true: llamaMmPso(bcOut: true)]
let dequantPso = ours("lk_f16_dequant_\(fmt)")

// Qwen3.8 27B projections (N x K) and rows
let shapes: [(String, Int, Int)] = [("gate", 17408, 5120), ("down", 5120, 17408), ("qkv", 10240, 5120), ("q", 6144, 5120),
                                    ("out", 5120, 6144), ("k", 1024, 5120)]
let ms = [1, 16, 128, 512, 2048] + (onlyM ?? []).filter { ![1, 16, 128, 512, 2048].contains($0) }.sorted()

func f16bits(_ f: Float) -> UInt16 { Float16(f).bitPattern }
func f32(_ h: UInt16) -> Float { Float(Float16(bitPattern: h)) }
struct Rng {
  var s: UInt64
  mutating func next() -> UInt64 {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17
    return s
  }
  mutating func unit() -> Float { Float(next() & 0xffffff) / Float(0xffffff) }
}

// one timed unit: a list of dispatches on weight copy c
struct Step {
  let pso: MTLComputePipelineState
  let grid: MTLSize
  let threads: MTLSize
  var perThread = false  // dispatchThreads (lokinfer's g.dispatch) instead of dispatchThreadgroups
  var smem = 0
  let bind: (MTLComputeCommandEncoder, Int) -> Void
}
struct Variant {
  let name: String
  let llama: Bool  // output f32 (llama.cpp) or f16 (ours)
  let copies: Int
  let steps: [Step]
}

func gpuRun(_ v: Variant, reps: Int, first: Int = 0) -> Double {
  let cb = queue.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder(dispatchType: .serial)!
  for r in 0..<reps {
    for s in v.steps {
      e.setComputePipelineState(s.pso)
      s.bind(e, (first + r) % v.copies)
      if s.smem > 0 { e.setThreadgroupMemoryLength(s.smem, index: 0) }
      if s.perThread { e.dispatchThreads(s.grid, threadsPerThreadgroup: s.threads) }
      else { e.dispatchThreadgroups(s.grid, threadsPerThreadgroup: s.threads) }
    }
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if let err = cb.error { fatalError("\(v.name): \(err)") }
  return (cb.gpuEndTime - cb.gpuStartTime) / Double(reps) * 1e6
}

// ---- block decode (ggml-quants.c dequantize_row_*): values in natural order + per-value scale terms ----
// q4k / q5k: w = d sc[j / 32] v - dmin m[j / 32]; q6k: w = d sc[j / 16] (v - 32); q80: w = d v (v signed)
struct Blk {
  var v = [Int32](repeating: 0, count: 256)
  var sc = [Int32](repeating: 0, count: 16)
  var mn = [Int32](repeating: 0, count: 8)
  var d: UInt16 = 0, dmin: UInt16 = 0
}
func decode(_ b: UnsafePointer<UInt8>, _ o: inout Blk) {
  func h16(_ p: UnsafePointer<UInt8>) -> UInt16 { UInt16(p[0]) | UInt16(p[1]) << 8 }
  switch fmt {
  case "q80":
    o.d = h16(b)
    for j in 0..<32 { o.v[j] = Int32(Int8(bitPattern: b[2 + j])) }
  case "q6k":
    let ql = b, qh = b + 128, sc = b + 192
    o.d = h16(b + 208)
    for j in 0..<16 { o.sc[j] = Int32(Int8(bitPattern: sc[j])) }
    for h in 0..<2 {
      for l in 0..<32 {
        let a = ql[64 * h + l], c = ql[64 * h + 32 + l], q = qh[32 * h + l]
        o.v[128 * h + l] = Int32((a & 0xf) | ((q & 3) << 4))
        o.v[128 * h + 32 + l] = Int32((c & 0xf) | (((q >> 2) & 3) << 4))
        o.v[128 * h + 64 + l] = Int32((a >> 4) | (((q >> 4) & 3) << 4))
        o.v[128 * h + 96 + l] = Int32((c >> 4) | (((q >> 6) & 3) << 4))
      }
    }
  default:  // q4k / q5k: d, dmin, scales[12], (q5k: qh[32]), qs[128]
    o.d = h16(b); o.dmin = h16(b + 2)
    let s = b + 4
    for j in 0..<4 {
      o.sc[j] = Int32(s[j] & 63); o.mn[j] = Int32(s[j + 4] & 63)
      o.sc[j + 4] = Int32((s[j + 8] & 0xf) | ((s[j] >> 6) << 4))
      o.mn[j + 4] = Int32((s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4))
    }
    let q5 = fmt == "q5k", qh = b + 16, qs = b + (q5 ? 48 : 16)
    for c in 0..<4 {
      for l in 0..<32 {
        let byte = qs[32 * c + l]
        var lo = Int32(byte & 0xf), hi = Int32(byte >> 4)
        if q5 {
          lo |= Int32((qh[l] >> UInt8(2 * c)) & 1) << 4
          hi |= Int32((qh[l] >> UInt8(2 * c + 1)) & 1) << 4
        }
        o.v[64 * c + l] = lo; o.v[64 * c + 32 + l] = hi
      }
    }
  }
}
func weight(_ o: Blk, _ j: Int) -> Float {  // exact in f32 (as in the kernels and gguf.py)
  switch fmt {
  case "q80": return f32(o.d) * Float(o.v[j])
  case "q6k": return (f32(o.d) * Float(o.sc[j / 16])) * Float(o.v[j] - 32)
  default: return (f32(o.d) * Float(o.sc[j / 32])) * Float(o.v[j]) - f32(o.dmin) * Float(o.mn[j / 32])
  }
}

var table: [String] = []
let t0 = Date()
print("\(tname) matmul, llama.cpp 3c7ab9a vs ours (\(dev.name)); GPU us per call, cold weights, median of 7 rounds (5 at M >= 2048)" +
      (checkOnly ? " -- check only" : ""))

for (label, n, k) in shapes {
  if let o = onlyShape, o != "\(n)x\(k)" { continue }
  let nb = k / blkVals, llRow = nb * blkBytes, llBytes = n * llRow
  // our planes: q [N, K / 2] (q80: i8 [N, K]), A (h / meta / d), B (meta, or = A)
  let qBytes = isQ80 ? n * k : n * k / 2
  let aBytes = fmt == "q5k" ? n * k / 8 : fmt == "q6k" ? n * k / 4 : isQ80 ? n * k / 16 : n * (k / 256) * 20
  let bBytes = fmt == "q5k" || fmt == "q6k" ? n * (k / 256) * 20 : 0
  func up(_ x: Int) -> Int { (x + 4095) / 4096 * 4096 }
  let offA = up(qBytes), offB = fmt == "q5k" || fmt == "q6k" ? offA + up(aBytes) : offA
  let ourBytes = offB + (bBytes > 0 ? bBytes : aBytes)
  let ourPayload = qBytes + aBytes + bBytes
  func copiesFor(_ b: Int) -> Int { b >= (256 << 20) ? 1 : max(2, ((256 << 20) + b - 1) / b) }
  let llCopies = copiesFor(llBytes), ourCopies = copiesFor(ourBytes)

  // ---- random valid llama.cpp blocks ----
  let llW = dev.makeBuffer(length: llBytes, options: .storageModeShared)!
  let lb = llW.contents().bindMemory(to: UInt8.self, capacity: llBytes)
  DispatchQueue.concurrentPerform(iterations: n) { row in
    var rng = Rng(s: 0x9e3779b97f4a7c15 ^ UInt64(row &* 2654435761 &+ n &* 131 &+ k))
    for b in 0..<nb {
      let p = lb + row * llRow + b * blkBytes
      var i = 0
      while i + 8 <= blkBytes { var r = rng.next(); memcpy(p + i, &r, 8); i += 8 }
      while i < blkBytes { p[i] = UInt8(truncatingIfNeeded: rng.next()); i += 1 }
      func put(_ off: Int, _ f: Float) { let h = f16bits(f); p[off] = UInt8(h & 0xff); p[off + 1] = UInt8(h >> 8) }
      switch fmt {
      case "q80": put(0, (rng.unit() * 0.009 + 0.001) * (rng.next() & 1 == 0 ? 1 : -1))
      case "q6k":
        for j in 0..<16 { p[192 + j] = UInt8(bitPattern: Int8(Int(rng.next() % 128) - 64)) }
        put(208, rng.unit() * 3e-4 + 1e-4)
      default: put(0, rng.unit() * 3e-4 + 1e-4); put(2, rng.unit() * 3e-4 + 1e-4)
      }
    }
  }
  // ---- our planar layout (models/llama3/gguf.py planar_q4_k / planar_q5_k / planar_q6_k, split_q8_0) ----
  let ourW = dev.makeBuffer(length: ourBytes, options: .storageModeShared)!
  let ob = ourW.contents().bindMemory(to: UInt8.self, capacity: ourBytes)
  DispatchQueue.concurrentPerform(iterations: n) { row in
    var o = Blk()
    for b in 0..<nb {
      decode(lb + row * llRow + b * blkBytes, &o)
      let k0 = b * blkVals
      if isQ80 {
        for j in 0..<32 { ob[row * k + k0 + j] = UInt8(bitPattern: Int8(o.v[j])) }
        let s = ob + offA + (row * nb + b) * 2
        s[0] = UInt8(o.d & 0xff); s[1] = UInt8(o.d >> 8)
        continue
      }
      let q = ob + row * (k / 2) + k0 / 2
      for i in 0..<128 { q[i] = UInt8((o.v[2 * i] & 0xf) | ((o.v[2 * i + 1] & 0xf) << 4)) }
      let meta = ob + (fmt == "q4k" ? offA : offB) + row * (k / 256) * 20 + b * 20
      if fmt == "q6k" {
        for j in 0..<16 { meta[j] = UInt8(bitPattern: Int8(o.sc[j])) }
        meta[16] = UInt8(o.d & 0xff); meta[17] = UInt8(o.d >> 8); meta[18] = 0; meta[19] = 0
        let h = ob + offA + row * (k / 4) + k0 / 4
        for j in 0..<64 {
          var x: Int32 = 0
          for t in 0..<4 { x |= ((o.v[4 * j + t] >> 4) & 3) << Int32(2 * t) }
          h[j] = UInt8(x)
        }
      } else {
        meta[0] = UInt8(o.d & 0xff); meta[1] = UInt8(o.d >> 8); meta[2] = UInt8(o.dmin & 0xff); meta[3] = UInt8(o.dmin >> 8)
        for j in 0..<8 { meta[4 + 2 * j] = UInt8(o.sc[j]); meta[5 + 2 * j] = UInt8(o.mn[j]) }
        if fmt == "q5k" {
          let h = ob + offA + row * (k / 8) + k0 / 8
          for j in 0..<32 {
            var x: Int32 = 0
            for t in 0..<8 { x |= ((o.v[8 * j + t] >> 4) & 1) << Int32(t) }
            h[j] = UInt8(x)
          }
        }
      }
    }
  }
  func copiesOf(_ m: MTLBuffer, _ len: Int, _ c: Int) -> [MTLBuffer] {
    [m] + (1..<c).map { _ in dev.makeBuffer(bytes: m.contents(), length: len, options: .storageModeShared)! }
  }
  let llWs = copiesOf(llW, llBytes, checkOnly ? 1 : llCopies), ourWs = copiesOf(ourW, ourBytes, checkOnly ? 1 : ourCopies)
  let llC = llWs.count, ourC = ourWs.count
  let scratch = dev.makeBuffer(length: n * k * 2, options: .storageModePrivate)!  // the op's f16 [N, K] scratch

  for m in ms {
    if let o = onlyM, !o.contains(m) { continue }
    if m > 1 && m < mmaRowsMin { fatalError("M = \(m): llama.cpp's mul_mv_ext / mat-vec path for 2 .. \(mmaRowsMin - 1) rows is not mirrored here") }
    var rng = Rng(s: 0x1234567 ^ UInt64(m * 7919 + n))
    let xh = dev.makeBuffer(length: m * k * 2, options: .storageModeShared)!
    let xf = dev.makeBuffer(length: m * k * 4, options: .storageModeShared)!
    let xhp = xh.contents().bindMemory(to: UInt16.self, capacity: m * k), xfp = xf.contents().bindMemory(to: Float.self, capacity: m * k)
    for i in 0..<(m * k) {
      xhp[i] = f16bits(Float(rng.next() & 0xffff) / 32767.5 - 1.0)
      xfp[i] = f32(xhp[i])
    }
    let outL = dev.makeBuffer(length: m * n * 4, options: .storageModeShared)!
    let outO = dev.makeBuffer(length: m * n * 2, options: .storageModeShared)!
    var vs: [Variant] = []

    // ---- llama.cpp ----
    if m == 1 {  // ggml_metal_op_mul_mat_mv
      var a = MvArgs(ne00: Int32(k), ne01: Int32(n), ne02: 1, nb00: UInt64(blkBytes), nb01: UInt64(llRow), nb02: UInt64(llBytes),
                     nb03: UInt64(llBytes), ne10: Int32(k), ne11: Int32(m), ne12: 1, nb10: 4, nb11: UInt64(k * 4),
                     nb12: UInt64(k * 4 * m), nb13: UInt64(k * 4 * m), ne0: Int32(n), ne1: Int32(m), nr0: Int32(mvNr0), r2: 1, r3: 1)
      let rows = isQ80 ? mvNr0 : mvNr0 * mvNsg
      vs.append(Variant(name: "mul_mv_\(tname) nsg\(mvNsg) nr0 \(mvNr0)", llama: true, copies: llC, steps: [
        Step(pso: llamaMv, grid: MTLSize(width: (n + rows - 1) / rows, height: m, depth: 1),
             threads: MTLSize(width: 32, height: mvNsg, depth: 1), smem: mvSmem, bind: { e, c in
          e.setBytes(&a, length: MemoryLayout<MvArgs>.stride, index: 0)
          e.setBuffer(llWs[c], offset: 0, index: 1); e.setBuffer(xf, offset: 0, index: 2); e.setBuffer(outL, offset: 0, index: 3)
        })]))
    } else if m <= 16 {  // ggml_metal_op_mul_mat_mma
      let rt = m > 8 ? 2 : 1
      let specialized = fmt == "q5k" || (isQ80 && rt == 1)
      let kstep = isQ80 && rt == 1 ? 32 : 64
      var nsg = n <= 64 ? 32 : n <= 6144 ? 16 : 8
      while nsg > 1 && nsg > k / kstep { nsg /= 2 }
      let ntSmem = 16384 / (nsg * rt * 256), ntRows = n / (128 * 8)
      var nt = 4
      while nt > 1 && nt > min(ntSmem, ntRows) { nt /= 2 }
      var pso = llamaMmaPso(nt: nt, rt: rt, nsg: nsg, ne00: specialized ? k : 0)
      while nsg > 1 && pso.maxTotalThreadsPerThreadgroup < nsg * 32 { nsg /= 2; pso = llamaMmaPso(nt: nt, rt: rt, nsg: nsg, ne00: specialized ? k : 0) }
      var a = MvExtArgs(ne00: Int32(k), ne01: Int32(n), ne02: 1, nb00: UInt64(blkBytes), nb01: UInt64(llRow), nb02: UInt64(llBytes),
                        nb03: UInt64(llBytes), ne10: Int32(k), ne11: Int32(m), ne12: 1, nb10: 4, nb11: UInt64(k * 4),
                        nb12: UInt64(k * 4 * m), nb13: UInt64(k * 4 * m), ne0: Int32(n), ne1: Int32(m), r2: 1, r3: 1)
      vs.append(Variant(name: "mv_mma_\(tname) nt\(nt)_rt\(rt) nsg\(nsg)", llama: true, copies: llC, steps: [
        Step(pso: pso, grid: MTLSize(width: (n + 8 * nt - 1) / (8 * nt), height: (m + 8 * rt - 1) / (8 * rt), depth: 1),
             threads: MTLSize(width: 32, height: nsg, depth: 1), smem: nsg * nt * rt * 256, bind: { e, c in
          e.setBytes(&a, length: MemoryLayout<MvExtArgs>.stride, index: 0)
          e.setBuffer(llWs[c], offset: 0, index: 1); e.setBuffer(xf, offset: 0, index: 2)
          e.setBuffer(outL, offset: 0, index: 3); e.setBuffer(outL, offset: 0, index: 4)
        })]))
    } else {  // ne11 > 8: kernel_mul_mm (ggml_metal_op_mul_mat_use_mm)
      let bco = n % 64 != 0 || m % 32 != 0
      var a = MmArgs(ne00: Int32(k), ne02: 1, nb01: UInt64(llRow), nb02: UInt64(llBytes), nb03: UInt64(llBytes), ne12: 1,
                     nb10: 4, nb11: UInt64(k * 4), nb12: UInt64(k * 4 * m), nb13: UInt64(k * 4 * m), ne0: Int32(n), ne1: Int32(m), r2: 1, r3: 1)
      vs.append(Variant(name: "mul_mm_\(tname) 64x32" + (bco ? " bco" : ""), llama: true, copies: llC, steps: [
        Step(pso: llamaMm[bco]!, grid: MTLSize(width: (m + 31) / 32, height: (n + 63) / 64, depth: 1),
             threads: MTLSize(width: 32, height: 4, depth: 1), smem: bco ? 8192 : 6144, bind: { e, c in
          e.setBytes(&a, length: MemoryLayout<MmArgs>.stride, index: 0)
          e.setBuffer(llWs[c], offset: 0, index: 1); e.setBuffer(xf, offset: 0, index: 2); e.setBuffer(outL, offset: 0, index: 3)
        })]))
    }

    // ---- ours ----
    func bindQ(_ e: MTLComputeCommandEncoder, _ c: Int) {  // x 0, q 1, sc 2, bi 3, out 4, res 5 (= out)
      e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(ourWs[c], offset: 0, index: 1)
      e.setBuffer(ourWs[c], offset: offA, index: 2); e.setBuffer(ourWs[c], offset: offB, index: 3)
      e.setBuffer(outO, offset: 0, index: 4); e.setBuffer(outO, offset: 0, index: 5)
    }
    func gemv(_ shape: String) -> Variant {  // encodeGemvQ8
      let parts = shape.filter { $0.isNumber || $0 == "x" }.split(separator: "x")
      let sg = Int(parts[0])!, r = Int(parts[1])!
      var p = GemvParams(k: UInt32(k), n: UInt32(n), hasRes: 0)
      return Variant(name: "gemv_ks_\(shape)", llama: false, copies: ourC, steps: [
        Step(pso: ours(P + "gemv_ks_" + shape), grid: MTLSize(width: (n + r - 1) / r, height: 1, depth: 1),
             threads: MTLSize(width: sg * 32, height: 1, depth: 1), bind: { e, c in
          bindQ(e, c); e.setBytes(&p, length: MemoryLayout<GemvParams>.stride, index: 6)
        })])
    }
    func fewRows(nt forcedNt: Int?, hd: Bool) -> Variant {  // encodeFewRowsQ8 (frNtMax2 = 4)
      let rt = m > 8 ? 2 : 1
      var nsg = n <= 6144 ? 16 : 8
      while nsg > 1 && nsg > k / 64 { nsg /= 2 }
      var nt = 4
      if let f = forcedNt { nt = f } else { while nt > 1 && (nsg * nt * rt > 64 || n / (8 * nt) < 128) { nt /= 2 } }
      while nsg > 1 && nsg * nt * rt > 64 { nsg /= 2 }
      var p = FrParams(m: UInt32(m), n: UInt32(n), k: UInt32(k), nsg: UInt32(nsg), hasRes: 0)
      let name = P + "gemm_fr_\(nt)x\(rt)" + (hd ? "_hd" : "")
      let pso = ours(name)
      if pso.maxTotalThreadsPerThreadgroup < nsg * 32 { print("WARNING: \(name) max threads \(pso.maxTotalThreadsPerThreadgroup) < \(nsg * 32): lokinfer's threadgroupFits would skip it") }
      return Variant(name: "fr_\(nt)x\(rt)\(hd ? "_hd" : "") nsg\(nsg)", llama: false, copies: ourC, steps: [
        Step(pso: pso, grid: MTLSize(width: (n + 8 * nt - 1) / (8 * nt), height: (m + 8 * rt - 1) / (8 * rt), depth: 1),
             threads: MTLSize(width: nsg * 32, height: 1, depth: 1), bind: { e, c in
          bindQ(e, c); e.setBytes(&p, length: MemoryLayout<FrParams>.stride, index: 6)
        })])
    }
    func direct(bm: Int, bn: Int, wm: Int, wn: Int) -> Variant {  // encodeGemmQ8 (bk 32, no swizzle, no _hd for these formats)
      let tn = (n + bn - 1) / bn, tm = (m + bm - 1) / bm, al = m % bm == 0 && n % bn == 0
      var p = GemmParams(m: Int32(m), n: Int32(n), k: Int32(k), lda: Int32(k), ldb: Int32(k), ldd: Int32(n), ldr: Int32(n),
                         tilesN: Int32(tn), tilesM: Int32(tm), swizzleLog: 0, kIters: Int32(k / 32))
      let pso = ours(P + "gemm_\(bm)x\(bn)x32_\(wm)x\(wn)", aligned: al ? 40 : nil)
      return Variant(name: "gemm \(bm)x\(bn)\(al ? " al" : "")", llama: false, copies: ourC, steps: [
        Step(pso: pso, grid: MTLSize(width: tn, height: tm, depth: 1), threads: MTLSize(width: wm * wn * 32, height: 1, depth: 1),
             bind: { e, c in bindQ(e, c); e.setBytes(&p, length: MemoryLayout<GemmParams>.stride, index: 6) })])
    }
    func dequantSteel() -> Variant {  // encodeDequantQ8 + encodeSteel (tb, no epilogue, default steel settings)
      var dq = DqParams(n: UInt32(n), k: UInt32(k), transpose: 0)
      let big = m >= 1024 && ((m + 63) / 64) * ((n + 63) / 64) >= 128  // kOptMin64Rows, kOptMinTiles64 (Mac)
      let t = big ? 64 : 32, tn = (n + t - 1) / t, tm = (m + t - 1) / t, al = m % t == 0 && n % t == 0 && k % 32 == 0
      var p = GemmParams(m: Int32(m), n: Int32(n), k: Int32(k), lda: Int32(k), ldb: Int32(k), ldd: Int32(n), ldr: Int32(n),
                         tilesN: Int32(tn), tilesM: Int32(tm), swizzleLog: 0, kIters: Int32(k / 32))
      return Variant(name: "dequant + f16o_gemm_\(t)x\(t)_nt\(al ? " al" : "")", llama: false, copies: ourC, steps: [
        Step(pso: dequantPso, grid: MTLSize(width: k, height: n, depth: 1), threads: MTLSize(width: 256, height: 1, depth: 1),
             perThread: true, bind: { e, c in
          e.setBuffer(ourWs[c], offset: 0, index: 0); e.setBuffer(ourWs[c], offset: offA, index: 1)
          e.setBuffer(ourWs[c], offset: offB, index: 2); e.setBuffer(scratch, offset: 0, index: 3)
          e.setBytes(&dq, length: MemoryLayout<DqParams>.stride, index: 4)
        }),
        Step(pso: ours("lk_f16o_gemm_\(t)x\(t)_nt", aligned: al ? 41 : nil), grid: MTLSize(width: tn, height: tm, depth: 1),
             threads: MTLSize(width: 128, height: 1, depth: 1), bind: { e, _ in
          e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(scratch, offset: 0, index: 1); e.setBuffer(outO, offset: 0, index: 2)
          e.setBuffer(outO, offset: 0, index: 3); e.setBuffer(outO, offset: 0, index: 4)
          e.setBytes(&p, length: MemoryLayout<GemmParams>.stride, index: 5)
        })])
    }
    // the default (runGemmQ8NoRes with prepareQBits' defaults) first, then the alternatives
    let hdFr = !isQ80  // f16.qk_fr_sn = 1 (K-quants); Q8_0: f16.q80_half_dequant = 0
    let big = m >= 64 && ((m + 63) / 64) * ((n + 63) / 64) >= 128
    if m == 1 {
      vs.append(gemv(isQ80 ? "8x1" : "4x4s"))
      if withAlts { for s in (isQ80 ? ["4x2", "4x4", "8x2"] : ["4x4", "8x1s", "4x2s", "8x2s"]) { vs.append(gemv(s)) } }
    } else if m <= 16 {
      vs.append(fewRows(nt: nil, hd: hdFr))
      if withAlts {
        let nt0 = Int(vs[1].name.dropFirst(3).prefix(1))!
        for nt in [1, 2, 4] where nt != nt0 { vs.append(fewRows(nt: nt, hd: hdFr)) }
        if !isQ80 { vs.append(fewRows(nt: nil, hd: false)) }
        vs.append(direct(bm: 32, bn: 32, wm: 2, wn: 2))
      }
    } else if m <= 1024 {
      vs.append(big ? direct(bm: 64, bn: 64, wm: 2, wn: 2) : direct(bm: 32, bn: 32, wm: 2, wn: 2))
      if withAlts {
        vs.append(big ? direct(bm: 32, bn: 32, wm: 2, wn: 2) : direct(bm: 64, bn: 64, wm: 2, wn: 2))
        vs.append(direct(bm: 64, bn: 32, wm: 2, wn: 2))
        vs.append(direct(bm: 128, bn: 64, wm: 4, wn: 2))
        vs.append(dequantSteel())
      }
    } else {
      vs.append(dequantSteel())
      if withAlts {
        vs.append(direct(bm: 64, bn: 64, wm: 2, wn: 2))
        vs.append(direct(bm: 128, bn: 64, wm: 4, wn: 2))
      }
    }

    // ---- checks: CPU reference on up to 3 rows, then every variant vs it and vs llama.cpp on all values ----
    let refRows = Array(Set([0, m / 2, m - 1])).sorted()
    var ref = [Float](repeating: 0, count: refRows.count * n)
    ref.withUnsafeMutableBufferPointer { rp in
      let rpp = rp.baseAddress!
      DispatchQueue.concurrentPerform(iterations: n) { col in
        var o = Blk()
        var acc = [Double](repeating: 0, count: refRows.count)
        for b in 0..<nb {
          decode(lb + col * llRow + b * blkBytes, &o)
          for j in 0..<blkVals {
            let w = Double(weight(o, j)), c = b * blkVals + j
            for (ri, row) in refRows.enumerated() { acc[ri] += w * Double(xfp[row * k + c]) }
          }
        }
        for ri in refRows.indices { rpp[ri * n + col] = Float(acc[ri]) }
      }
    }
    var refMax: Float = 0
    for v in ref { refMax = max(refMax, abs(v)) }
    let lo = outL.contents().bindMemory(to: Float.self, capacity: m * n), oo = outO.contents().bindMemory(to: UInt16.self, capacity: m * n)
    memset(outL.contents(), 0, m * n * 4)
    _ = gpuRun(vs[0], reps: 1)
    var llMax: Float = 0
    for i in 0..<(m * n) { llMax = max(llMax, abs(lo[i])) }
    var llRef: Float = 0
    for (ri, row) in refRows.enumerated() { for c in 0..<n { llRef = max(llRef, abs(lo[row * n + c] - ref[ri * n + c])) } }
    guard llRef <= 2e-2 * refMax else { fatalError("\(tname) \(label) \(n)x\(k) M=\(m): llama.cpp vs CPU reference max err \(llRef) (max |ref| \(refMax))") }
    var worstRef = llRef / refMax, worstLl: Float = 0
    for v in vs where !v.llama {
      memset(outO.contents(), 0, m * n * 2)
      _ = gpuRun(v, reps: 1)
      var eRef: Float = 0, eLl: Float = 0
      for (ri, row) in refRows.enumerated() { for c in 0..<n { eRef = max(eRef, abs(f32(oo[row * n + c]) - ref[ri * n + c])) } }
      for i in 0..<(m * n) { eLl = max(eLl, abs(f32(oo[i]) - lo[i])) }
      guard eRef <= 2e-2 * refMax, eLl <= 2e-2 * llMax else {
        fatalError("\(tname) \(label) \(n)x\(k) M=\(m) \(v.name): max err vs CPU \(eRef) (max |ref| \(refMax)), vs llama \(eLl) (max |llama| \(llMax))")
      }
      worstRef = max(worstRef, eRef / refMax); worstLl = max(worstLl, eLl / llMax)
    }
    let checkMsg = String(format: "checks ok (max rel err vs CPU %.1e, vs llama %.1e)", worstRef, worstLl)
    if checkOnly {
      print("\(tname) \(label) \(n)x\(k) M=\(m): " + checkMsg + "; " + vs.map { $0.name }.joined(separator: ", "))
      continue
    }

    // ---- timing ----
    let reps = m >= 2048 ? max(llC, ourC) : max(llC, ourC) * 3
    let rounds = m >= 2048 ? 5 : 7
    for v in vs { _ = gpuRun(v, reps: reps) }
    var t = [[Double]](repeating: [], count: vs.count)
    for r in 0..<rounds { for (i, v) in vs.enumerated() { t[i].append(gpuRun(v, reps: reps, first: r)) } }
    let med = t.map { $0.sorted()[rounds / 2] }
    let perf = { (i: Int) -> String in
      m == 1 ? String(format: "%.0f GB/s", Double(vs[i].llama ? llBytes : ourPayload) / med[i] / 1e3)
             : String(format: "%.2f TF/s", 2.0 * Double(m) * Double(n) * Double(k) / med[i] / 1e6)
    }
    print(String(format: "%@ %@ %dx%d M=%d: llama %d x %.0f MB, ours %d x %.0f MB, ", tname, label, n, k, m, llC, Double(llBytes) / 1e6,
                 ourC, Double(ourPayload) / 1e6) + checkMsg + "; " +
          vs.indices.map { String(format: "%@ %.1f us (%@)", vs[$0].name, med[$0], perf($0)) }.joined(separator: ", "))
    var row = String(format: "| %@ | %@ %dx%d | %d | %@ | %.1f | %@ | %.1f | %.3f |", tname, label, n, k, m, vs[0].name, med[0],
                     vs[1].name, med[1], med[1] / med[0])
    if vs.count > 2 {
      let alt = (2..<vs.count).min { med[$0] < med[$1] }!
      row += String(format: " %@ %.1f (%.3f) |", vs[alt].name, med[alt], med[alt] / med[0])
    } else { row += " - |" }
    table.append(row)
  }
}
if !checkOnly {
  print("")
  print("| fmt | shape (N x K) | M | llama kernel | llama us | ours default | ours us | ours/llama | best alternative of ours us (/llama) |")
  print("|---|---|---|---|---|---|---|---|---|")
  for r in table { print(r) }
}
print(String(format: "total %.0f s", Date().timeIntervalSince(t0)))
