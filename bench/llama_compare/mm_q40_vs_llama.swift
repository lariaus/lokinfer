// docs/impl-notes/beating-llama-cpp.md section 3: llama.cpp's Q4_0 prefill matmul (Q4_0 weights x f32 activations, as
// ggml-metal-ops.cpp ggml_metal_op_mul_mat_impl dispatches it for ne11 = M on an M2-class GPU: simdgroup matrices, no
// Metal 4 tensor path) vs our gemm_q40_opt_f16_gpu (f16_gpu.cpp runGemmQ8NoRes with the prepareQBits(40) defaults) on
// Gemma 4 31B's projection shapes at M = 16 / 128 / 512 / 2048 rows.
//
// llama.cpp's choice (ggml-metal-common.cpp + ggml-metal-device.cpp):
// - ggml_metal_op_mul_mat_use_mma (Q4_0: 2 <= ne11 <= 16) comes first: kernel_mul_mv_mma_q4_0_f32_nt<NT>_rt<RT>, RT = 2
//   above 8 rows, NSG = 8 (N > 6144) / 16 (N <= 6144) halved to K / 32, NT = 4 halved to min(16384 / (NSG RT 256),
//   N / 1024), NSG halved while the pipeline's max threads < NSG 32; function constants 2300.. {nsg, ne12, r2, r3,
//   ne00 = K, add = false}; threadgroup memory NSG NT RT 256 B; grid ceil(N / 8NT) x ceil(M / 8RT), threads 32 x NSG.
// - else ne11 > 8: kernel_mul_mm_q4_0_f32 (64 x 32 tile, 4 simdgroups), constants 700.. {bc_inp, bc_out, 1, 1, 1, 1},
//   threadgroup memory 6144 (8192 with bc_out); grid ceil(M / 32) x ceil(N / 64), threads 32 x 4.
//   (the mul_mv_ext path covers 2..8 rows only and comes after the MMA test, so it never runs for Q4_0 here)
// Ours (default settings, Mac: no tensor kernels for Q4_0):
// - 2 <= M <= 16 (f16.q8_few_max_rows): lk_q40_gemm_fr_<NT>x<RT>_hd (encodeFewRowsQ8's NSG / NT rule, params {m, n, k,
//   nsg, has_res})
// - M <= 1024 (f16.q8_direct_max_rows): lk_q40_gemm_64x64x32_2x2_hd when M >= 64 and the 64-tile grid >= 128
//   (kOptMinTiles64), else lk_q40_gemm_32x32x32_2x2_hd; function constant 40 (aligned) when M % BM == N % BN == 0
// - above: lk_f16_dequant_q40 into an f16 [N, K] scratch + encodeSteel (lk_f16o_gemm_64x64_nt / 32x32_nt, constant 41
//   when aligned); both dispatches timed together
// plus alternatives (other few-row NT, other direct tiles, non-_hd, split-K at target 512, the other side of the
// dequant / direct switch).
//
// Same random weights in both layouts (ours: planar q u8 [N, K / 2] + f16 scales [N, K / 32], biases buffer = scales;
// llama.cpp: 18-byte block_q4_0), the same f16-representable activations (f32 for llama.cpp). Checked once per
// (shape, M) before timing: every variant against a CPU reference on 3 rows (2e-2 of max |ref|) and against
// llama.cpp's output on all M x N values (2e-2 of max |llama|); a failure aborts. Timing: cold weights (distinct
// copies >= 256 MB per variant, rotated per dispatch), variants alternating in each round, serial dispatches, GPU
// timestamps, median of 7 rounds (5 at M = 2048).
// args: llama metallib (mul_mm.metal + mul_mv_mma.metal), lokinfer metallib [NxK or all] [M]
import Foundation
import Metal

let dev = MTLCreateSystemDefaultDevice()!
let llamaLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let ourLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[2]))
let onlyShape = CommandLine.arguments.count > 3 && CommandLine.arguments[3] != "all" ? CommandLine.arguments[3] : nil
let onlyM = CommandLine.arguments.count > 4 ? Int(CommandLine.arguments[4]) : nil
let queue = dev.makeCommandQueue()!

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
struct SkParams { var m: Int32, n: Int32, k: Int32, lda: Int32, ldb: Int32, tilesN: Int32, tilesM: Int32, kIters: Int32,
                  kc: Int32, shiftM: Int32 }  // LkF16oSkParams
struct DqParams { var n: UInt32, k: UInt32, transpose: UInt32 }  // LkF16DequantQ8Params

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
var llamaMma: [String: MTLComputePipelineState] = [:]
func llamaMmaPso(nt: Int, rt: Int, nsg: Int, k: Int) -> MTLComputePipelineState {
  let key = "\(nt)_\(rt)_\(nsg)_\(k)"
  if let p = llamaMma[key] { return p }
  let p = fn(llamaLib, "kernel_mul_mv_mma_q4_0_f32_nt\(nt)_rt\(rt)") { fc in
    var s = Int16(nsg), one: Int16 = 1, ne00 = Int32(k), add = false
    fc.setConstantValue(&s, type: .short, index: 2300)
    fc.setConstantValue(&one, type: .short, index: 2301)
    fc.setConstantValue(&one, type: .short, index: 2302)
    fc.setConstantValue(&one, type: .short, index: 2303)
    fc.setConstantValue(&ne00, type: .int, index: 2304)
    fc.setConstantValue(&add, type: .bool, index: 2305)
  }
  llamaMma[key] = p
  return p
}
func llamaMmPso(bcOut: Bool) -> MTLComputePipelineState {
  fn(llamaLib, "kernel_mul_mm_q4_0_f32") { fc in
    var bci = false, bco = bcOut, one: Int16 = 1
    fc.setConstantValue(&bci, type: .bool, index: 700)
    fc.setConstantValue(&bco, type: .bool, index: 701)
    for i in 702...705 { fc.setConstantValue(&one, type: .short, index: i) }
  }
}
let llamaMm = [false: llamaMmPso(bcOut: false), true: llamaMmPso(bcOut: true)]
let dequantPso = ours("lk_f16_dequant_q40")
let skReducePso = ours("lk_f16o_sk_reduce")
let skBuf = dev.makeBuffer(length: 36 << 20, options: .storageModePrivate)!  // kSkBytes

// Gemma 4 31B projections (N x K) and prompt rows
let shapes: [(String, Int, Int)] = [("q", 8192, 5376), ("qkv / global q", 16384, 5376), ("o", 5376, 8192),
                                    ("global o", 5376, 16384), ("gate+up", 43008, 5376), ("down", 5376, 21504)]
let ms = [16, 128, 512, 2048]

func f16bits(_ f: Float) -> UInt16 { Float16(f).bitPattern }
func f32(_ h: UInt16) -> Float { Float(Float16(bitPattern: h)) }
struct Rng {
  var s: UInt64
  mutating func next() -> UInt64 {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17
    return s
  }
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

var table: [String] = []
let t0 = Date()
print("Q4_0 prefill GEMM, llama.cpp vs ours (\(dev.name)); GPU us per call, cold weights, median of 7 rounds (5 at M = 2048)")

for (label, n, k) in shapes {
  if let o = onlyShape, o != "\(n)x\(k)" { continue }
  let nb = k / 32, qBytes = n * k / 2, wbytes = qBytes + n * nb * 2  // = n * nb * 18 in both layouts
  let copies = wbytes >= (256 << 20) ? 1 : max(2, ((256 << 20) + wbytes - 1) / wbytes)
  let ourW = dev.makeBuffer(length: wbytes, options: .storageModeShared)!  // q [N, K/2] then sc [N, K/32]
  let llW = dev.makeBuffer(length: wbytes, options: .storageModeShared)!   // block_q4_0 [N, K/32]
  var rng = Rng(s: 0x9e3779b97f4a7c15 ^ UInt64(n * 131 + k))
  let q64 = ourW.contents().bindMemory(to: UInt64.self, capacity: qBytes / 8)
  for i in 0..<(qBytes / 8) { q64[i] = rng.next() }
  let sc = (ourW.contents() + qBytes).bindMemory(to: UInt16.self, capacity: n * nb)
  for i in 0..<(n * nb) {
    let r = rng.next()
    sc[i] = f16bits((Float(r & 0xffff) / 65535.0 * 0.009 + 0.001) * ((r >> 16) & 1 == 0 ? 1 : -1))
  }
  let qo = ourW.contents().bindMemory(to: UInt8.self, capacity: qBytes)
  let lb = llW.contents().bindMemory(to: UInt8.self, capacity: wbytes)
  DispatchQueue.concurrentPerform(iterations: n) { row in
    for b in 0..<nb {
      let src = qo + row * (k / 2) + b * 16, dst = lb + (row * nb + b) * 18
      let d = sc[row * nb + b]
      dst[0] = UInt8(d & 0xff); dst[1] = UInt8(d >> 8)
      for j in 0..<16 {  // llama byte j = v[j] | v[j + 16] << 4; ours: v[i] in byte i / 2, low nibble for even i
        let lo = (src[j / 2] >> (4 * UInt8(j & 1))) & 0xf, hi = (src[(j + 16) / 2] >> (4 * UInt8(j & 1))) & 0xf
        dst[2 + j] = lo | (hi << 4)
      }
    }
  }
  func copiesOf(_ m: MTLBuffer) -> [MTLBuffer] {
    [m] + (1..<copies).map { _ in dev.makeBuffer(bytes: m.contents(), length: wbytes, options: .storageModeShared)! }
  }
  let ourWs = copiesOf(ourW), llWs = copiesOf(llW)
  let scratch = dev.makeBuffer(length: n * k * 2, options: .storageModePrivate)!  // the op's f16 [N, K] scratch

  for m in ms {
    if let o = onlyM, o != m { continue }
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
    if m >= 2 && m <= 16 {  // ggml_metal_op_mul_mat_mma
      let rt = m > 8 ? 2 : 1
      var nsg = n <= 64 ? 32 : n <= 6144 ? 16 : 8
      while nsg > 1 && nsg > k / 32 { nsg /= 2 }
      let ntSmem = 16384 / (nsg * 1 * rt * 256), ntRows = n / (128 * 8)
      var nt = 4
      while nt > 1 && nt > min(ntSmem, ntRows) { nt /= 2 }
      var pso = llamaMmaPso(nt: nt, rt: rt, nsg: nsg, k: k)
      while nsg > 1 && pso.maxTotalThreadsPerThreadgroup < nsg * 32 { nsg /= 2; pso = llamaMmaPso(nt: nt, rt: rt, nsg: nsg, k: k) }
      var a = MvExtArgs(ne00: Int32(k), ne01: Int32(n), ne02: 1, nb00: 18, nb01: UInt64(nb * 18), nb02: UInt64(wbytes), nb03: UInt64(wbytes),
                        ne10: Int32(k), ne11: Int32(m), ne12: 1, nb10: 4, nb11: UInt64(k * 4), nb12: UInt64(k * 4 * m),
                        nb13: UInt64(k * 4 * m), ne0: Int32(n), ne1: Int32(m), r2: 1, r3: 1)
      vs.append(Variant(name: "mv_mma_q4_0 nt\(nt)_rt\(rt) nsg\(nsg)", llama: true, copies: copies, steps: [
        Step(pso: pso, grid: MTLSize(width: (n + 8 * nt - 1) / (8 * nt), height: (m + 8 * rt - 1) / (8 * rt), depth: 1),
             threads: MTLSize(width: 32, height: nsg, depth: 1), smem: nsg * nt * rt * 256, bind: { e, c in
          e.setBytes(&a, length: MemoryLayout<MvExtArgs>.stride, index: 0)
          e.setBuffer(llWs[c], offset: 0, index: 1); e.setBuffer(xf, offset: 0, index: 2)
          e.setBuffer(outL, offset: 0, index: 3); e.setBuffer(outL, offset: 0, index: 4)
        })]))
    } else {  // ne11 > 8: kernel_mul_mm (ggml_metal_op_mul_mat_use_mm)
      let bco = n % 64 != 0 || m % 32 != 0
      var a = MmArgs(ne00: Int32(k), ne02: 1, nb01: UInt64(nb * 18), nb02: UInt64(wbytes), nb03: UInt64(wbytes), ne12: 1,
                     nb10: 4, nb11: UInt64(k * 4), nb12: UInt64(k * 4 * m), nb13: UInt64(k * 4 * m), ne0: Int32(n), ne1: Int32(m), r2: 1, r3: 1)
      vs.append(Variant(name: "mul_mm_q4_0_f32 64x32" + (bco ? " bco" : ""), llama: true, copies: copies, steps: [
        Step(pso: llamaMm[bco]!, grid: MTLSize(width: (m + 31) / 32, height: (n + 63) / 64, depth: 1),
             threads: MTLSize(width: 32, height: 4, depth: 1), smem: bco ? 8192 : 6144, bind: { e, c in
          e.setBytes(&a, length: MemoryLayout<MmArgs>.stride, index: 0)
          e.setBuffer(llWs[c], offset: 0, index: 1); e.setBuffer(xf, offset: 0, index: 2); e.setBuffer(outL, offset: 0, index: 3)
        })]))
    }

    // ---- ours ----
    func bindQ(_ e: MTLComputeCommandEncoder, _ c: Int) {  // x 0, q 1, sc 2, bi 3 (= sc), out 4, res 5 (= out)
      e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(ourWs[c], offset: 0, index: 1)
      e.setBuffer(ourWs[c], offset: qBytes, index: 2); e.setBuffer(ourWs[c], offset: qBytes, index: 3)
      e.setBuffer(outO, offset: 0, index: 4); e.setBuffer(outO, offset: 0, index: 5)
    }
    func fewRows(nt forcedNt: Int?, hd: Bool) -> Variant {  // encodeFewRowsQ8
      let rt = m > 8 ? 2 : 1
      var nsg = n <= 6144 ? 16 : 8
      while nsg > 1 && nsg > k / 64 { nsg /= 2 }
      var nt = 4
      if let f = forcedNt { nt = f } else { while nt > 1 && (nsg * nt * rt > 64 || n / (8 * nt) < 128) { nt /= 2 } }
      while nsg > 1 && nsg * nt * rt > 64 { nsg /= 2 }
      var p = FrParams(m: UInt32(m), n: UInt32(n), k: UInt32(k), nsg: UInt32(nsg), hasRes: 0)
      let name = "lk_q40_gemm_fr_\(nt)x\(rt)" + (hd ? "_hd" : "")
      let pso = ours(name)
      if pso.maxTotalThreadsPerThreadgroup < nsg * 32 { print("WARNING: \(name) max threads \(pso.maxTotalThreadsPerThreadgroup) < \(nsg * 32): lokinfer's threadgroupFits would skip it") }
      return Variant(name: "fr_\(nt)x\(rt)\(hd ? "_hd" : "") nsg\(nsg)", llama: false, copies: copies, steps: [
        Step(pso: pso, grid: MTLSize(width: (n + 8 * nt - 1) / (8 * nt), height: (m + 8 * rt - 1) / (8 * rt), depth: 1),
             threads: MTLSize(width: nsg * 32, height: 1, depth: 1), bind: { e, c in
          bindQ(e, c); e.setBytes(&p, length: MemoryLayout<FrParams>.stride, index: 6)
        })])
    }
    func direct(bm: Int, bn: Int, wm: Int, wn: Int, hd: Bool) -> Variant {  // encodeGemmQ8 (bk 32, no swizzle)
      let tn = (n + bn - 1) / bn, tm = (m + bm - 1) / bm, al = m % bm == 0 && n % bn == 0
      var p = GemmParams(m: Int32(m), n: Int32(n), k: Int32(k), lda: Int32(k), ldb: Int32(k), ldd: Int32(n), ldr: Int32(n),
                         tilesN: Int32(tn), tilesM: Int32(tm), swizzleLog: 0, kIters: Int32(k / 32))
      let pso = ours("lk_q40_gemm_\(bm)x\(bn)x32_\(wm)x\(wn)" + (hd ? "_hd" : ""), aligned: al ? 40 : nil)
      return Variant(name: "q40_gemm \(bm)x\(bn)\(hd ? "_hd" : "")\(al ? " al" : "")", llama: false, copies: copies, steps: [
        Step(pso: pso, grid: MTLSize(width: tn, height: tm, depth: 1), threads: MTLSize(width: wm * wn * 32, height: 1, depth: 1),
             bind: { e, c in bindQ(e, c); e.setBytes(&p, length: MemoryLayout<GemmParams>.stride, index: 6) })])
    }
    func splitK(target: Int) -> Variant? {  // encodeGemmQ8Sk (f16.q8_splitk = target)
      let big = m >= 64, bt = big ? 64 : 32, tm = (m + bt - 1) / bt, tn = (n + bt - 1) / bt
      if n % 4 != 0 || tm * tn >= target { return nil }
      var s = min(8, (target + tm * tn - 1) / (tm * tn))
      while s > 1 && (k % (s * 64) != 0 || s * m * n * 4 > (36 << 20)) { s -= 1 }
      if s < 2 { return nil }
      var p = SkParams(m: Int32(m), n: Int32(n), k: Int32(k), lda: Int32(k), ldb: Int32(k), tilesN: Int32(tn), tilesM: Int32(tm),
                       kIters: Int32(k / s / 32), kc: Int32(k / s), shiftM: 0)
      var r: [UInt32] = [UInt32(m * n), UInt32(s), 0, 0]
      return Variant(name: "q40_gemm_sk \(bt)x\(bt) S\(s) (+ reduce)", llama: false, copies: copies, steps: [
        Step(pso: ours("lk_q40_gemm_sk_\(bt)x\(bt)x32_2x2"), grid: MTLSize(width: tn, height: tm, depth: s),
             threads: MTLSize(width: 128, height: 1, depth: 1), bind: { e, c in
          e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(ourWs[c], offset: 0, index: 1)
          e.setBuffer(ourWs[c], offset: qBytes, index: 2); e.setBuffer(ourWs[c], offset: qBytes, index: 3)
          e.setBuffer(skBuf, offset: 0, index: 4); e.setBytes(&p, length: MemoryLayout<SkParams>.stride, index: 5)
        }),
        Step(pso: skReducePso, grid: MTLSize(width: m * n / 4, height: 1, depth: 1), threads: MTLSize(width: 256, height: 1, depth: 1),
             perThread: true, bind: { e, _ in
          e.setBuffer(skBuf, offset: 0, index: 0); e.setBuffer(outO, offset: 0, index: 1); e.setBuffer(outO, offset: 0, index: 2)
          e.setBytes(&r, length: 16, index: 3)
        })])
    }
    func dequantSteel() -> Variant {  // encodeDequantQ8 + encodeSteel (tb, no epilogue, default steel settings)
      var dq = DqParams(n: UInt32(n), k: UInt32(k), transpose: 0)
      let big = m >= 1024 && ((m + 63) / 64) * ((n + 63) / 64) >= 128  // kOptMin64Rows, kOptMinTiles64 (Mac)
      let t = big ? 64 : 32, tn = (n + t - 1) / t, tm = (m + t - 1) / t, al = m % t == 0 && n % t == 0 && k % 32 == 0
      var p = GemmParams(m: Int32(m), n: Int32(n), k: Int32(k), lda: Int32(k), ldb: Int32(k), ldd: Int32(n), ldr: Int32(n),
                         tilesN: Int32(tn), tilesM: Int32(tm), swizzleLog: 0, kIters: Int32(k / 32))
      return Variant(name: "dequant + f16o_gemm_\(t)x\(t)_nt\(al ? " al" : "")", llama: false, copies: copies, steps: [
        Step(pso: dequantPso, grid: MTLSize(width: k, height: n, depth: 1), threads: MTLSize(width: 256, height: 1, depth: 1),
             perThread: true, bind: { e, c in
          e.setBuffer(ourWs[c], offset: 0, index: 0); e.setBuffer(ourWs[c], offset: qBytes, index: 1)
          e.setBuffer(ourWs[c], offset: qBytes, index: 2); e.setBuffer(scratch, offset: 0, index: 3)
          e.setBytes(&dq, length: MemoryLayout<DqParams>.stride, index: 4)
        }),
        Step(pso: ours("lk_f16o_gemm_\(t)x\(t)_nt", aligned: al ? 41 : nil), grid: MTLSize(width: tn, height: tm, depth: 1),
             threads: MTLSize(width: 128, height: 1, depth: 1), bind: { e, _ in
          e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(scratch, offset: 0, index: 1); e.setBuffer(outO, offset: 0, index: 2)
          e.setBuffer(outO, offset: 0, index: 3); e.setBuffer(outO, offset: 0, index: 4)
          e.setBytes(&p, length: MemoryLayout<GemmParams>.stride, index: 5)
        })])
    }
    // the default (runGemmQ8NoRes with prepareQBits(40)'s defaults) first, then the alternatives
    if m <= 16 {
      vs.append(fewRows(nt: nil, hd: true))
      for nt in [1, 2, 4] where nt != Int(vs[1].name.dropFirst(3).prefix(1))! { vs.append(fewRows(nt: nt, hd: true)) }
      vs.append(fewRows(nt: nil, hd: false))
      vs.append(direct(bm: 32, bn: 32, wm: 2, wn: 2, hd: true))
    } else if m <= 1024 {
      let big = m >= 64 && ((m + 63) / 64) * ((n + 63) / 64) >= 128
      vs.append(big ? direct(bm: 64, bn: 64, wm: 2, wn: 2, hd: true) : direct(bm: 32, bn: 32, wm: 2, wn: 2, hd: true))
      if big { vs.append(direct(bm: 32, bn: 32, wm: 2, wn: 2, hd: true)) } else { vs.append(direct(bm: 64, bn: 64, wm: 2, wn: 2, hd: true)) }
      vs.append(direct(bm: 64, bn: 32, wm: 2, wn: 2, hd: true))
      vs.append(direct(bm: 128, bn: 64, wm: 4, wn: 2, hd: true))
      vs.append(direct(bm: 128, bn: 32, wm: 4, wn: 1, hd: true))
      vs.append(direct(bm: 64, bn: 64, wm: 2, wn: 2, hd: false))
      if let s = splitK(target: 512) { vs.append(s) }
      vs.append(dequantSteel())
    } else {
      vs.append(dequantSteel())
      vs.append(direct(bm: 64, bn: 64, wm: 2, wn: 2, hd: true))
      vs.append(direct(bm: 128, bn: 64, wm: 4, wn: 2, hd: true))
      vs.append(direct(bm: 128, bn: 32, wm: 4, wn: 1, hd: true))
    }

    // ---- checks: CPU reference on 3 rows, then every variant vs it and vs llama.cpp on all values ----
    let refRows = [0, m / 2, m - 1]
    var ref = [Float](repeating: 0, count: refRows.count * n)
    ref.withUnsafeMutableBufferPointer { rp in
      let rpp = rp.baseAddress!
      DispatchQueue.concurrentPerform(iterations: n) { col in
        for (ri, row) in refRows.enumerated() {
          var acc: Double = 0
          for b in 0..<nb {
            var s: Float = 0
            for c in (b * 32)..<(b * 32 + 32) {
              let v = Int((qo[col * (k / 2) + c / 2] >> (4 * UInt8(c & 1))) & 0xf) - 8
              s += Float(v) * xfp[row * k + c]
            }
            acc += Double(f32(sc[col * nb + b])) * Double(s)
          }
          rpp[ri * n + col] = Float(acc)
        }
      }
    }
    var refMax: Float = 0
    for v in ref { refMax = max(refMax, abs(v)) }
    let lo = outL.contents().bindMemory(to: Float.self, capacity: m * n), oo = outO.contents().bindMemory(to: UInt16.self, capacity: m * n)
    memset(outL.contents(), 0, m * n * 4)
    _ = gpuRun(vs[0], reps: 1)
    var llMax: Float = 0
    for i in 0..<(m * n) { llMax = max(llMax, abs(lo[i])) }
    var worstRef: Float = 0, worstLl: Float = 0
    for v in vs {
      if v.llama {
        for (ri, row) in refRows.enumerated() { for c in 0..<n { worstRef = max(worstRef, abs(lo[row * n + c] - ref[ri * n + c]) / refMax) } }
        continue
      }
      memset(outO.contents(), 0, m * n * 2)
      _ = gpuRun(v, reps: 1)
      var eRef: Float = 0, eLl: Float = 0
      for (ri, row) in refRows.enumerated() { for c in 0..<n { eRef = max(eRef, abs(f32(oo[row * n + c]) - ref[ri * n + c])) } }
      for i in 0..<(m * n) { eLl = max(eLl, abs(f32(oo[i]) - lo[i])) }
      guard eRef <= 2e-2 * refMax, eLl <= 2e-2 * llMax else {
        fatalError("\(label) \(n)x\(k) M=\(m) \(v.name): max err vs CPU \(eRef) (max |ref| \(refMax)), vs llama \(eLl) (max |llama| \(llMax))")
      }
      worstRef = max(worstRef, eRef / refMax); worstLl = max(worstLl, eLl / llMax)
    }
    guard worstRef <= 2e-2 else { fatalError("\(label) \(n)x\(k) M=\(m): llama.cpp vs CPU reference rel err \(worstRef)") }

    // ---- timing ----
    let reps = m >= 2048 ? copies : copies * 3
    let rounds = m >= 2048 ? 5 : 7
    for v in vs { _ = gpuRun(v, reps: reps) }
    var t = [[Double]](repeating: [], count: vs.count)
    for r in 0..<rounds { for (i, v) in vs.enumerated() { t[i].append(gpuRun(v, reps: reps, first: r)) } }
    let med = t.map { $0.sorted()[rounds / 2] }
    let alt = vs.count > 2 ? (2..<vs.count).min { med[$0] < med[$1] }! : 1
    let tflop = { (us: Double) in 2.0 * Double(m) * Double(n) * Double(k) / us / 1e6 }
    print(String(format: "%@ %dx%d M=%d: %d copies x %.0f MB, checks ok (max rel err vs CPU %.1e, vs llama %.1e); ", label, n, k, m, copies,
                 Double(wbytes) / 1e6, worstRef, worstLl) +
          vs.indices.map { String(format: "%@ %.1f us (%.2f TF/s)", vs[$0].name, med[$0], tflop(med[$0])) }.joined(separator: ", "))
    table.append(String(format: "| %@ %dx%d | %d | %@ | %.1f | %@ %.1f | %.3f | %@ %.1f (%.3f) |", label, n, k, m, vs[0].name, med[0],
                        vs[1].name, med[1], med[1] / med[0], vs[alt].name, med[alt], med[alt] / med[0]))
  }
}
print("")
print("| shape (N x K) | M | llama kernel | llama us | ours default (kernel) us | ours/llama | best alternative of ours us (/llama) |")
print("|---|---|---|---|---|---|---|")
for r in table { print(r) }
print(String(format: "total %.0f s", Date().timeIntervalSince(t0)))
