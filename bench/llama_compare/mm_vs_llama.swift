// I4.48 (docs/impl-notes/beating-llama-cpp.md): llama.cpp's prefill GEMM (kernel_mul_mm_f16_f32: [N, K] f16 weights, f32 activations, 64 x 32 tile, 4
// simdgroups) vs our steel [N, K] ("_nt") GEMMs on Qwen3-ASR's LM shapes at M = 50 / 90 / 149 tokens. Cold weights
// (distinct copies >= 256 MB), variants interleaved per round (same clock state), serial dispatches, GPU timestamps,
// median of 7 rounds. args: llama mul_mm metallib, lokinfer metallib
import Metal
import Foundation

let dev = MTLCreateSystemDefaultDevice()!
let llamaLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let ourLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[2]))
let q = dev.makeCommandQueue()!
let dgLib = CommandLine.arguments.count > 3 ? try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[3])) : nil
struct DgP { var M: Int32, N: Int32, K: Int32, lda: Int32, ldb: Int32, ldd: Int32 }

struct MmArgs {  // ggml_metal_kargs_mul_mm
  var ne00: Int32, ne02: Int32
  var nb01: UInt64, nb02: UInt64, nb03: UInt64
  var ne12: Int32
  var nb10: UInt64, nb11: UInt64, nb12: UInt64, nb13: UInt64
  var ne0: Int32, ne1: Int32
  var r2: Int16, r3: Int16
}
struct GemmParams {  // LkF16oGemmParams
  var M: Int32, N: Int32, K: Int32, lda: Int32, ldb: Int32, ldd: Int32, ldr: Int32, tiles_n: Int32, tiles_m: Int32,
    swizzle_log: Int32, gemm_k_iterations: Int32
  var has_bias: UInt32 = 0, act: UInt32 = 0, has_res: UInt32 = 0, has_clamp: UInt32 = 0
  var lim: Float = 0
  var shift_m: UInt32 = 0  // f16.steel_shift_m (0 here: plain tiles)
}

func llamaPso(bcOut: Bool) -> MTLComputePipelineState {
  let fc = MTLFunctionConstantValues()
  var bci = false, bco = bcOut, one: Int16 = 1
  fc.setConstantValue(&bci, type: .bool, index: 700)
  fc.setConstantValue(&bco, type: .bool, index: 701)
  fc.setConstantValue(&one, type: .short, index: 702)
  fc.setConstantValue(&one, type: .short, index: 703)
  fc.setConstantValue(&one, type: .short, index: 704)
  fc.setConstantValue(&one, type: .short, index: 705)
  let f = try! llamaLib.makeFunction(name: "kernel_mul_mm_f16_f32", constantValues: fc)
  return try! dev.makeComputePipelineState(function: f)
}
func filled(_ bytes: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: bytes / 2)
  for i in 0..<(bytes / 2) { p[i] = UInt16(0x2c00 + (i * 7) % 0x200) }
  return b
}

struct MmP { var M: Int32, N: Int32, K: Int32, ldr: Int32; var hasBias: UInt32 = 0, hasRes: UInt32 = 0 }
struct Variant { let name: String; let pso: MTLComputePipelineState; let grid: MTLSize; let threads: MTLSize
  let set: (MTLComputeCommandEncoder) -> Void; let wIndex: Int }

// our tiles: BMxBNxBK_WMxWN (BM = token rows, BN = output columns)
let ourTiles: [(String, Int, Int, Int, Int, Int)] = [("32x32 (default)", 32, 32, 32, 2, 2)]
let swizzles = [0]
let dgs: [(Int, Int, Int)] = [(32, 32, 4), (32, 32, 2), (16, 32, 4), (32, 16, 4), (32, 64, 2), (16, 64, 4), (64, 32, 2), (32, 32, 8)]
func ourName(_ t: (String, Int, Int, Int, Int, Int)) -> String {
  t.0.hasPrefix("32x32 ") ? "lk_f16o_gemm_32x32_nt" : "lk_f16o_gemm_\(t.0)_nt"
}

let shapes: [(String, Int, Int)] = [("q / o", 2048, 2048), ("k / v", 2048, 1024), ("qkv fused", 2048, 4096),
                                    ("gate / up", 2048, 6144), ("gate|up fused", 2048, 12288), ("down", 6144, 2048)]
for m in [50, 90, 149] {
  let xh = filled(m * 6144 * 2)
  let xf = dev.makeBuffer(length: m * 6144 * 4, options: .storageModeShared)!
  let xp = xf.contents().bindMemory(to: Float.self, capacity: m * 6144)
  for i in 0..<(m * 6144) { xp[i] = Float(i % 13) * 0.01 }
  let out = dev.makeBuffer(length: m * 12288 * 4, options: .storageModeShared)!
  for (label, k, n) in shapes {
    let wbytes = k * n * 2
    let copies = max(3, (256 << 20) / wbytes)
    let ws = (0..<copies).map { _ in filled(wbytes) }
    var vs: [Variant] = []
    let bco = n % 64 != 0 || m % 32 != 0
    var la = MmArgs(ne00: Int32(k), ne02: 1, nb01: UInt64(k * 2), nb02: UInt64(k * n * 2), nb03: UInt64(k * n * 2), ne12: 1,
                    nb10: 4, nb11: UInt64(k * 4), nb12: UInt64(k * 4 * m), nb13: UInt64(k * 4 * m), ne0: Int32(n), ne1: Int32(m), r2: 1, r3: 1)
    vs.append(Variant(name: "llama mul_mm_f16_f32 (64x32)", pso: llamaPso(bcOut: bco),
                      grid: MTLSize(width: (m + 31) / 32, height: (n + 63) / 64, depth: 1), threads: MTLSize(width: 32, height: 4, depth: 1),
                      set: { e in e.setBytes(&la, length: MemoryLayout<MmArgs>.stride, index: 0); e.setBuffer(xf, offset: 0, index: 2)
                        e.setBuffer(out, offset: 0, index: 3); e.setThreadgroupMemoryLength(bco ? 8192 : 6144, index: 0) }, wIndex: 1))
    for t in ourTiles { for sw in swizzles {
      let tn = (n + t.2 - 1) / t.2, tm = (m + t.1 - 1) / t.1
      var p = GemmParams(M: Int32(m), N: Int32(n), K: Int32(k), lda: Int32(k), ldb: Int32(k), ldd: Int32(n), ldr: Int32(n),
                         tiles_n: Int32(tn), tiles_m: Int32(tm), swizzle_log: Int32(sw), gemm_k_iterations: Int32(k / t.3))
      guard let f = ourLib.makeFunction(name: ourName(t)) else { print("missing", ourName(t)); continue }
      vs.append(Variant(name: "ours steel \(t.0.prefix(5)) swz\(sw)", pso: try! dev.makeComputePipelineState(function: f),
                        grid: MTLSize(width: tn << sw, height: (tm + (1 << sw) - 1) >> sw, depth: 1), threads: MTLSize(width: t.4 * t.5 * 32, height: 1, depth: 1),
                        set: { e in e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 2); e.setBuffer(out, offset: 0, index: 3)
                          e.setBuffer(out, offset: 0, index: 4); e.setBytes(&p, length: MemoryLayout<GemmParams>.stride, index: 5) }, wIndex: 1))
    } }
    var mp = MmP(M: Int32(m), N: Int32(n), K: Int32(k), ldr: Int32(n))
    if false { vs.append(Variant(name: "ours mm_nt(llama port)", pso: try! dev.makeComputePipelineState(function: ourLib.makeFunction(name: "lk_f16o_mm_nt")!),
                      grid: MTLSize(width: (m + 31) / 32, height: (n + 63) / 64, depth: 1), threads: MTLSize(width: 128, height: 1, depth: 1),
                      set: { e in e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 2); e.setBuffer(out, offset: 0, index: 3)
                        e.setBuffer(out, offset: 0, index: 4); e.setBytes(&mp, length: MemoryLayout<MmP>.stride, index: 5) }, wIndex: 1)) }
    if let dl = dgLib {
      for (tm, tn, ns) in dgs {
        var dp = DgP(M: Int32(m), N: Int32(n), K: Int32(k), lda: Int32(k), ldb: Int32(k), ldd: Int32(n))
        let f = dl.makeFunction(name: "dg_gemm_nt_\(tm)x\(tn)_\(ns)")!
        vs.append(Variant(name: "dg\(tm)x\(tn)_\(ns)", pso: try! dev.makeComputePipelineState(function: f),
                          grid: MTLSize(width: (n + tn * ns - 1) / (tn * ns), height: (m + tm - 1) / tm, depth: 1),
                          threads: MTLSize(width: 32 * ns, height: 1, depth: 1),
                          set: { e in e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 2)
                            e.setBytes(&dp, length: MemoryLayout<DgP>.stride, index: 3) }, wIndex: 1))
      }
    }
    func run(_ v: Variant) -> Double {
      let cb = q.makeCommandBuffer()!
      let e = cb.makeComputeCommandEncoder(dispatchType: .serial)!
      e.setComputePipelineState(v.pso); v.set(e)
      let reps = copies * 2
      for r in 0..<reps { e.setBuffer(ws[r % copies], offset: 0, index: v.wIndex); e.dispatchThreadgroups(v.grid, threadsPerThreadgroup: v.threads) }
      e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
      return (cb.gpuEndTime - cb.gpuStartTime) / Double(reps) * 1e6
    }
    for v in vs { _ = run(v) }
    var t = [[Double]](repeating: [], count: vs.count)
    for _ in 0..<7 { for (i, v) in vs.enumerated() { t[i].append(run(v)) } }
    let base = t[0].sorted()[3]
    var line = String(format: "M=%3d %-14@ llama %7.1f us |", m, label, base)
    for i in 1..<vs.count { let mm = t[i].sorted()[3]; line += String(format: " %@ %+.1f%%", vs[i].name.replacingOccurrences(of: "ours steel ", with: ""), (mm / base - 1) * 100) }
    print(line)
  }
}
