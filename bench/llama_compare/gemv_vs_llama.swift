// I4.48 (docs/impl-notes/beating-llama-cpp.md): llama.cpp's decode GEMV (kernel_mul_mv_f16_f32_4, [N, K] f16 weights, f32 x) vs ours (lk_f16o_gemv_c{cw}
// on [K, N], lk_f16o_gemv_nk_{sg}x{r} on [N, K]) on Qwen3-ASR's decode shapes. Cold weights: distinct copies >= 256 MB
// per variant (every read is DRAM, as in decode). Variants alternate within each round (same clock state); serial
// dispatches (one GEMV after another, as in a dependent decode chain); GPU timestamps; median of 9 rounds.
// args: llama metallib, lokinfer metallib
import Metal
import Foundation

let dev = MTLCreateSystemDefaultDevice()!
let llamaLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let ourLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[2]))
let q = dev.makeCommandQueue()!

struct LlamaArgs {  // ggml_metal_kargs_mul_mv
  var ne00: Int32, ne01: Int32, ne02: Int32
  var nb00: UInt64, nb01: UInt64, nb02: UInt64, nb03: UInt64
  var ne10: Int32, ne11: Int32, ne12: Int32
  var nb10: UInt64, nb11: UInt64, nb12: UInt64, nb13: UInt64
  var ne0: Int32, ne1: Int32, nr0: Int32
  var r2: Int16, r3: Int16
}
struct KnParams { var k: UInt32, n: UInt32, ldw: UInt32, hasBias: UInt32, act: UInt32, hasRes: UInt32, hasClamp: UInt32, lim: Float }
struct NkParams { var k: UInt32, n: UInt32, hasRes: UInt32, eps: Float, vec: UInt32 }

func llamaPso() -> MTLComputePipelineState {
  let fc = MTLFunctionConstantValues()
  var nsg: Int16 = 4, nxpsg: Int16 = 0, one: Int16 = 1, split = false
  fc.setConstantValue(&nsg, type: .short, index: 600)
  fc.setConstantValue(&nxpsg, type: .short, index: 601)
  fc.setConstantValue(&one, type: .short, index: 602)
  fc.setConstantValue(&one, type: .short, index: 603)
  fc.setConstantValue(&one, type: .short, index: 604)
  fc.setConstantValue(&split, type: .bool, index: 605)
  let f = try! llamaLib.makeFunction(name: "kernel_mul_mv_f16_f32_4", constantValues: fc)
  return try! dev.makeComputePipelineState(function: f)
}
func ourPso(_ name: String) -> MTLComputePipelineState {
  return try! dev.makeComputePipelineState(function: ourLib.makeFunction(name: name)!)
}
let lp = llamaPso()

func filled(_ bytes: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: bytes / 2)
  for i in 0..<(bytes / 2) { p[i] = UInt16(0x2c00 + (i * 7) % 0x200) }  // small finite halves
  return b
}

struct Variant {
  let name: String
  let pso: MTLComputePipelineState
  let groups: Int, threads: Int
  let encode: (MTLComputeCommandEncoder, MTLBuffer) -> Void  // sets everything but the weights
  let weightIndex: Int
}

func cgemvCw(_ n: Int) -> Int {  // f16_gpu.cpp gemvCw, kOptGemvGroups = 128 (Mac)
  for cw in [16, 8, 4] where (n + 4 * cw - 1) / (4 * cw) >= 128 { return cw }
  return 2
}

let shapes: [(String, Int, Int)] = [("q / o", 2048, 2048), ("k / v", 2048, 1024), ("qkv fused", 2048, 4096),
                                    ("gate / up", 2048, 6144), ("gate|up fused", 2048, 12288), ("down", 6144, 2048)]
let xf16 = filled(8192 * 2), xf32 = dev.makeBuffer(length: 8192 * 4, options: .storageModeShared)!
let xp = xf32.contents().bindMemory(to: Float.self, capacity: 8192)
for i in 0..<8192 { xp[i] = Float(i % 13) * 0.01 }
let outBuf = dev.makeBuffer(length: 12288 * 4, options: .storageModeShared)!

for (label, k, n) in shapes {
  let wbytes = k * n * 2
  let copies = max(4, (256 << 20) / wbytes)
  let ws = (0..<copies).map { _ in filled(wbytes) }  // same bytes serve [K, N] and [N, K] (layout only changes order)
  var vs: [Variant] = []
  // llama.cpp
  var la = LlamaArgs(ne00: Int32(k), ne01: Int32(n), ne02: 1, nb00: 2, nb01: UInt64(k * 2), nb02: UInt64(k * n * 2),
                     nb03: UInt64(k * n * 2), ne10: Int32(k), ne11: 1, ne12: 1, nb10: 4, nb11: UInt64(k * 4),
                     nb12: UInt64(k * 4), nb13: UInt64(k * 4), ne0: Int32(n), ne1: 1, nr0: 2, r2: 1, r3: 1)
  vs.append(Variant(name: "llama mul_mv_f16_f32_4 (4 sg, 2 rows)", pso: lp, groups: (n + 1) / 2, threads: 128, encode: { e, _ in
    e.setBytes(&la, length: MemoryLayout<LlamaArgs>.stride, index: 0)
    e.setBuffer(xf32, offset: 0, index: 2); e.setBuffer(outBuf, offset: 0, index: 3)
    e.setThreadgroupMemoryLength(256, index: 0)
  }, weightIndex: 1))
  // ours [K, N]
  let cw = cgemvCw(n)
  var kp = KnParams(k: UInt32(k), n: UInt32(n), ldw: UInt32(n), hasBias: 0, act: 0, hasRes: 0, hasClamp: 0, lim: 0)
  vs.append(Variant(name: "ours kn gemv_c\(cw) [K,N]", pso: ourPso("lk_f16o_gemv_c\(cw)"), groups: (n + 4 * cw - 1) / (4 * cw),
                    threads: 256, encode: { e, _ in
    e.setBuffer(xf16, offset: 0, index: 0); e.setBuffer(outBuf, offset: 0, index: 2); e.setBuffer(outBuf, offset: 0, index: 3)
    e.setBuffer(outBuf, offset: 0, index: 4); e.setBytes(&kp, length: MemoryLayout<KnParams>.stride, index: 5)
  }, weightIndex: 1))
  // ours [N, K], several shapes
  for (sg, r) in [(4, 2), (2, 4)] {
    var np = NkParams(k: UInt32(k), n: UInt32(n), hasRes: 0, eps: 0, vec: 1)
    vs.append(Variant(name: "ours nk gemv_nk_\(sg)x\(r) [N,K]", pso: ourPso("lk_f16o_gemv_nk_\(sg)x\(r)"),
                      groups: (n + sg * r - 1) / (sg * r), threads: sg * 32, encode: { e, _ in
      e.setBuffer(xf16, offset: 0, index: 0); e.setBuffer(outBuf, offset: 0, index: 2); e.setBuffer(outBuf, offset: 0, index: 3)
      e.setBytes(&np, length: MemoryLayout<NkParams>.stride, index: 4)
    }, weightIndex: 1))
  }
  for (nsg, nr) in [(4, 2), (4, 1), (4, 4), (2, 2), (2, 4), (8, 1), (8, 2)] {
    var np = NkParams(k: UInt32(k), n: UInt32(n), hasRes: 0, eps: 0, vec: 1)
    vs.append(Variant(name: "ours KS gemv_ks_\(nsg)x\(nr) [N,K]", pso: ourPso("lk_f16o_gemv_ks_\(nsg)x\(nr)"),
                      groups: (n + nr - 1) / nr, threads: nsg * 32, encode: { e, _ in
      e.setBuffer(xf16, offset: 0, index: 0); e.setBuffer(outBuf, offset: 0, index: 2); e.setBuffer(outBuf, offset: 0, index: 3)
      e.setBytes(&np, length: MemoryLayout<NkParams>.stride, index: 4)
    }, weightIndex: 1))
  }
  func run(_ v: Variant) -> Double {
    let cb = q.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder(dispatchType: .serial)!
    e.setComputePipelineState(v.pso)
    v.encode(e, ws[0])
    let reps = copies * 3
    for r in 0..<reps {
      e.setBuffer(ws[r % copies], offset: 0, index: v.weightIndex)
      e.dispatchThreadgroups(MTLSize(width: v.groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: v.threads, height: 1, depth: 1))
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) / Double(reps) * 1e6
  }
  for v in vs { _ = run(v) }
  var t = [[Double]](repeating: [], count: vs.count)
  for _ in 0..<9 { for (i, v) in vs.enumerated() { t[i].append(run(v)) } }
  print(String(format: "== %@  K=%d N=%d (%.1f MB, %d copies)", label, k, n, Double(wbytes) / 1e6, copies))
  let base = t[0].sorted()[4]
  for (i, v) in vs.enumerated() {
    let m = t[i].sorted()[4]
    print(String(format: "   %-40@ %8.2f us  %6.0f GB/s  %+6.1f %% vs llama", v.name, m, Double(wbytes) / m / 1e3, (m / base - 1) * 100))
  }
}
