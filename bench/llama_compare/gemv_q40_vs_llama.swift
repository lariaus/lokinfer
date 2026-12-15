// docs/impl-notes/beating-llama-cpp.md section 3: llama.cpp's Q4_0 decode GEMV (kernel_mul_mv_q4_0_f32: 18-byte
// block_q4_0 {f16 d, 16 bytes of nibbles: value i in the low nibble of byte i for i < 16, the high nibble of byte i - 16
// for i >= 16}, f32 x -> f32 out) vs ours (lk_q40_gemv_ks_*: planar q u8 [N, K / 2] with value 2i / 2i + 1 in the
// low / high nibble of byte i, scales f16 [N, K / 32], f16 x -> f16 out) on Gemma 4 31B's decode shapes.
// Same random weights in both layouts; each variant checked once per shape against llama.cpp's output (and a CPU
// reference on a few rows) before timing. Cold weights: distinct copies >= 256 MB per variant (every read is DRAM, as
// in decode); variants alternate within each round (same clock state); serial dispatches (a dependent chain); GPU
// timestamps; median of 9 rounds.
// llama.cpp's dispatch (ggml-metal-device.cpp get_pipeline_mul_mv + ggml-metal-ops.cpp mul_mat_mv, ne11 = 1): function
// constants nsg = N_SG_Q4_0 (2), ne12 = r2 = r3 = 1, split = false; nr0 = N_R0_Q4_0 (4) rows per simdgroup, no
// threadgroup memory; grid ceil(N / (nr0 nsg)) x 1 x 1, threads 32 x nsg x 1.
// Ours (f16_gpu.cpp encodeGemvQ8): buffers x 0, q 1, sc 2, bi 3 (unused by Q4_0), out 4, res 5; params {k, n, has_res}
// at 6; grid ceil(N / R) threadgroups of SG * 32 threads.
// args: llama metallib (mul_mv.metal compiled standalone), lokinfer metallib [shape filter, e.g. 8192x5376]
import Foundation
import Metal

let dev = MTLCreateSystemDefaultDevice()!
let llamaLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let ourLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[2]))
let only = CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : nil
let queue = dev.makeCommandQueue()!

struct LlamaArgs {  // ggml_metal_kargs_mul_mv
  var ne00: Int32, ne01: Int32, ne02: Int32
  var nb00: UInt64, nb01: UInt64, nb02: UInt64, nb03: UInt64
  var ne10: Int32, ne11: Int32, ne12: Int32
  var nb10: UInt64, nb11: UInt64, nb12: UInt64, nb13: UInt64
  var ne0: Int32, ne1: Int32, nr0: Int32
  var r2: Int16, r3: Int16
}
struct OurParams { var k: UInt32, n: UInt32, hasRes: UInt32 }  // LkQ8GemvParams

let llamaNsg = 2, llamaNr0 = 4  // N_SG_Q4_0, N_R0_Q4_0 (ggml-metal-impl.h)
func llamaPso() -> MTLComputePipelineState {
  let fc = MTLFunctionConstantValues()
  var nsg = Int16(llamaNsg), one: Int16 = 1, split = false
  fc.setConstantValue(&nsg, type: .short, index: 600)
  fc.setConstantValue(&one, type: .short, index: 602)
  fc.setConstantValue(&one, type: .short, index: 603)
  fc.setConstantValue(&one, type: .short, index: 604)
  fc.setConstantValue(&split, type: .bool, index: 605)
  let f = try! llamaLib.makeFunction(name: "kernel_mul_mv_q4_0_f32", constantValues: fc)
  return try! dev.makeComputePipelineState(function: f)
}
let lp = llamaPso()

// our variants: lk_q40_gemv_ks_<SG>x<R>[v32] (LK_Q40_GEMV instantiations in kernels/gpu/f16_fused.metal)
let ours: [(String, Int, Int)] = [("4x4", 4, 4), ("4x2", 4, 2), ("2x4", 2, 4), ("8x1", 8, 1), ("4x2v32", 4, 2),
                                  ("8x2v32", 8, 2), ("4x4v32", 4, 4), ("2x4v32", 2, 4), ("4x8v32", 4, 8)]
let ourPsos = ours.map { v in try! dev.makeComputePipelineState(function: ourLib.makeFunction(name: "lk_q40_gemv_ks_" + v.0)!) }

// Gemma 4 31B decode shapes (N x K)
let shapes: [(Int, Int)] = [(8192, 5376), (4096, 5376), (16384, 5376), (2048, 5376), (5376, 8192), (5376, 16384),
                            (43008, 5376), (5376, 21504), (262144, 5376)]

func f16bits(_ f: Float) -> UInt16 { Float16(f).bitPattern }
func f32(_ h: UInt16) -> Float { Float(Float16(bitPattern: h)) }

struct Rng {
  var s: UInt64
  mutating func next() -> UInt64 {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17
    return s
  }
}

struct Variant {
  let name: String
  let pso: MTLComputePipelineState
  let groups: Int
  let threads: MTLSize
  let weights: [MTLBuffer]
  let encode: (MTLComputeCommandEncoder, MTLBuffer) -> Void  // binds everything for one dispatch on these weights
}

func gpuRun(_ v: Variant, reps: Int) -> Double {
  let cb = queue.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder(dispatchType: .serial)!
  e.setComputePipelineState(v.pso)
  for r in 0..<reps {
    v.encode(e, v.weights[r % v.weights.count])
    e.dispatchThreadgroups(MTLSize(width: v.groups, height: 1, depth: 1), threadsPerThreadgroup: v.threads)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if let err = cb.error { fatalError("\(v.name): \(err)") }
  return (cb.gpuEndTime - cb.gpuStartTime) / Double(reps) * 1e6
}

var rows: [String] = []
let header = "| shape (N x K) | llama us | best ours (name) us | ours/llama | " + ours.map { $0.0 }.joined(separator: " | ") + " |"
print("llama: kernel_mul_mv_q4_0_f32 (nsg \(llamaNsg), nr0 \(llamaNr0)); ours: lk_q40_gemv_ks_*; median of 9 rounds, GPU time per dispatch")

for (n, k) in shapes {
  if let o = only, o != "\(n)x\(k)" { continue }
  let nb = k / 32, qBytes = n * k / 2, scBytes = n * nb * 2, wbytes = qBytes + scBytes  // = n * nb * 18
  let copies = wbytes >= (256 << 20) ? 1 : max(2, ((256 << 20) + wbytes - 1) / wbytes)
  // master weights: random nibbles (our planar q) + random f16 scales, then the same values in llama's blocks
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
  // x: f16 values in [-1, 1]; llama's f32 x holds the same values
  let xh = dev.makeBuffer(length: k * 2, options: .storageModeShared)!, xf = dev.makeBuffer(length: k * 4, options: .storageModeShared)!
  let xhp = xh.contents().bindMemory(to: UInt16.self, capacity: k), xfp = xf.contents().bindMemory(to: Float.self, capacity: k)
  for i in 0..<k {
    xhp[i] = f16bits(Float(rng.next() & 0xffff) / 32767.5 - 1.0)
    xfp[i] = f32(xhp[i])
  }
  let outL = dev.makeBuffer(length: n * 4, options: .storageModeShared)!, outO = dev.makeBuffer(length: n * 2, options: .storageModeShared)!

  var vs: [Variant] = []
  var la = LlamaArgs(ne00: Int32(k), ne01: Int32(n), ne02: 1, nb00: 18, nb01: UInt64(nb * 18), nb02: UInt64(wbytes),
                     nb03: UInt64(wbytes), ne10: Int32(k), ne11: 1, ne12: 1, nb10: 4, nb11: UInt64(k * 4),
                     nb12: UInt64(k * 4), nb13: UInt64(k * 4), ne0: Int32(n), ne1: 1, nr0: Int32(llamaNr0), r2: 1, r3: 1)
  vs.append(Variant(name: "llama", pso: lp, groups: (n + llamaNr0 * llamaNsg - 1) / (llamaNr0 * llamaNsg),
                    threads: MTLSize(width: 32, height: llamaNsg, depth: 1), weights: llWs, encode: { e, w in
    e.setBytes(&la, length: MemoryLayout<LlamaArgs>.stride, index: 0)
    e.setBuffer(w, offset: 0, index: 1); e.setBuffer(xf, offset: 0, index: 2); e.setBuffer(outL, offset: 0, index: 3)
  }))
  var op = OurParams(k: UInt32(k), n: UInt32(n), hasRes: 0)
  for (i, v) in ours.enumerated() {
    vs.append(Variant(name: v.0, pso: ourPsos[i], groups: (n + v.2 - 1) / v.2, threads: MTLSize(width: v.1 * 32, height: 1, depth: 1),
                      weights: ourWs, encode: { e, w in
      e.setBuffer(xh, offset: 0, index: 0); e.setBuffer(w, offset: 0, index: 1); e.setBuffer(w, offset: qBytes, index: 2)
      e.setBuffer(w, offset: qBytes, index: 3); e.setBuffer(outO, offset: 0, index: 4); e.setBuffer(outO, offset: 0, index: 5)
      e.setBytes(&op, length: MemoryLayout<OurParams>.stride, index: 6)
    }))
  }

  // correctness: llama vs a CPU reference on sampled rows, then each of ours vs llama on every row
  _ = gpuRun(vs[0], reps: 1)
  let lo = outL.contents().bindMemory(to: Float.self, capacity: n)
  var refMax: Float = 0
  for i in 0..<n { refMax = max(refMax, abs(lo[i])) }
  var cpuErr: Float = 0
  for row in Array(0..<16) + Array((n - 16)..<n) {
    var acc: Double = 0
    for c in 0..<k {
      let v = Int((qo[row * (k / 2) + c / 2] >> (4 * UInt8(c & 1))) & 0xf) - 8
      acc += Double(f32(sc[row * nb + c / 32])) * Double(v) * Double(xfp[c])
    }
    cpuErr = max(cpuErr, abs(Float(acc) - lo[row]))
  }
  guard cpuErr <= 1e-3 * refMax else { fatalError("llama vs CPU reference: max err \(cpuErr), max |ref| \(refMax)") }
  for v in vs.dropFirst() {
    memset(outO.contents(), 0, n * 2)
    _ = gpuRun(v, reps: 1)
    let oo = outO.contents().bindMemory(to: UInt16.self, capacity: n)
    var err: Float = 0
    for i in 0..<n { err = max(err, abs(f32(oo[i]) - lo[i])) }
    guard err <= 1e-2 * refMax else { fatalError("\(v.name) \(n)x\(k): max err \(err) vs max |llama| \(refMax)") }
  }

  // timing
  let reps = max(3, copies * 3)
  for v in vs { _ = gpuRun(v, reps: reps) }
  var t = [[Double]](repeating: [], count: vs.count)
  for _ in 0..<9 { for (i, v) in vs.enumerated() { t[i].append(gpuRun(v, reps: reps)) } }
  let med = t.map { $0.sorted()[4] }
  let best = (1..<vs.count).min { med[$0] < med[$1] }!
  let row = String(format: "| %dx%d | %.1f | %@ %.1f | %.3f | ", n, k, med[0], vs[best].name, med[best], med[best] / med[0]) +
            (1..<vs.count).map { String(format: "%.1f", med[$0]) }.joined(separator: " | ") + " |"
  print(String(format: "%dx%d: %.1f MB, %d copies, llama %.0f GB/s, best ours %.0f GB/s, checks ok (llama vs CPU %.1e, max |out| %.2f)",
               n, k, Double(wbytes) / 1e6, copies, Double(wbytes) / med[0] / 1e3, Double(wbytes) / med[best] / 1e3, cpuErr, refMax))
  rows.append(row)
}
print("")
print(header)
print("|" + String(repeating: "---|", count: 4 + ours.count))
for r in rows { print(r) }
