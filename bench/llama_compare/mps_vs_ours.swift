// I4.60a (docs/impl-notes/beating-llama-cpp.md): Apple's closed-source GPU kernels vs ours on Qwen3-ASR's f16 LM shapes:
// MPSMatrixMultiplication / MPSMatrixVectorMultiplication (MPS) and a compiled MPSGraph matmul vs our steel [N, K] GEMMs
// (lk_f16o_gemm_{32x32,64x64}_nt) and the K-split GEMV (lk_f16o_gemv_ks_8x1). f16 inputs / outputs everywhere; weights
// [N, K] (HF Linear layout, transposed right operand). Cold weights (distinct copies >= 256 MB, every read is DRAM),
// variants interleaved per round (same clock state), median of 7 rounds of `reps` back-to-back calls in one command
// buffer each; time = command buffer GPU time / reps (MPSGraph: wall time / reps, it may split command buffers).
// Accuracy: max |y - y_f64| / max |y_f64| over a few outputs (f16 accumulation shows up as ~1e-2).
// build: swiftc -O bench/llama_compare/mps_vs_ours.swift -o mps_vs_ours   run: ./mps_vs_ours <lokinfer.metallib> [M...]
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

let dev = MTLCreateSystemDefaultDevice()!
let ourLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let q = dev.makeCommandQueue()!
let ms: [Int] = CommandLine.arguments.count > 2 ? CommandLine.arguments[2...].map { Int($0)! } : [1, 50, 149, 401, 2048]

struct GemmParams {  // LkF16oGemmParams / OptGemmParams
  var M: Int32, N: Int32, K: Int32, lda: Int32, ldb: Int32, ldd: Int32, ldr: Int32, tiles_n: Int32, tiles_m: Int32,
    swizzle_log: Int32, gemm_k_iterations: Int32
  var has_bias: UInt32 = 0, act: UInt32 = 0, has_res: UInt32 = 0, has_clamp: UInt32 = 0
  var lim: Float = 0
  var shift_m: UInt32 = 1  // mac-gpu default f16.steel_shift_m = 1
}
struct NkParams { var k: UInt32, n: UInt32, hasRes: UInt32, eps: Float, vec: UInt32 }

func halfBits(_ f: Float) -> UInt16 { Float16(f).bitPattern }
func filled(_ count: Int, seed: Int) -> MTLBuffer {  // values in [-0.05, 0.05], mixed signs
  let b = dev.makeBuffer(length: count * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
  var s = UInt64(seed &* 2654435761 &+ 1)
  for i in 0..<count { s = s &* 6364136223846793005 &+ 1442695040888963407; p[i] = halfBits(Float(Int64(s >> 41) % 1001 - 500) * 1e-4) }
  return b
}
func h(_ b: MTLBuffer, _ i: Int) -> Double { Double(Float(Float16(bitPattern: b.contents().bindMemory(to: UInt16.self, capacity: i + 1)[i]))) }

enum Kind { case enc(MTLComputePipelineState, MTLSize, MTLSize, (MTLComputeCommandEncoder) -> Void, Int)  // ours
            case cb((MTLCommandBuffer, MTLBuffer) -> Void)  // MPS kernel encoding into the command buffer
            case wall((MTLBuffer) -> Void) }  // MPSGraph: runs synchronously one call per invocation batch
struct Variant { let name: String; let kind: Kind }

func pso(_ n: String) -> MTLComputePipelineState? { ourLib.makeFunction(name: n).flatMap { try? dev.makeComputePipelineState(function: $0) } }

let shapes: [(String, Int, Int)] = [("q / o", 2048, 2048), ("k / v", 2048, 1024), ("qkv fused", 2048, 4096),
                                    ("gate|up fused", 2048, 12288), ("down", 6144, 2048), ("lm head", 2048, 151936)]
let graphCache = NSMutableDictionary()
for m in ms {
  let x = filled(m * 6144, seed: 7)
  let out = dev.makeBuffer(length: m * 151936 * 2, options: .storageModeShared)!
  for (label, k, n) in shapes {
    if label == "lm head" && m != 1 { continue }  // the LM head runs on the last row only
    let wbytes = k * n * 2
    let copies = max(2, (256 << 20) / wbytes)
    let ws = (0..<copies).map { filled(k * n, seed: 100 + $0) }
    let reps = max(copies * 2, 8)
    var vs: [Variant] = []
    if m == 1 {
      var np = NkParams(k: UInt32(k), n: UInt32(n), hasRes: 0, eps: 0, vec: 1)
      if let p = pso("lk_f16o_gemv_ks_8x1") {
        vs.append(Variant(name: "ours gemv_ks_8x1", kind: .enc(p, MTLSize(width: n, height: 1, depth: 1), MTLSize(width: 256, height: 1, depth: 1), { e in
          e.setBuffer(x, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 2); e.setBuffer(out, offset: 0, index: 3)
          e.setBytes(&np, length: MemoryLayout<NkParams>.stride, index: 4) }, 1)))
      }
      let mv = MPSMatrixVectorMultiplication(device: dev, transpose: false, rows: n, columns: k, alpha: 1, beta: 0)
      let xv = MPSVector(buffer: x, descriptor: MPSVectorDescriptor(length: k, dataType: .float16))
      let yv = MPSVector(buffer: out, descriptor: MPSVectorDescriptor(length: n, dataType: .float16))
      vs.append(Variant(name: "MPS MatrixVector", kind: .cb({ cb, w in
        mv.encode(commandBuffer: cb, inputMatrix: MPSMatrix(buffer: w, descriptor: MPSMatrixDescriptor(rows: n, columns: k, rowBytes: k * 2, dataType: .float16)),
                  inputVector: xv, resultVector: yv) })))
    } else {
      let big = m >= 0 && ((m + 63) / 64) * ((n + 63) / 64) >= 24
      let swzs = (ProcessInfo.processInfo.environment["SWZ"] ?? "0").split(separator: ",").map { Int($0)! }
      var extra: [(String, Int, Int, Int, Int)] = []
      for t in (ProcessInfo.processInfo.environment["TILES"] ?? "").split(separator: ",") {  // BMxBNxBK_WMxWN
        let v = t.split(whereSeparator: { $0 == "x" || $0 == "_" }).map { Int($0)! }
        extra.append((String(t), v[0], v[1], v[2], v[3] * v[4] * 32))
      }
      for (nm, bm, bn, bk, thr) in (big ? [("64x64", 64, 64, 32, 128), ("32x32", 32, 32, 32, 128)] : [("32x32", 32, 32, 32, 128)]) + (big ? extra : []) {
       for sw in (nm == "64x64" ? swzs : [0]) {
        guard let p = pso("lk_f16o_gemm_\(nm)_nt") else { print("missing lk_f16o_gemm_\(nm)_nt"); continue }
        let tn = (n + bn - 1) / bn, tm = (m + bm - 1) / bm
        var gp = GemmParams(M: Int32(m), N: Int32(n), K: Int32(k), lda: Int32(k), ldb: Int32(k), ldd: Int32(n), ldr: Int32(n),
                            tiles_n: Int32(tn), tiles_m: Int32(tm), swizzle_log: Int32(sw), gemm_k_iterations: Int32(k / bk))
        vs.append(Variant(name: "ours steel \(nm)_nt" + (sw > 0 ? " swz\(sw)" : ""), kind: .enc(p, MTLSize(width: tn << sw, height: (tm + (1 << sw) - 1) >> sw, depth: 1), MTLSize(width: thr, height: 1, depth: 1), { e in
          e.setBuffer(x, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 2); e.setBuffer(out, offset: 0, index: 3)
          e.setBuffer(out, offset: 0, index: 4); e.setBytes(&gp, length: MemoryLayout<GemmParams>.stride, index: 5) }, 1)))
       }
      }
    }
    // experimental kernels from another metallib (ALIB=path, AKERNELS=name:BM:BN:threads,...): A, W, D, {M, N, K}
    if m > 1, let alib = ProcessInfo.processInfo.environment["ALIB"], let lib = try? dev.makeLibrary(URL: URL(fileURLWithPath: alib)) {
      for spec in (ProcessInfo.processInfo.environment["AKERNELS"] ?? "").split(separator: ",") {
        let f = spec.split(separator: ":"); let (bm, bn, thr) = (Int(f[1])!, Int(f[2])!, Int(f[3])!)
        guard m % bm == 0, n % bn == 0, let fn = lib.makeFunction(name: String(f[0])), let p = try? dev.makeComputePipelineState(function: fn) else { continue }
        var ap: (UInt32, UInt32, UInt32) = (UInt32(m), UInt32(n), UInt32(k))
        vs.append(Variant(name: String(f[0]), kind: .enc(p, MTLSize(width: n / bn, height: m / bm, depth: 1), MTLSize(width: thr, height: 1, depth: 1), { e in
          e.setBuffer(x, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 2)
          e.setBytes(&ap, length: 12, index: 3) }, 1)))
      }
    }
    // MPS GEMM (also at M = 1: what an MPS-based framework would run for a 1-row matmul)
    let mm = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: true, resultRows: m, resultColumns: n,
                                     interiorColumns: k, alpha: 1, beta: 0)
    let xa = MPSMatrix(buffer: x, descriptor: MPSMatrixDescriptor(rows: m, columns: k, rowBytes: k * 2, dataType: .float16))
    let yc = MPSMatrix(buffer: out, descriptor: MPSMatrixDescriptor(rows: m, columns: n, rowBytes: n * 2, dataType: .float16))
    vs.append(Variant(name: "MPS MatrixMultiplication", kind: .cb({ cb, w in
      mm.encode(commandBuffer: cb, leftMatrix: xa, rightMatrix: MPSMatrix(buffer: w, descriptor: MPSMatrixDescriptor(rows: n, columns: k, rowBytes: k * 2, dataType: .float16)),
                resultMatrix: yc) })))
    // MPSNDArrayMatrixMultiplication (the NDArray kernel family MPSGraph uses), weights transposed by the descriptor
    if m > 1 {
      let nd = MPSNDArrayMatrixMultiplication(device: dev, sourceCount: 2)
      func ndd(_ rows: Int, _ cols: Int) -> MPSNDArrayDescriptor {  // row-major [rows, cols]: dimension 0 = fastest = cols
        var sz = [cols, rows]
        let d = MPSNDArrayDescriptor(dataType: .float16, dimensionCount: 2, dimensionSizes: &sz); d.preferPackedRows = true; return d
      }
      let ad = ndd(m, k)
      let xa2 = MPSNDArray(buffer: x, offset: 0, descriptor: ad)
      let od = ndd(m, n)
      let yo = MPSNDArray(buffer: out, offset: 0, descriptor: od)
      let wnd = ws.map { w -> MPSNDArray in
        let d = ndd(n, k)  // physical [N, K]
        d.transposeDimension(0, withDimension: 1)  // logical [K, N]
        return MPSNDArray(buffer: w, offset: 0, descriptor: d)
      }
      vs.append(Variant(name: "MPS NDArray MatMul", kind: .cb({ cb, w in
        let i = ws.firstIndex(where: { $0 === w })!
        nd.encode(to: cb, sourceArrays: [xa2, wnd[i]], destinationArray: yo) })))
    }
    // MPSGraph matmul, compiled once for the shape
    let g = MPSGraph()
    let ta = g.placeholder(shape: [NSNumber(value: m), NSNumber(value: k)], dataType: .float16, name: "x")
    let tw = g.placeholder(shape: [NSNumber(value: n), NSNumber(value: k)], dataType: .float16, name: "w")
    let ty = g.matrixMultiplication(primary: ta, secondary: g.transposeTensor(tw, dimension: 0, withDimension: 1, name: nil), name: nil)
    let feeds: [MPSGraphTensor: MPSGraphShapedType] = [ta: MPSGraphShapedType(shape: ta.shape, dataType: .float16),
                                                        tw: MPSGraphShapedType(shape: tw.shape, dataType: .float16)]
    // optimization level 0: GPU only (level 1 may place all-f16 work on the Neural Engine: philipturner's GEMM gist)
    let cd = MPSGraphCompilationDescriptor(); cd.optimizationLevel = .level0
    let exe = g.compile(with: MPSGraphDevice(mtlDevice: dev), feeds: feeds, targetTensors: [ty], targetOperations: nil, compilationDescriptor: cd)
    let xd = MPSGraphTensorData(x, shape: ta.shape!, dataType: .float16)
    let yd = MPSGraphTensorData(out, shape: [NSNumber(value: m), NSNumber(value: n)], dataType: .float16)
    let wds = ws.map { MPSGraphTensorData($0, shape: tw.shape!, dataType: .float16) }
    graphCache[label] = exe
    vs.append(Variant(name: "MPSGraph matmul", kind: .wall({ w in
      let i = ws.firstIndex(where: { $0 === w })!
      let cb = MPSCommandBuffer(from: q)
      _ = exe.encode(to: cb, inputs: [xd, wds[i]], results: [yd], executionDescriptor: nil)
      cb.commit() })))

    func run(_ v: Variant) -> Double {
      switch v.kind {
      case let .enc(p, grid, thr, set, wi):
        let cb = q.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: .serial)!
        e.setComputePipelineState(p); set(e)
        for r in 0..<reps { e.setBuffer(ws[r % copies], offset: 0, index: wi); e.dispatchThreadgroups(grid, threadsPerThreadgroup: thr) }
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) / Double(reps) * 1e6
      case let .cb(enc):
        let cb = q.makeCommandBuffer()!
        for r in 0..<reps { enc(cb, ws[r % copies]) }
        cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) / Double(reps) * 1e6
      case let .wall(call):
        let t0 = DispatchTime.now().uptimeNanoseconds
        for r in 0..<reps { call(ws[r % copies]) }
        let cb = q.makeCommandBuffer()!; cb.commit(); cb.waitUntilCompleted()  // queue order: waits for the graph's work
        return Double(DispatchTime.now().uptimeNanoseconds - t0) / Double(reps) / 1e3
      }
    }
    // accuracy on the first weight copy: a few outputs of row 0 and the last row vs f64
    func relErr() -> Double {
      var worst = 0.0, scale = 0.0
      for (row, col) in [(0, 0), (0, n / 2), (0, n - 1), (m - 1, 7), (m - 1, n - 3)] {
        var ref = 0.0
        for kk in 0..<k { ref += h(x, row * k + kk) * h(ws[0], col * k + kk) }
        worst = max(worst, abs(h(out, row * n + col) - ref)); scale = max(scale, abs(ref))
      }
      return worst / max(scale, 1e-30)
    }
    var errs: [String] = []
    for v in vs {
      switch v.kind {  // one call on copy 0, then check
      case let .enc(p, grid, thr, set, wi):
        let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(p); set(e); e.setBuffer(ws[0], offset: 0, index: wi); e.dispatchThreadgroups(grid, threadsPerThreadgroup: thr)
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
      case let .cb(enc): let cb = q.makeCommandBuffer()!; enc(cb, ws[0]); cb.commit(); cb.waitUntilCompleted()
      case let .wall(call): call(ws[0]); let cb = q.makeCommandBuffer()!; cb.commit(); cb.waitUntilCompleted()
      }
      errs.append(String(format: "%.0e", relErr()))
      _ = run(v)
    }
    var t = [[Double]](repeating: [], count: vs.count)
    for _ in 0..<7 { for (i, v) in vs.enumerated() { t[i].append(run(v)) } }
    let med = t.map { $0.sorted()[3] }
    let best = med.min()!
    print(String(format: "M=%4d %-14@ K=%5d N=%6d", m, label, k, n))
    for (i, v) in vs.enumerated() {
      let s = med[i]
      let flops = 2.0 * Double(m * n * k), bytes = Double(wbytes + m * k * 2 + m * n * 2)
      print(String(format: "   %-28@ %9.2f us  %6.2f TF/s  %5.0f GB/s  err %@  %+6.1f %% vs ours[0]%@", v.name, s, flops / s / 1e6,
                   bytes / s / 1e3, errs[i], (s / med[0] - 1) * 100, s == best ? "  <- best" : ""))
    }
    fflush(stdout)
  }
}
