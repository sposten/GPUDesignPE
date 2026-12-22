// gpubench: small Metal compute experiments for the Pro Enough GPU guide.
// Build:  xcrun swiftc -O gpubench.swift -o gpubench
// Run:    ./gpubench            (or ./gpubench divergence stride ...)
// Shaders are compiled at run time from the string below, so you only need the
// Swift compiler, not the offline `metal` tool.
import Foundation
import Metal
import MetalPerformanceShadersGraph

let shaders = """
#include <metal_stdlib>
using namespace metal;

// 1. Peak arithmetic: four independent chains of 4-wide multiply-adds.
template <typename V, typename S>
void peak(device float *out, constant float2 &c, constant uint &iters, uint id) {
    S a = S(c.x), b = S(c.y);
    V p = V(S(id & 7)), q = p + S(1), r = p + S(2), s = p + S(3);
    for (uint i = 0; i < iters; i++) {
        p = fma(p, V(a), V(b)); q = fma(q, V(a), V(b));
        r = fma(r, V(a), V(b)); s = fma(s, V(a), V(b));
    }
    V t = p + q + r + s;
    float v = float(t.x + t.y + t.z + t.w);
    if (v == 12344.0f) out[0] = v;              // (almost) never true; keeps the work alive
}
kernel void peak32(device float *out [[buffer(0)]], constant float2 &c [[buffer(1)]],
                   constant uint &iters [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    peak<float4, float>(out, c, iters, id);
}
kernel void peak16(device float *out [[buffer(0)]], constant float2 &c [[buffer(1)]],
                   constant uint &iters [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    peak<half4, half>(out, c, iters, id);
}

// 2. Divergence: two equally long but different loops. Thread `id` goes left
//    when (id / run) is even.
kernel void divergence(device float *out [[buffer(0)]], constant float2 &c [[buffer(1)]],
                       constant uint &iters [[buffer(2)]], constant uint &run [[buffer(3)]],
                       uint id [[thread_position_in_grid]]) {
    float x = float(id & 1023) / 1024.0f;
    if (((id / run) & 1) == 0) {
        for (uint i = 0; i < iters; i++) x = fma(x, c.x, c.y);
    } else {
        for (uint i = 0; i < iters; i++) x = fma(-x, x, c.x);
    }
    out[id] = x;
}

// 3. Uneven loops: each thread's trip count comes from memory.
kernel void uneven(device float *out [[buffer(0)]], constant float2 &c [[buffer(1)]],
                   device const uint *trips [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    float x = float(id & 1023) / 1024.0f;
    uint n = trips[id];
    for (uint i = 0; i < n; i++) x = fma(x, c.x, c.y);
    out[id] = x;
}

// 4. Stride: every thread reads 64 words; neighbors in a SIMD-group are
//    `stride` words apart. The number of reads never changes.
kernel void stride_read(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                        constant uint &stride [[buffer(2)]], uint id [[thread_position_in_grid]],
                        uint n [[threads_per_grid]]) {
    float sum = 0;
    for (uint k = 0; k < 64; k++) sum += in[(id + k * n) * stride];
    if (sum == 12345.678f) out[0] = sum;
}

// 5. Latency: one thread follows a chain of indices; each load needs the last one.
kernel void chase(device const uint *next [[buffer(0)]], device uint *out [[buffer(1)]],
                  constant uint &steps [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    uint i = 0;
    for (uint k = 0; k < steps; k++) i = next[i];
    out[id] = i;
}

// 6. Intensity: load 16 bytes, then do `mads` 4-wide multiply-adds on them.
kernel void intensity(device const float4 *in [[buffer(0)]], device float *out [[buffer(1)]],
                      constant float2 &c [[buffer(2)]], constant uint &mads [[buffer(3)]],
                      uint id [[thread_position_in_grid]]) {
    float4 x = in[id];
    for (uint i = 0; i < mads; i++) x = fma(x, float4(c.x), float4(c.y));
    if (x.x + x.y + x.z + x.w == 12345.678f) out[0] = x.x;
}
"""

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let options = MTLCompileOptions()
options.mathMode = .safe                         // don't let the compiler bend the math
let library = try! device.makeLibrary(source: shaders, options: options)

func pipeline(_ name: String) -> MTLComputePipelineState {
    try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}
func buffer(_ bytes: Int) -> MTLBuffer {
    device.makeBuffer(length: bytes, options: .storageModeShared)!
}

/// Run one dispatch and return the seconds the GPU itself reports.
func gpuTime(_ p: MTLComputePipelineState, threads: Int, group: Int = 256,
             _ bind: (MTLComputeCommandEncoder) -> Void) -> Double {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(p)
    bind(enc)
    enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: min(group, threads), height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let e = cb.error { fatalError("\(e)") }
    return cb.gpuEndTime - cb.gpuStartTime
}

func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }
func fmt(_ x: Double, _ d: Int = 2) -> String { String(format: "%.\(d)f", x) }

/// Time every case `reps` times, going round all the cases each time so that a
/// busy moment on the machine doesn't land on just one of them.
func sweep(_ n: Int, reps: Int = 15, _ body: (Int) -> Double) -> [(med: Double, lo: Double, hi: Double)] {
    var t = Array(repeating: [Double](), count: n)
    for i in 0..<n { _ = body(i) }               // warm-up lap, thrown away
    for _ in 0..<reps { for i in 0..<n { t[i].append(body(i)) } }
    return t.map { (median($0), $0.min()!, $0.max()!) }
}

var constants = SIMD2<Float>(0.999, 0.001)
let small = buffer(1 << 26)
func u32(_ e: MTLComputeCommandEncoder, _ v: Int, _ i: Int) {
    var x = UInt32(v); e.setBytes(&x, length: 4, index: i)
}
func consts(_ e: MTLComputeCommandEncoder, _ i: Int) { e.setBytes(&constants, length: 8, index: i) }

func peakTest() {
    print("\n== peak multiply-add rate")
    let ps = [pipeline("peak32"), pipeline("peak16")]
    let threads = 1 << 20, iters = 2048
    let r = sweep(2) { i in
        gpuTime(ps[i], threads: threads) { e in
            e.setBuffer(small, offset: 0, index: 0); consts(e, 1); u32(e, iters, 2)
        }
    }
    let flops = Double(threads) * Double(iters) * 4 * 4 * 2
    for (i, n) in ["FP32", "FP16"].enumerated() {
        print("\(n)  median \(fmt(r[i].med*1e3)) ms  \(fmt(flops/r[i].med/1e12)) TFLOPS"
              + "  (range \(fmt(flops/r[i].hi/1e12))-\(fmt(flops/r[i].lo/1e12)))")
    }
}

func divergenceTest() {
    print("\n== divergence: threads alternate paths in runs of ...")
    let p = pipeline("divergence")
    print("SIMD-group width reported by Metal: \(p.threadExecutionWidth)")
    let runs = [1, 2, 4, 8, 16, 32, 64, 256, 1 << 30]
    let r = sweep(runs.count) { i in
        gpuTime(p, threads: 1 << 22) { e in
            e.setBuffer(small, offset: 0, index: 0); consts(e, 1); u32(e, 4096, 2); u32(e, runs[i], 3)
        }
    }
    let base = r.last!.med
    for (i, run) in runs.enumerated() {
        let name = run == 1 << 30 ? "all same" : "\(run)"
        print("run \(name)\tmedian \(fmt(r[i].med*1e3)) ms\t\(fmt(r[i].med/base))x"
              + "\t(range \(fmt(r[i].lo*1e3))-\(fmt(r[i].hi*1e3)))")
    }
}

func unevenTest() {
    print("\n== uneven loops: same trip counts, different order")
    let p = pipeline("uneven")
    let n = 1 << 20
    var rng = SystemRandomNumberGenerator()
    // An exponential spread: mostly short loops, a few long ones (mean about 1000).
    let trips = (0..<n).map { _ in
        UInt32(min(8000, -1000 * log(Double.random(in: 1e-9..<1, using: &rng)))) }
    let bufs = [trips, trips.sorted()].map {
        device.makeBuffer(bytes: $0, length: 4 * n, options: .storageModeShared)! }
    let r = sweep(2) { i in
        gpuTime(p, threads: n) { e in
            e.setBuffer(small, offset: 0, index: 0); consts(e, 1); e.setBuffer(bufs[i], offset: 0, index: 2)
        }
    }
    // What a 32-wide lockstep machine should do, from the trip counts alone.
    func lanes(_ t: [UInt32]) -> Double {
        var used = 0.0, paid = 0.0
        for s in stride(from: 0, to: n, by: 32) {
            let g = t[s..<s+32]
            used += g.reduce(0.0) { $0 + Double($1) }
            paid += 32 * Double(g.max()!)
        }
        return used / paid
    }
    print("shuffled  median \(fmt(r[0].med*1e3)) ms  predicted lane use \(fmt(100*lanes(trips), 1))%")
    print("sorted    median \(fmt(r[1].med*1e3)) ms  predicted lane use \(fmt(100*lanes(trips.sorted()), 1))%")
    print("speedup from sorting: \(fmt(r[0].med/r[1].med))x measured, "
          + "\(fmt(lanes(trips.sorted())/lanes(trips)))x predicted")
}

func strideTest() {
    print("\n== stride: 16.8 million 4-byte reads, neighbors `stride` words apart")
    let p = pipeline("stride_read")
    let threads = 1 << 18, reads = threads * 64
    let strides = [1, 2, 4, 8, 16, 32]
    let big = buffer(reads * 4 * strides.last!)          // 2 GB
    let words = big.contents().bindMemory(to: Float.self, capacity: big.length / 4)
    DispatchQueue.concurrentPerform(iterations: 64) { c in
        let step = big.length / 4 / 64
        for i in c*step..<(c+1)*step { words[i] = Float(i & 0xffff) }
    }
    let r = sweep(strides.count) { i in
        gpuTime(p, threads: threads) { e in
            e.setBuffer(big, offset: 0, index: 0); e.setBuffer(small, offset: 0, index: 1)
            u32(e, strides[i], 2)
        }
    }
    for (i, s) in strides.enumerated() {
        print("stride \(s)\tmedian \(fmt(r[i].med*1e3)) ms\t\(fmt(r[i].med/r[0].med))x"
              + "\tuseful \(fmt(Double(reads)*4/r[i].med/1e9, 0)) GB/s"
              + "\t(range \(fmt(r[i].lo*1e3))-\(fmt(r[i].hi*1e3)) ms)")
    }
}

func chaseTest() {
    print("\n== latency: one thread, one dependent load at a time")
    let p = pipeline("chase")
    let sizes = [8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288].map { $0 * 1024 }
    let steps = 1 << 16
    let bufs: [MTLBuffer] = sizes.map { bytes in
        let b = buffer(bytes), nodes = bytes / 128       // one node per 128 bytes
        let a = b.contents().bindMemory(to: UInt32.self, capacity: bytes / 4)
        var order = Array(1..<nodes); order.shuffle()
        var at = 0
        for n in order { a[at * 32] = UInt32(n * 32); at = n }
        a[at * 32] = 0
        return b
    }
    let r = sweep(sizes.count, reps: 9) { i in
        gpuTime(p, threads: 1) { e in
            e.setBuffer(bufs[i], offset: 0, index: 0); e.setBuffer(small, offset: 0, index: 1)
            u32(e, steps, 2)
        }
    }
    for (i, s) in sizes.enumerated() {
        let ns = 1e9 / Double(steps)
        print("\(s/1024) KB\tmedian \(fmt(r[i].med*ns, 0)) ns per load\t"
              + "(range \(fmt(r[i].lo*ns, 0))-\(fmt(r[i].hi*ns, 0)))")
    }
}

func intensityTest() {
    print("\n== roofline: 512 MB read once, `mads` multiply-adds per 16 bytes")
    let p = pipeline("intensity")
    let threads = 1 << 25
    let data = buffer(threads * 16)
    let w = data.contents().bindMemory(to: Float.self, capacity: threads * 4)
    DispatchQueue.concurrentPerform(iterations: 64) { c in
        let step = threads * 4 / 64
        for i in c*step..<(c+1)*step { w[i] = Float(i & 0xffff) / 65536 }
    }
    let mads = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    let r = sweep(mads.count) { i in
        gpuTime(p, threads: threads) { e in
            e.setBuffer(data, offset: 0, index: 0); e.setBuffer(small, offset: 0, index: 1)
            consts(e, 2); u32(e, mads[i], 3)
        }
    }
    for (i, m) in mads.enumerated() {
        let flops = Double(threads) * Double(m) * 8, bytes = Double(threads) * 16
        print("flops/byte \(fmt(flops/bytes, 1))\tmedian \(fmt(r[i].med*1e3)) ms"
              + "\t\(fmt(flops/r[i].med/1e12, 3)) TFLOPS\t\(fmt(bytes/r[i].med/1e9, 0)) GB/s")
    }
}

func matmulTest() {
    print("\n== 4096 x 4096 matrix multiply through Apple's MPSGraph")
    let n = 4096
    for (name, type, size) in [("FP32", MPSDataType.float32, 4), ("FP16", MPSDataType.float16, 2)] {
        let g = MPSGraph()
        let shape = [NSNumber(value: n), NSNumber(value: n)]
        let a = g.placeholder(shape: shape, dataType: type, name: nil)
        let b = g.placeholder(shape: shape, dataType: type, name: nil)
        let c = g.matrixMultiplication(primary: a, secondary: b, name: nil)
        func input() -> MPSGraphTensorData {
            let m = buffer(n * n * size)
            if size == 4 {
                let p = m.contents().bindMemory(to: Float.self, capacity: n*n)
                for i in 0..<n*n { p[i] = Float(i % 7) / 100 }
            } else {
                let p = m.contents().bindMemory(to: Float16.self, capacity: n*n)
                for i in 0..<n*n { p[i] = Float16(i % 7) / 100 }
            }
            return MPSGraphTensorData(m, shape: shape, dataType: type)
        }
        let out = MPSGraphTensorData(buffer(n * n * size), shape: shape, dataType: type)
        let feeds = [a: input(), b: input()]
        var times = [Double]()
        for rep in 0..<18 {
            let cb = queue.makeCommandBuffer()!
            let mps = MPSCommandBuffer(commandBuffer: cb)
            g.encode(to: mps, feeds: feeds, targetOperations: nil,
                     resultsDictionary: [c: out], executionDescriptor: nil)
            let root = mps.rootCommandBuffer
            mps.commit()
            root.waitUntilCompleted()
            if rep >= 3 { times.append(root.gpuEndTime - root.gpuStartTime) }
        }
        let flops = 2 * Double(n) * Double(n) * Double(n), m = median(times)
        print("\(name)  median \(fmt(m*1e3)) ms  \(fmt(flops/m/1e12)) TFLOPS"
              + "  (best \(fmt(flops/times.min()!/1e12)))")
    }
}

let tests: [(String, () -> Void)] = [
    ("peak", peakTest), ("divergence", divergenceTest), ("uneven", unevenTest),
    ("stride", strideTest), ("chase", chaseTest), ("intensity", intensityTest),
    ("matmul", matmulTest)]
let wanted = CommandLine.arguments.dropFirst()
print("GPU: \(device.name), \(ProcessInfo.processInfo.operatingSystemVersionString)")
for (name, run) in tests where wanted.isEmpty || wanted.contains(name) { run() }
