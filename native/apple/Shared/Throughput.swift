import Foundation
import Metal

/// A local calibration using the same two backward kernels as the HTTPS worker.
/// Inputs are deterministic synthetic values. No pairing or model data required.
enum Throughput {
  struct Result: Codable {
    let device, operation, engine: String
    let rows, width, output, rank, thermal: Int
    let medianMs, p95Ms, rowsPerSecond, maxDifference: Double
    let samplesMs: [Double]

    var title: String {
      switch operation {
      case "o_proj": return "LoRA output"
      case "wq_a": return "DeepSeek query"
      case "wo_b": return "DeepSeek output"
      case "head": return "Small head"
      case "qwen4_head": return "Qwen4 head"
      case "deepseek_head": return "DeepSeek head"
      default: return operation
      }
    }
  }

  struct Inputs {
    var state: UInt64 = 0xc831_5b7d
    mutating func values(_ n: Int, _ scale: Float) -> [Float] {
      (0..<n).map { _ in
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return (Float(state >> 40) / 8_388_608 - 1) * scale
      }
    }
  }

  static func run(full: Bool = false, report: (Result) throws -> Void) throws {
    let device = MTLCreateSystemDefaultDevice()?.name ?? "CPU"
    let engines = try [Compute(.cpu), Compute(.gpu)]
    func check() throws {
      try Task.checkCancellation()
      if ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
      {
        throw WorkerError.message("Paused to cool down")
      }
    }
    func bench(_ label: String, _ spec: Shape, _ n: Int, _ body: (Compute) throws -> JobResult)
      throws
    {
      var reference: JobResult?
      for op in engines {
        try check()
        var last = try body(op)
        if reference == nil { reference = last }
        var times = [Double]()
        for _ in 0..<n {
          try check()
          let start = DispatchTime.now().uptimeNanoseconds
          last = try body(op)
          times.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
        }
        let invalid = WorkerError.message("Gradient check failed")
        var difference = 0.0
        guard let expected = reference, expected.arrays.keys == last.arrays.keys,
          expected.metrics.keys == last.metrics.keys
        else { throw invalid }
        for (key, values) in last.arrays {
          guard let other = expected.arrays[key], other.count == values.count else { throw invalid }
          for i in values.indices {
            let delta = abs(Double(values[i]) - Double(other[i]))
            guard delta <= 5e-5 + 5e-4 * abs(Double(other[i])) else { throw invalid }
            difference = max(difference, delta)
          }
        }
        for (key, value) in last.metrics {
          guard let other = expected.metrics[key], abs(value - other) <= 5e-5 + 5e-4 * abs(other)
          else { throw invalid }
        }
        let sorted = times.sorted()
        let median = sorted[n / 2]
        try report(
          Result(
            device: device, operation: label, engine: op.backend, rows: spec.rows,
            width: spec.width, output: spec.out ?? spec.vocab!, rank: spec.rank ?? 0,
            thermal: ProcessInfo.processInfo.thermalState.rawValue, medianMs: median,
            p95Ms: sorted[Int(ceil(0.95 * Double(n))) - 1],
            rowsPerSecond: 1000 * Double(spec.rows) / median, maxDifference: difference,
            samplesMs: times))
      }
    }
    var rng = Inputs()
    for (target, rows, d, o) in [
      ("o_proj", 160, 2048, 2048), ("wq_a", 64, 5120, 1280), ("wo_b", 64, 8192, 5120),
    ] {
      let spec = Shape(rows: rows, width: d, scale: 2, out: o, rank: 4, layer: 39, target: target)
      let x = rng.values(rows * d, 1)
      let dy = rng.values(rows * o, 0.005)
      let a = rng.values(d * 4, 0.025)
      let b = rng.values(4 * o, 0.025)
      try bench(target, spec, 31) { try $0.lora(spec: spec, x: x, dy: dy, a: a, b: b) }
    }
    var heads = [("head", 160, 2048, 8192)]
    if full { heads += [("qwen4_head", 160, 2048, 248320), ("deepseek_head", 64, 5120, 129280)] }
    for (label, n, d, v) in heads {
      try check()
      let half = v > 8192
      let spec = Shape(rows: n, width: d, scale: 1, vocab: v, dtype: half ? "f16" : "f32")
      let x = rng.values(n * d, 1)
      let labels = (0..<n).map { UInt32(($0 * 331 + 7) % v) }
      let folder = FileManager.default.temporaryDirectory
      let url = folder.appendingPathComponent(UUID().uuidString)
      let available =
        try folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        ?? 0
      guard available > (2 << 30) + v * d * (half ? 2 : 4) else {
        throw WorkerError.message("Insufficient temporary space for the speed test.")
      }
      try Data().write(to: url, options: .withoutOverwriting)
      defer { try? FileManager.default.removeItem(at: url) }
      let file = try FileHandle(forWritingTo: url)
      do {
        defer { try? file.close() }
        // Repeat a synthetic block to keep setup memory bounded. Time full reads.
        let block = rng.values(1024 * d, 0.05)
        let bytes =
          half
          ? block.map { Float16($0) }.withUnsafeBytes { Data($0) }
          : block.withUnsafeBytes { Data($0) }
        for i in stride(from: 0, to: v, by: 1024) {
          try check()
          try file.write(contentsOf: bytes.prefix(min(1024, v - i) * d * (half ? 2 : 4)))
        }
      }
      try bench(label, spec, half ? 3 : 7) { op in
        let f = try FileHandle(forReadingFrom: url)
        defer { try? f.close() }
        return try op.head(spec: spec, x: x, weight: f, labels: labels, tile: 4096)
      }
    }
  }
}
