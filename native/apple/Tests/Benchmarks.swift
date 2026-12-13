// Opt-in only. Never start these from the regular XCTest suite.
import Accelerate
import Foundation
import XCTest

@testable import LayerStreamWorker

private struct Samples {
  private var state: UInt64 = 0xc831_5b7d
  mutating func values(_ count: Int, scale: Float) -> [Float] {
    (0..<count).map { _ in
      state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
      return (Float(state >> 40) / 8_388_608 - 1) * scale
    }
  }
}

/// Separate Float64 dense reference. This is outside all measured intervals.
private func dense(
  _ a: [Double], _ b: [Double], _ m: Int, _ k: Int, _ n: Int,
  ta: Bool = false, tb: Bool = false, scale: Double = 1
) -> [Double] {
  precondition(a.count == m * k && b.count == k * n)
  var c = [Double](repeating: 0, count: m * n)
  cblas_dgemm(
    CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
    tb ? CblasTrans : CblasNoTrans, Int32(m), Int32(n), Int32(k),
    scale, a, Int32(ta ? m : k), b, Int32(tb ? k : n), 0, &c, Int32(n))
  return c
}

private func referenceHead(_ x: [Float], _ weights: [Float], _ labels: [UInt32], _ shape: Shape)
  -> JobResult
{
  let n = shape.rows
  let d = shape.width
  let v = shape.vocab!
  let w = weights.map(Double.init)
  var scores = dense(x.map(Double.init), w, n, d, v, tb: true, scale: Double(shape.scale))
  var loss = 0.0
  for i in 0..<n {
    let span = i * v..<(i + 1) * v
    let peak = scores[span].max()!
    let target = i * v + Int(labels[i])
    let difference = peak - scores[target]
    var mass = 0.0
    for j in span {
      scores[j] = exp(scores[j] - peak)
      mass += scores[j]
    }
    loss += difference + log(mass)
    for j in span { scores[j] /= mass }
    scores[target] -= 1
  }
  let dx = dense(scores, w, n, v, d, scale: Double(shape.scale))
  return JobResult(arrays: ["dx": dx.map(Float.init)], metrics: ["loss": loss])
}

private func referenceLoRA(_ x: [Float], _ dy: [Float], _ a: [Float], _ b: [Float], _ shape: Shape)
  -> JobResult
{
  let n = shape.rows
  let d = shape.width
  let o = shape.out!
  let r = shape.rank!
  let left = x.map(Double.init)
  let right = dy.map(Double.init)
  let aa = a.map(Double.init)
  let z = dense(left, aa, n, d, r)
  let dz = dense(right, b.map(Double.init), n, o, r, tb: true, scale: Double(shape.scale))
  return JobResult(arrays: [
    "dx": dense(dz, aa, n, r, d, tb: true).map(Float.init),
    "da": dense(left, dz, d, n, r, ta: true).map(Float.init),
    "db": dense(z, right, r, n, o, ta: true, scale: Double(shape.scale)).map(Float.init),
  ])
}

private final class RunStats {
  var times: [Double] = []
  var maxAbs: [String: Double] = [:]
  var toleranceRatio = 0.0
  func record(_ output: JobResult, against reference: JobResult) throws {
    func compare(_ value: Double, _ expected: Double, _ key: String) throws {
      guard value.isFinite, expected.isFinite else {
        throw WorkerError.message("Non-finite result.")
      }
      let delta = abs(value - expected)
      maxAbs[key] = max(maxAbs[key] ?? 0, delta)
      toleranceRatio = max(toleranceRatio, delta / (5e-5 + 5e-4 * abs(expected)))
    }
    XCTAssertEqual(Set(output.arrays.keys), Set(reference.arrays.keys))
    for (key, array) in reference.arrays {
      let values = try XCTUnwrap(output.arrays[key])
      XCTAssertEqual(values.count, array.count)
      for (value, want) in zip(values, array) { try compare(Double(value), Double(want), key) }
    }
    for (key, want) in reference.metrics { try compare(XCTUnwrap(output.metrics[key]), want, key) }
  }
}

final class LayerStreamBenchmarks: XCTestCase {
  private func bench(
    _ kind: String, shape: Shape, count: Int, reference: JobResult,
    _ call: (Compute) throws -> JobResult
  ) throws {
    for engine in [Engine.cpu, .gpu] {
      let op = try Compute(engine)
      let stats = RunStats()
      let warmup = try call(op)
      try stats.record(warmup, against: reference)
      var last = warmup
      for _ in 0..<count {
        let start = DispatchTime.now().uptimeNanoseconds
        let output = try call(op)
        let end = DispatchTime.now().uptimeNanoseconds
        stats.times.append(Double(end - start) / 1e6)
        last = output
      }
      try stats.record(last, against: reference)
      let sorted = stats.times.sorted()
      let median = (sorted[(count - 1) / 2] + sorted[count / 2]) / 2
      let p95 = sorted[Int(ceil(0.95 * Double(count))) - 1]
      let record: [String: Any] = [
        "kind": kind, "backend": op.backend, "repeats": count,
        "rows": shape.rows, "width": shape.width, "out": shape.out ?? shape.vocab!,
        "rank": shape.rank ?? 0, "weight_dtype": shape.dtype ?? "f32",
        "median_ms": median, "p95_ms": p95, "rows_per_second": 1000 * Double(shape.rows) / median,
        "max_abs_error": stats.maxAbs, "worst_tolerance_ratio": stats.toleranceRatio,
        "metrics": last.metrics,
      ]
      let data = try JSONSerialization.data(withJSONObject: record, options: .sortedKeys)
      print("APPLE_COMPUTE " + String(decoding: data, as: UTF8.self))
      XCTAssertLessThanOrEqual(stats.toleranceRatio, 1)
    }
  }

  func testProducts() throws {
    guard ProcessInfo.processInfo.environment["LAYERSTREAM_APPLE_BENCHMARK"] == "1" else {
      throw XCTSkip("Enable the Apple benchmark explicitly.")
    }
    var rng = Samples()
    let n = 160
    let d = 2048
    let o = 2048
    let r = 4
    let v = 8192
    let x = rng.values(n * d, scale: 1)
    let dy = rng.values(n * o, scale: 0.005)
    let a = rng.values(d * r, scale: 0.025)
    let b = rng.values(r * o, scale: 0.025)
    let adapter = Shape(rows: n, width: d, scale: 2, out: o, rank: r, layer: 39, target: "o_proj")
    try bench("lora", shape: adapter, count: 21, reference: referenceLoRA(x, dy, a, b, adapter)) {
      try $0.lora(spec: adapter, x: x, dy: dy, a: a, b: b)
    }
    let weights = rng.values(v * d, scale: 0.05)
    let labels = (0..<n).map { UInt32(($0 * 331 + 7) % v) }
    let head = Shape(rows: n, width: d, scale: 1, vocab: v, dtype: "f32")
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    try weights.withUnsafeBytes { Data($0) }.write(to: url)
    try bench("head", shape: head, count: 5, reference: referenceHead(x, weights, labels, head)) {
      compute in
      let h = try FileHandle(forReadingFrom: url)
      defer { try? h.close() }
      return try compute.head(spec: head, x: x, weight: h, labels: labels, tile: 4096)
    }
  }

  #if SWIFT_PACKAGE
    func testTLS() async throws {
      guard let folder = ProcessInfo.processInfo.environment["LAYERSTREAM_APPLE_LOOPBACK"] else {
        throw XCTSkip("Run through Tests/bench_hub.py only.")
      }
      struct Peer: Decodable {
        let name: String
        let token: String
        let url: URL
        let backend: String
        let jobs: Int
      }
      let root = URL(fileURLWithPath: folder, isDirectory: true)
      let peers = try JSONDecoder().decode(
        [Peer].self, from: Data(contentsOf: root.appendingPathComponent("peers.json")))
      guard !peers.isEmpty else { throw WorkerError.message("Missing worker fixture.") }
      let anchor = try Data(contentsOf: root.appendingPathComponent("ca.der"))
      for p in peers {
        guard p.url.host == "127.0.0.1", p.url.scheme == "https", p.url.port != nil,
          p.url.path.isEmpty || p.url.path == "/",
          p.url.user == nil, p.url.password == nil, p.url.query == nil, p.url.fragment == nil,
          Job.name(p.name), Job.valid(p.token, "[a-zA-Z0-9_-]{43}"),
          ["metal", "accelerate"].contains(p.backend), p.jobs > 0
        else {
          throw WorkerError.message("Invalid loopback fixture.")
        }
        var settings = Settings(
          url: p.url, name: p.name, token: p.token, platform: "macos",
          engine: p.backend == "metal" ? .gpu : .cpu,
          memory: 512 << 20, disk: 1 << 30, kinds: ["head", "lora"],
          rate: 1, mbps: 100, rtt: 1)
        settings.loopback = LoopbackFixture(
          anchor: anchor, cache: root.appendingPathComponent("cache"))
        let (events, report) = AsyncStream.makeStream(of: Int.self)
        let worker = Task {
          defer { report.finish() }
          try await Worker.run(settings, paired: {}) { _, completed, _ in
            if completed == p.jobs {
              // Prevent a final long-poll request from outliving the temporary hub.
              withUnsafeCurrentTask { $0?.cancel() }
            }
            report.yield(completed)
          }
        }
        let timeout = Task {
          // Cancelling the timer after normal completion must not mask worker errors.
          do { try await Task.sleep(for: .seconds(180)) } catch { return }
          worker.cancel()
        }
        defer {
          timeout.cancel()
          worker.cancel()
        }
        var count = 0
        for await value in events {
          count = value
          if value == p.jobs {
            worker.cancel()
            break
          }
        }
        do { try await worker.value } catch {
          if !worker.isCancelled {
            XCTFail("Worker stopped after \(count) jobs with \(error).")
            return
          }
        }
        XCTAssertEqual(count, p.jobs)
      }
    }
  #endif
}

final class DeviceThroughputTests: XCTestCase {
  func testDeviceThroughput() throws {
    guard let mode = ProcessInfo.processInfo.environment["LAYERSTREAM_SPEED_TEST"] else {
      throw XCTSkip("Opt-in physical device comparison")
    }
    try Throughput.run(full: mode == "full") { sample in
      print("LS_SPEED " + String(decoding: try JSONEncoder().encode(sample), as: UTF8.self))
    }
  }
}
