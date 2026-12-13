import Accelerate
import Foundation

struct Tensor: Decodable {
  let sha256: String
  let size: Int
}

struct Shape: Decodable {
  let rows: Int
  let width: Int
  let scale: Float
  var vocab: Int?
  var dtype: String?
  var out: Int?
  var rank: Int?
  var layer: Int?
  var target: String?
}

struct Job: Decodable {
  let id: String
  let lease: String
  let model: String
  let kind: String
  let spec: Shape
  let inputs: [String: Tensor]
  let memory_bytes: Int

  static func valid(_ text: String, _ pattern: String) -> Bool {
    text.range(of: "\\A" + pattern + "\\z", options: .regularExpression) != nil
  }
  static func name(_ text: String) -> Bool {
    valid(text, "[A-Za-z0-9_.-]{1,96}") && text != "." && text != ".."
  }
  var validLease: Bool {
    Self.valid(id, "[a-f0-9]{32}") && Self.valid(lease, "[a-f0-9]{32}")
  }

  /// Validate before opening files or allocating buffers. Return the vocabulary block size.
  func validate(memory: Int) throws -> Int {
    let bad = WorkerError.message("The job shape, input sizes or memory estimate are incompatible.")
    let n = spec.rows
    let d = spec.width
    guard validLease, Self.name(model), (1...8192).contains(n),
      (1...131072).contains(d), spec.scale.isFinite, memory_bytes >= 0,
      memory_bytes <= memory, n * d * 4 <= 256 << 20, memory >= 128 << 20
    else { throw bad }
    let expected: [String: Int]
    let tile: Int
    switch kind {
    case "head":
      guard let v = spec.vocab, (1...1_048_576).contains(v),
        spec.dtype == "f16" || spec.dtype == "f32",
        spec.out == nil, spec.rank == nil, spec.target == nil, spec.layer == nil
      else { throw bad }
      expected = [
        "x": n * d * 4, "targets": n * 4, "weight": v * d * (spec.dtype == "f16" ? 2 : 4),
      ]
      // Allow for dx, x, target vectors, partials, output copies, shared GPU buffers
      // and transient FP16 conversion. The entire weight stays on disk.
      let available = memory - (16 << 20) - 8 * n * d * 4
      let block = min(4096, available / (4 * (5 * d + 4 * n)))
      guard block >= 1 else { throw bad }
      tile = min(v, block)
    case "lora":
      guard let o = spec.out, let r = spec.rank,
        (1...131072).contains(o), (1...1024).contains(r),
        let layer = spec.layer, (0..<(1 << 31)).contains(layer),
        Self.valid(spec.target ?? "", "[A-Za-z0-9_.-]{1,96}"),
        spec.dtype == nil, spec.vocab == nil
      else { throw bad }
      expected = ["x": n * d * 4, "dy": n * o * 4, "a": d * r * 4, "b": r * o * 4]
      let elements = 2 * n * d + n * o + 2 * d * r + 2 * r * o
      guard d * r * 4 <= 256 << 20, r * o * 4 <= 256 << 20,
        16 * elements + 32 * n * r + (128 << 20) <= memory
      else { throw bad }
      tile = 0
    default: throw bad
    }
    var lengths: [String: Int] = [:]
    guard inputs.count == expected.count,
      inputs.allSatisfy({ key, tensor in
        if let known = lengths[tensor.sha256], known != tensor.size { return false }
        lengths[tensor.sha256] = tensor.size
        return expected[key] == tensor.size && tensor.size <= 16 << 30
          && Self.valid(tensor.sha256, "[a-f0-9]{64}")
      })
    else { throw bad }
    return tile
  }
}

struct JobResult {
  var arrays: [String: [Float]]
  var metrics: [String: Double] = [:]
}

private func readValues<T>(_ type: T.Type, _ file: FileHandle, _ count: Int) throws -> [T] {
  let bytes = count * MemoryLayout<T>.stride
  guard let data = try file.read(upToCount: bytes), data.count == bytes else {
    throw WorkerError.message("Incomplete tensor on disk.")
  }
  return data.withUnsafeBytes { raw in
    // Data may use an unaligned inline representation for small tensors.
    [T](unsafeUninitializedCapacity: count) { dst, initialized in
      UnsafeMutableRawBufferPointer(dst).copyMemory(from: raw)
      initialized = count
    }
  }
}

extension Compute {
  func run(_ job: Job, files: [String: URL], memory: Int) throws -> JobResult {
    let tile = try job.validate(memory: memory)
    func open(_ key: String) throws -> FileHandle {
      guard let url = files[key] else { throw WorkerError.message("Missing job input.") }
      return try FileHandle(forReadingFrom: url)
    }
    func floats(_ key: String) throws -> [Float] {
      let file = try open(key)
      defer { try? file.close() }
      let result = try readValues(Float.self, file, job.inputs[key]!.size / 4)
      guard result.allSatisfy(\.isFinite) else { throw WorkerError.message("Non-finite input.") }
      return result
    }
    let x = try floats("x")
    let result: JobResult
    if job.kind == "head" {
      let weight = try open("weight")
      defer { try? weight.close() }
      let labels = try open("targets")
      defer { try? labels.close() }
      result = try head(
        spec: job.spec, x: x, weight: weight,
        labels: readValues(UInt32.self, labels, job.spec.rows), tile: tile)
    } else {
      result = try lora(spec: job.spec, x: x, dy: floats("dy"), a: floats("a"), b: floats("b"))
    }
    guard result.arrays.values.allSatisfy({ $0.allSatisfy(\.isFinite) }),
      result.metrics.values.allSatisfy(\.isFinite)
    else {
      throw WorkerError.message("Computation produced a non-finite result.")
    }
    return result
  }

  func lora(spec s: Shape, x: [Float], dy: [Float], a: [Float], b: [Float]) throws -> JobResult {
    let n = s.rows
    let d = s.width
    let o = s.out!
    let r = s.rank!
    let z = try product(x, a, m: n, k: d, n: r)
    var db = try product(z, dy, m: r, k: n, n: o, transposeA: true)
    var dz = try product(dy, b, m: n, k: o, n: r, transposeB: true)
    for i in dz.indices { dz[i] *= s.scale }
    for i in db.indices { db[i] *= s.scale }
    let da = try product(x, dz, m: d, k: n, n: r, transposeA: true)
    let dx = try product(dz, a, m: n, k: r, n: d, transposeB: true)
    return JobResult(arrays: ["da": da, "db": db, "dx": dx])
  }

  /// Online softmax. Maintain the running maximum, denominator and weighted
  /// numerator at that maximum. Each vocabulary tile is read only once.
  func head(spec s: Shape, x: [Float], weight: FileHandle, labels: [UInt32], tile: Int) throws
    -> JobResult
  {
    let n = s.rows
    let d = s.width
    let v = s.vocab!
    guard labels.allSatisfy({ Int($0) < v }) else {
      throw WorkerError.message("Invalid target token.")
    }
    var peak = [Float](repeating: -.infinity, count: n)
    var sum = [Double](repeating: 0, count: n)
    var target = [Float](repeating: 0, count: n)
    var truth = [Float](repeating: 0, count: n * d)
    // Inter-tile accumulation is double precision. Near a correct, high confidence
    // target the final subtraction can otherwise lose the entire gradient.
    var numerator = [Double](repeating: 0, count: n * d)
    for start in stride(from: 0, to: v, by: tile) {
      try Task.checkCancellation()
      try autoreleasepool {
        let count = min(tile, v - start)
        let w: [Float] =
          s.dtype == "f16"
          ? try readValues(UInt16.self, weight, count * d).map { Float(Float16(bitPattern: $0)) }
          : try readValues(Float.self, weight, count * d)
        guard w.allSatisfy(\.isFinite) else {
          throw WorkerError.message("Non-finite head weights.")
        }
        var logits = try product(x, w, m: n, k: d, n: count, transposeB: true)
        for i in 0..<n {
          let base = i * count
          var next = peak[i]
          for j in base..<(base + count) {
            logits[j] *= s.scale
            guard logits[j].isFinite else { throw WorkerError.message("Non-finite logits.") }
            next = max(next, logits[j])
          }
          let y = Int(labels[i]) - start
          if (0..<count).contains(y) {
            target[i] = logits[base + y]
            truth.replaceSubrange(i * d..<(i + 1) * d, with: w[y * d..<(y + 1) * d])
          }
          let factor = exp(Double(peak[i]) - Double(next))
          peak[i] = next
          sum[i] *= factor
          for j in i * d..<(i + 1) * d { numerator[j] *= factor }
          for j in base..<(base + count) { logits[j] -= next }
        }
        var length = Int32(logits.count)
        var probabilities = [Float](repeating: 0, count: logits.count)
        vvexpf(&probabilities, logits, &length)
        let partial = try product(probabilities, w, m: n, k: count, n: d)
        for i in 0..<n {
          for j in i * count..<(i + 1) * count { sum[i] += Double(probabilities[j]) }
          for j in i * d..<(i + 1) * d { numerator[j] += Double(partial[j]) }
        }
      }
    }
    var loss = 0.0
    for i in 0..<n {
      loss += Double(peak[i]) - Double(target[i]) + log(sum[i])
      for j in i * d..<(i + 1) * d {
        truth[j] = Float(Double(s.scale) * (numerator[j] / sum[i] - Double(truth[j])))
      }
    }
    return JobResult(arrays: ["dx": truth], metrics: ["loss": loss])
  }
}
