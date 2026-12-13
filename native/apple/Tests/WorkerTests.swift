import Foundation
import XCTest

@testable import LayerStreamWorker

final class WorkerTests: XCTestCase {
  private func close(
    _ a: [Float]?, _ b: [Float], file: StaticString = #filePath, line: UInt = #line
  ) throws {
    let values = try XCTUnwrap(a)
    XCTAssertEqual(values.count, b.count, file: file, line: line)
    for (x, y) in zip(values, b) { XCTAssertEqual(x, y, accuracy: 1e-5, file: file, line: line) }
  }

  func testLoRASumWithNonunitScale() throws {
    let spec = Shape(rows: 2, width: 2, scale: 0.5, out: 2, rank: 1, layer: 7, target: "o_proj")
    let result = try Compute(.cpu).lora(
      spec: spec, x: [1, 2, -1, 3], dy: [2, -1, 1, 4], a: [1, 2], b: [3, -2])
    try close(result.arrays["da"], [6.5, 0.5])
    try close(result.arrays["db"], [7.5, 7.5])
    try close(result.arrays["dx"], [4, 8, -2.5, -5])
  }

  func testTiledOnlineSoftmax() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    let w: [Float] = [0, 0, 1, 0, 0, 1]
    let scale = Float(log(2.0))
    for dtype in ["f16", "f32"] {
      let data =
        dtype == "f16"
        ? w.map { Float16($0).bitPattern }.withUnsafeBytes { Data($0) }
        : w.withUnsafeBytes { Data($0) }
      try data.write(to: url)
      let shape = Shape(rows: 2, width: 2, scale: scale, vocab: 3, dtype: dtype)
      for width in 1...3 {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        let result = try Compute(.cpu).head(
          spec: shape, x: [0, 0, 1, 0], weight: file, labels: [0, 2], tile: width)
        XCTAssertEqual(try XCTUnwrap(result.metrics["loss"]), log(12.0), accuracy: 1e-5)
        try close(result.arrays["dx"], [scale / 3, scale / 3, scale / 2, -0.75 * scale])
      }
    }
  }

  func testWireGuards() throws {
    let tensor = Tensor(sha256: String(repeating: "a", count: 64), size: 4)
    let key = String(repeating: "e", count: 32)
    func job(width: Int, lease: String) -> Job {
      Job(
        id: key, lease: lease, model: "demo", kind: "head",
        spec: Shape(rows: 1, width: width, scale: 1, vocab: 1, dtype: "f32"),
        inputs: ["x": tensor, "weight": tensor, "targets": tensor], memory_bytes: 128 << 20)
    }
    let good = job(width: 1, lease: key)
    XCTAssertEqual(try good.validate(memory: 256 << 20), 1)
    XCTAssertThrowsError(try good.validate(memory: 1024))
    XCTAssertThrowsError(try job(width: 2, lease: key).validate(memory: 256 << 20))
    XCTAssertThrowsError(try job(width: Int.max, lease: key).validate(memory: 256 << 20))
    XCTAssertThrowsError(try job(width: 1, lease: "../").validate(memory: 256 << 20))
  }

  func testMetalAgainstAccelerateIfAvailable() throws {
    guard let gpu = try? Compute(.gpu) else { throw XCTSkip("Metal is unavailable") }
    let cpu = try Compute(.cpu)
    let left: [Float] = [1, 2, 3, 4, 5, 6]
    let right: [Float] = [-1, 0, 2, 3, 5, 1]
    for ta in [true, false] {
      for tb in [true, false] {
        let expected = try cpu.product(
          left, right, m: 2, k: 3, n: 2, transposeA: ta, transposeB: tb)
        try close(
          gpu.product(left, right, m: 2, k: 3, n: 2, transposeA: ta, transposeB: tb), expected)
      }
    }
  }

  func testLargeCorrectTargetRetainsSmallGradientAcrossTiles() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    // A 20-point logit difference is small enough to affect dx, yet Float32(1 + exp(-20)) == 1.
    let weights: [Float] = [1, 0]
    try weights.withUnsafeBytes { Data($0) }.write(to: url)
    let file = try FileHandle(forReadingFrom: url)
    defer { try? file.close() }
    let spec = Shape(rows: 1, width: 1, scale: 1, vocab: 2, dtype: "f32")
    let result = try Compute(.cpu).head(spec: spec, x: [20], weight: file, labels: [0], tile: 1)
    let gradient = try XCTUnwrap(result.arrays["dx"]?.first)
    XCTAssertEqual(Double(gradient), -1 / (exp(20.0) + 1), accuracy: 1e-13)
    XCTAssertEqual(try XCTUnwrap(result.metrics["loss"]), log1p(exp(-20.0)), accuracy: 1e-13)
  }
}
