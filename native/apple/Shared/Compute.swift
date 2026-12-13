import Accelerate
import Foundation
import Metal
import MetalPerformanceShaders

enum WorkerError: LocalizedError {
  case message(String)
  var errorDescription: String? {
    switch self {
    case .message(let text): return text
    }
  }
}

enum Engine: String, CaseIterable, Identifiable {
  case automatic = "Automatic"
  case cpu = "Accelerate"
  case gpu = "Metal"
  var id: String { rawValue }
}

/// Row-major Float32. Transposition flags apply to the logical inputs, not their storage.
final class Compute {
  let engine: Engine
  private let queue: MTLCommandQueue?
  var backend: String { queue == nil ? "accelerate" : "metal" }

  init(_ engine: Engine) throws {
    self.engine = engine
    let device = engine == .cpu ? nil : MTLCreateSystemDefaultDevice()
    queue = device.flatMap { MPSSupportsMTLDevice($0) ? $0.makeCommandQueue() : nil }
    if engine == .gpu && queue == nil {
      throw WorkerError.message("Metal is unavailable. Select Accelerate.")
    }
  }

  func product(
    _ a: [Float], _ b: [Float], m: Int, k: Int, n: Int,
    transposeA: Bool = false, transposeB: Bool = false
  ) throws -> [Float] {
    try Task.checkCancellation()
    guard m > 0, n > 0, k > 0, m <= 1 << 20, n <= 1 << 20, k <= 1 << 20,
      a.count == m * k, b.count == k * n, m * n <= 1 << 27
    else {
      throw WorkerError.message("Matrix dimensions do not match the job.")
    }
    if let queue, engine == .gpu || m * n * k >= 2_000_000 {
      do {
        return try metal(queue, a, b, m, k, n, transposeA, transposeB)
      } catch {
        if engine == .gpu { throw error }
      }
    }
    var out = [Float](repeating: 0, count: m * n)
    cblas_sgemm(
      CblasRowMajor, transposeA ? CblasTrans : CblasNoTrans,
      transposeB ? CblasTrans : CblasNoTrans,
      Int32(m), Int32(n), Int32(k), 1, a, Int32(transposeA ? m : k),
      b, Int32(transposeB ? k : n), 0, &out, Int32(n))
    return out
  }

  private func metal(
    _ queue: MTLCommandQueue, _ a: [Float], _ b: [Float],
    _ m: Int, _ k: Int, _ n: Int, _ ta: Bool, _ tb: Bool
  ) throws -> [Float] {
    let device = queue.device
    let failed = WorkerError.message("Metal could not complete the matrix product.")
    func matrix(_ rows: Int, _ cols: Int, _ values: [Float]? = nil) throws -> MPSMatrix {
      let bytes = rows * cols * 4
      guard bytes <= device.maxBufferLength,
        let buffer = device.makeBuffer(length: bytes, options: .storageModeShared)
      else { throw failed }
      if let values {
        values.withUnsafeBytes {
          buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: bytes)
        }
      }
      let desc = MPSMatrixDescriptor(
        rows: rows, columns: cols,
        rowBytes: cols * 4, dataType: .float32)
      return MPSMatrix(buffer: buffer, descriptor: desc)
    }
    return try autoreleasepool {
      let left = try matrix(ta ? k : m, ta ? m : k, a)
      let right = try matrix(tb ? n : k, tb ? k : n, b)
      let result = try matrix(m, n)
      guard let command = queue.makeCommandBuffer() else { throw failed }
      let op = MPSMatrixMultiplication(
        device: device, transposeLeft: ta, transposeRight: tb,
        resultRows: m, resultColumns: n, interiorColumns: k,
        alpha: 1, beta: 0)
      op.encode(commandBuffer: command, leftMatrix: left, rightMatrix: right, resultMatrix: result)
      command.commit()
      command.waitUntilCompleted()
      guard command.status == .completed else { throw failed }
      let values = result.data.contents().assumingMemoryBound(to: Float.self)
      return Array(UnsafeBufferPointer(start: values, count: m * n))
    }
  }
}
