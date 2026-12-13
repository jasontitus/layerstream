import Foundation

#if LAYERSTREAM_DEVICE_BENCH && os(iOS)
  // Only in an explicitly signed device-test build. One private, ephemeral
  // coordinator is supplied via Xcode's launch environment. No Keychain writes.
  struct DeviceTrial: Decodable {
    let url: URL
    let token, name, backend: String
    let jobs: Int
    let anchor: Data

    static func run(_ fixture: String, report: @escaping Worker.Report) async throws {
      let trials = try JSONDecoder().decode([DeviceTrial].self, from: Data(fixture.utf8))
      let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
      defer { try? FileManager.default.removeItem(at: folder) }
      for p in trials {
        try Task.checkCancellation()
        guard p.url.scheme == "https", p.url.host != nil, p.url.port != nil,
          p.url.user == nil, p.url.password == nil, p.url.path.isEmpty, p.jobs > 0,
          Job.name(p.name), Job.valid(p.token, "[a-zA-Z0-9_-]{43}"),
          ["metal", "accelerate"].contains(p.backend)
        else {
          throw WorkerError.message("Invalid device fixture")
        }
        var settings = Settings(
          url: p.url, name: p.name, token: p.token, platform: "ios",
          engine: p.backend == "metal" ? .gpu : .cpu, memory: 4 << 30, disk: 6 << 30,
          kinds: ["head", "lora"], rate: 1, mbps: 100, rtt: 1)
        settings.loopback = LoopbackFixture(anchor: p.anchor, cache: folder)
        try await withThrowingTaskGroup(of: Void.self) { group in
          group.addTask {
            try await Task.sleep(for: .seconds(420))
            throw WorkerError.message("Test timed out")
          }
          group.addTask {
            do {
              try await Worker.run(settings, paired: {}) { message, n, cached in
                await report(message, n, cached)
                if n == p.jobs { withUnsafeCurrentTask { $0?.cancel() } }
              }
            } catch is CancellationError { return }
          }
          defer { group.cancelAll() }
          _ = try await group.next()
        }
      }
    }
  }
#endif
