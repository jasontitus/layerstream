import CryptoKit
import Foundation

#if SWIFT_PACKAGE || LAYERSTREAM_DEVICE_BENCH
  import Security

  // SwiftPM fixtures use ephemeral HTTPS on 127.0.0.1. Only explicit test builds
  // include a private anchor or alternate cache location.
  struct LoopbackFixture {
    let anchor: Data
    let cache: URL
  }
#endif

#if os(iOS)
  import os
#endif

struct Settings {
  let url: URL
  let name: String
  let token: String
  let platform: String
  let engine: Engine
  let memory: Int
  let disk: Int
  let kinds: [String]
  let rate: Double
  let mbps: Double
  let rtt: Double
  #if SWIFT_PACKAGE || LAYERSTREAM_DEVICE_BENCH
    var loopback: LoopbackFixture? = nil
  #endif

  var availableMemory: Int {
    let cap = min(memory, Int(ProcessInfo.processInfo.physicalMemory / 3))
    #if os(iOS)
      return min(cap, max(0, Int(os_proc_available_memory()) - (128 << 20)))
    #else
      return cap
    #endif
  }
}

private struct Claim: Decodable {
  let job: Job?
  let retry: Double?

  private enum Keys: CodingKey { case job, retry }
  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: Keys.self)
    // An unrelated 200 response must not be treated as a paired, idle coordinator.
    guard values.contains(.job) else { throw HTTPError.invalid }
    job = try values.decodeIfPresent(Job.self, forKey: .job)
    retry = try values.decodeIfPresent(Double.self, forKey: .retry)
  }
}

private enum HTTPError: Error {
  case status(Int)
  case invalid
}

private final class Transfer: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
  let limit: Int64
  init(_ settings: Settings, limit: Int = 0) {
    self.limit = Int64(limit)
    #if SWIFT_PACKAGE || LAYERSTREAM_DEVICE_BENCH
      #if LAYERSTREAM_DEVICE_BENCH
        testHost = settings.url.host
      #else
        testHost = "127.0.0.1"
      #endif
      anchor = settings.url.host == testHost ? settings.loopback?.anchor : nil
      port = settings.url.port
    #endif
  }
  #if SWIFT_PACKAGE || LAYERSTREAM_DEVICE_BENCH
    private let testHost: String?
    private let anchor: Data?
    private let port: Int?
    // Async URLSession requests can deliver trust challenges to the task delegate.
    // Apply the same origin and certificate checks on both delegate paths.
    func urlSession(
      _ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
      completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
      urlSession(session, didReceive: challenge, completionHandler: completionHandler)
    }
    func urlSession(
      _ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
      completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
      let space = challenge.protectionSpace
      guard let anchor, space.authenticationMethod == NSURLAuthenticationMethodServerTrust else {
        completionHandler(.performDefaultHandling, nil)
        return
      }
      guard space.host == testHost, space.port == port,
        let trust = space.serverTrust,
        let root = SecCertificateCreateWithData(nil, anchor as CFData),
        SecTrustSetAnchorCertificates(trust, [root] as CFArray) == errSecSuccess,
        SecTrustSetAnchorCertificatesOnly(trust, true) == errSecSuccess,
        SecTrustEvaluateWithError(trust, nil)
      else {
        completionHandler(.cancelAuthenticationChallenge, nil)
        return
      }
      completionHandler(.useCredential, URLCredential(trust: trust))
    }
  #endif

  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
    completionHandler: @escaping (URLRequest?) -> Void
  ) {
    completionHandler(nil)
  }

  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask,
    didFinishDownloadingTo location: URL
  ) {}

  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask,
    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
    totalBytesExpectedToWrite: Int64
  ) {
    if limit > 0, (downloadTask.response as? HTTPURLResponse)?.statusCode == 200,
      max(totalBytesExpectedToWrite, totalBytesWritten) > limit
    {
      downloadTask.cancel()
    }
  }
}

private final class Client: @unchecked Sendable {
  private let session: URLSession
  private let settings: Settings

  private let backend: String
  init(_ settings: Settings, backend: String) {
    self.settings = settings
    self.backend = backend
    let config = URLSessionConfiguration.ephemeral
    config.urlCache = nil
    config.httpCookieStorage = nil
    config.urlCredentialStorage = nil
    config.requestCachePolicy = .reloadIgnoringLocalCacheData
    config.timeoutIntervalForRequest = 40
    config.timeoutIntervalForResource = 3600
    config.httpMaximumConnectionsPerHost = 3
    #if os(iOS)
      config.allowsCellularAccess = false
    #endif
    session = URLSession(configuration: config, delegate: Transfer(settings), delegateQueue: nil)
  }
  deinit { session.invalidateAndCancel() }

  private func request(_ method: String, _ path: String) -> URLRequest {
    var req = URLRequest(
      url: settings.url.appending(path: "v1/" + path, directoryHint: .notDirectory))
    req.httpMethod = method
    req.setValue("Bearer " + settings.token, forHTTPHeaderField: "Authorization")
    req.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
    req.setValue("no-store", forHTTPHeaderField: "Cache-Control")
    return req
  }

  private func check(_ response: URLResponse) throws {
    guard let http = response as? HTTPURLResponse else { throw HTTPError.invalid }
    guard http.statusCode == 200 else { throw HTTPError.status(http.statusCode) }
  }

  private func json(_ path: String, _ body: [String: Any]) async throws -> Data {
    var req = request("POST", path)
    req.httpBody = try JSONSerialization.data(withJSONObject: body)
    guard req.httpBody!.count <= 1 << 20 else { throw HTTPError.invalid }
    req.setValue(String(req.httpBody!.count), forHTTPHeaderField: "Content-Length")
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    return try await receive(req)
  }

  private func receive(_ req: URLRequest) async throws -> Data {
    let (stream, response) = try await session.bytes(for: req, delegate: Transfer(settings))
    try check(response)
    guard response.mimeType == "application/json", response.expectedContentLength <= 1 << 20 else {
      throw HTTPError.invalid
    }
    var data = Data()
    for try await byte in stream {
      guard data.count < 1 << 20 else { throw HTTPError.invalid }
      data.append(byte)
    }
    return data
  }

  func claim(cached: [String], disk: Int, memory: Int) async throws -> Claim {
    let data = try await json(
      "claim",
      [
        "version": 1, "name": settings.name, "platform": settings.platform,
        "backend": backend, "cache_bytes": min(settings.disk, disk),
        "wait_ms": 10000, "memory_bytes": memory, "disk_bytes": disk,
        "rate": settings.rate, "mbps": settings.mbps, "rtt_ms": settings.rtt,
        "kinds": settings.kinds, "models": [String](), "cached": cached,
      ])
    return try JSONDecoder().decode(Claim.self, from: data)
  }

  func post(_ path: String, _ job: Job, extras: [String: Any] = [:]) async throws {
    var body = extras
    body["id"] = job.id
    body["lease"] = job.lease
    try acknowledge(await json(path, body))
  }

  private func acknowledge(_ data: Data) throws {
    struct Reply: Decodable { let ok: Bool }
    guard data.count <= 1 << 20, try JSONDecoder().decode(Reply.self, from: data).ok else {
      throw HTTPError.invalid
    }
  }

  func download(_ job: Job, tensor: Tensor) async throws -> URL {
    let path = "input/\(job.id)/\(job.lease)/\(tensor.sha256)"
    let (file, response) = try await session.download(
      for: request("GET", path), delegate: Transfer(settings, limit: tensor.size))
    do {
      try check(response)
      guard response.mimeType == "application/octet-stream",
        response.expectedContentLength == Int64(tensor.size)
      else { throw HTTPError.invalid }
      return file
    } catch {
      try? FileManager.default.removeItem(at: file)
      throw error
    }
  }

  func upload(_ job: Job, name: String, values: [Float]) async throws {
    var req = request("PUT", "output/\(job.id)/\(job.lease)/\(name)")
    let body = values.withUnsafeBytes { Data($0) }
    req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
    req.setValue(String(body.count), forHTTPHeaderField: "Content-Length")
    req.httpBody = body
    try acknowledge(await receive(req))
  }
}

private func hex(_ digest: SHA256.Digest) -> String {
  digest.map { String(format: "%02x", $0) }.joined()
}

/// Single-owner local cache. Never share hashes between pairing credentials.
final class TensorStore {
  private static var root: URL {
    FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("LayerStreamTensors", isDirectory: true)
  }
  static func clear() throws {
    if FileManager.default.fileExists(atPath: root.path) {
      try FileManager.default.removeItem(at: root)
    }
  }

  private let dir: URL
  private let cacheRoot: URL
  private let quota: Int
  private var verified: [String: Date] = [:]
  private let fm = FileManager.default

  init(_ settings: Settings) throws {
    let scope = Data((settings.url.absoluteString + "\n" + settings.token).utf8)
    #if SWIFT_PACKAGE || LAYERSTREAM_DEVICE_BENCH
      cacheRoot = settings.loopback?.cache ?? Self.root
    #else
      cacheRoot = Self.root
    #endif
    dir = cacheRoot.appendingPathComponent(hex(SHA256.hash(data: scope)), isDirectory: true)
    quota = settings.disk
    for folder in [cacheRoot, dir] where fm.fileExists(atPath: folder.path) {
      guard try folder.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
        throw WorkerError.message("Unexpected cache link. Clear cached inputs first.")
      }
    }
    try fm.createDirectory(
      at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
  }

  private func inventory() throws -> [(url: URL, size: Int, date: Date)] {
    let props: Set<URLResourceKey> = [
      .isRegularFileKey, .isSymbolicLinkKey, .contentModificationDateKey, .fileSizeKey,
    ]
    let folders = try fm.contentsOfDirectory(
      at: cacheRoot, includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey])
    var result: [(url: URL, size: Int, date: Date)] = []
    for folder in folders where Job.valid(folder.lastPathComponent, "[a-f0-9]{64}") {
      let state = try folder.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
      guard state.isDirectory == true && state.isSymbolicLink == false else { continue }
      let files = try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: Array(props))
      for file in files where Job.valid(file.lastPathComponent, "[a-f0-9]{64}") {
        let info = try file.resourceValues(forKeys: props)
        if info.isRegularFile == true && info.isSymbolicLink == false {
          result.append((file, info.fileSize ?? 0, info.contentModificationDate ?? .distantPast))
        }
      }
    }
    return result.sorted { $0.date < $1.date }
  }

  /// Evict oldest files first, excluding the full set needed by this lease.
  func reserve(_ inputs: [String: Tensor] = [:]) throws -> (cached: [String], disk: Int) {
    let files = try inventory()
    var required: [String: Int] = [:]
    for t in inputs.values { required[t.sha256] = t.size }
    var current = dir
    current.removeAllCachedResourceValues()
    let capacity =
      try current.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
      ?? 0
    let used = files.reduce(0) { $0 + $1.size }
    let limit = min(quota, max(0, capacity + used - (256 << 20)))
    var target = required.values.reduce(0, +)
    guard target <= limit else {
      throw WorkerError.message("This lease exceeds the local cache budget.")
    }
    var cached: [String] = []
    for file in files.reversed() {
      let key = file.url.lastPathComponent
      let local = file.url.deletingLastPathComponent().lastPathComponent == dir.lastPathComponent
      let needed = local ? required[key] : nil
      if needed == file.size
        || (needed == nil && cached.count < 2048 && target + file.size <= limit)
      {
        if needed == nil { target += file.size }
        if local && cached.count < 2048 { cached.append(key) }
      } else {
        try fm.removeItem(at: file.url)
        if local { verified[key] = nil }
      }
    }
    return (cached, limit)
  }

  private func verify(_ file: URL, _ tensor: Tensor) throws -> Bool {
    let values = try file.resourceValues(forKeys: [
      .fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey, .contentModificationDateKey,
    ])
    guard values.fileSize == tensor.size, values.isRegularFile == true,
      values.isSymbolicLink == false
    else { return false }
    if let date = verified[tensor.sha256], date == values.contentModificationDate { return true }
    let handle = try FileHandle(forReadingFrom: file)
    defer { try? handle.close() }
    var hash = SHA256()
    while let bytes = try handle.read(upToCount: 1 << 20), !bytes.isEmpty {
      try Task.checkCancellation()
      hash.update(data: bytes)
    }
    return hex(hash.finalize()) == tensor.sha256
  }

  fileprivate func files(_ job: Job, _ client: Client) async throws -> [String: URL] {
    _ = try reserve(job.inputs)
    var result: [String: URL] = [:]
    for (name, tensor) in job.inputs {
      try Task.checkCancellation()
      var path = dir.appendingPathComponent(tensor.sha256)
      if fm.fileExists(atPath: path.path), try !verify(path, tensor) {
        verified[tensor.sha256] = nil
        try fm.removeItem(at: path)
      }
      if !fm.fileExists(atPath: path.path) {
        let temporary = try await client.download(job, tensor: tensor)
        defer { try? fm.removeItem(at: temporary) }
        guard try verify(temporary, tensor) else {
          throw WorkerError.message("Input checksum mismatch.")
        }
        try fm.moveItem(at: temporary, to: path)
        #if os(iOS)
          try fm.setAttributes(
            [.protectionKey: FileProtectionType.complete], ofItemAtPath: path.path)
        #endif
      }
      try fm.setAttributes([.modificationDate: Date()], ofItemAtPath: path.path)
      path.removeAllCachedResourceValues()
      verified[tensor.sha256] = try path.resourceValues(forKeys: [.contentModificationDateKey])
        .contentModificationDate
      result[name] = path
    }
    return result
  }
}

enum Worker {
  typealias Report = @Sendable (String, Int, Int) async -> Void

  static func run(
    _ settings: Settings, paired: @Sendable () async -> Void, report: @escaping Report
  ) async throws {
    let store = try TensorStore(settings)
    let compute = try Compute(settings.engine)
    let client = Client(settings, backend: compute.backend)
    var authenticated = false
    var completed = 0
    var delay = 2
    while true {
      try Task.checkCancellation()
      let inventory = try store.reserve()
      do {
        let memory = settings.availableMemory
        guard memory >= 128 << 20 else {
          throw WorkerError.message("Too little free memory. Close other apps before restarting.")
        }
        let reply = try await client.claim(
          cached: inventory.cached, disk: inventory.disk, memory: memory)
        try Task.checkCancellation()
        if !authenticated {
          authenticated = true
          await paired()
        }
        delay = 2
        guard let job = reply.job else {
          await report("Ready for work", completed, inventory.cached.count)
          let seconds = max(1, min(30, reply.retry ?? 3))
          try await Task.sleep(for: .seconds(seconds))
          continue
        }
        guard job.validLease else { throw HTTPError.invalid }
        do {
          guard settings.kinds.contains(job.kind) else {
            throw WorkerError.message("Unsupported task.")
          }
          _ = try job.validate(memory: memory)
          try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
              while true {
                try await Task.sleep(for: .seconds(30))
                try await client.post("heartbeat", job)
              }
            }
            defer { group.cancelAll() }
            let count = completed
            group.addTask {
              await report("Checking inputs", count, inventory.cached.count)
              let files = try await store.files(job, client)
              await report(
                job.kind == "head" ? "Output head gradient" : "LoRA gradients", count,
                inventory.cached.count)
              let result = try compute.run(job, files: files, memory: memory)
              await report("Returning gradients", count, inventory.cached.count)
              for (name, values) in result.arrays {
                try Task.checkCancellation()
                try await client.upload(job, name: name, values: values)
              }
              try Task.checkCancellation()
              try await client.post("finish", job, extras: ["metrics": result.metrics])
            }
            _ = try await group.next()
          }
          completed += 1
          await report("Ready for work", completed, inventory.cached.count)
        } catch let error as WorkerError {
          if !Task.isCancelled {
            try? await client.post("finish", job, extras: ["error": error.localizedDescription])
          }
          throw error
        }
      } catch HTTPError.status(409) {
        await report("Lease ended", completed, inventory.cached.count)
        try await Task.sleep(for: .seconds(1))
      } catch HTTPError.status(let status) where status == 401 || status == 403 {
        throw WorkerError.message("Pairing refused. Check the worker name and token.")
      } catch let error as URLError {
        try Task.checkCancellation()
        switch error.code {
        case .notConnectedToInternet, .networkConnectionLost, .timedOut,
          .cannotFindHost, .cannotConnectToHost, .dnsLookupFailed:
          await report("Reconnecting in \(delay)s", completed, inventory.cached.count)
          try await Task.sleep(for: .seconds(delay))
          delay = min(30, delay * 2)
        default:
          throw WorkerError.message("Connection failed. Check the HTTPS address and certificate.")
        }
      } catch is HTTPError {
        throw WorkerError.message(
          "Unexpected coordinator reply. Check the service address and version.")
      }
    }
  }
}
