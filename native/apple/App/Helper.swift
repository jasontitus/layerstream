import SwiftUI

#if os(iOS)
  import UIKit
#else
  import AppKit
#endif

struct Invitation: Decodable {
  let url: String
  let token: String
  let name: String?
}

@MainActor final class Helper: ObservableObject {
  @Published var status = "Paused"
  @Published var measuring = false
  @Published var token = ""
  @Published var remember = false
  @Published var clearing = false
  #if os(iOS)
    @Published var scan = false
  #endif

  @Published var running = false
  @Published var stopping = false
  @Published var completed = 0
  @Published var cached = 0
  @Published var lastError: String?
  private var task: Task<Void, Never>?
  private var thermalObserver: NSObjectProtocol?
  init() {
    thermalObserver = NotificationCenter.default.addObserver(
      forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main
    ) { [weak self] _ in
      Task { @MainActor in
        if self?.hot == true { self?.pause("Paused to cool down") }
      }
    }
  }
  #if os(iOS)
    private var previousIdle = false
  #else
    private var activity: NSObjectProtocol?
  #endif

  @Published var speeds = [Throughput.Result]()
  private var launched = false

  func onLaunch() {
    #if LAYERSTREAM_DEVICE_BENCH && os(iOS)
      guard !launched else { return }
      launched = true
      let env = ProcessInfo.processInfo.environment
      if let test = env["LAYERSTREAM_DEVICE_TRIAL"] {
        measure(trial: test)
      } else if let mode = env["LAYERSTREAM_SPEED_TEST"] {
        measure(full: mode == "full")
      }
    #endif
  }

  func measure(full: Bool = false, trial: String? = nil) {
    guard task == nil, !hot else { return }
    #if os(iOS)
      previousIdle = UIApplication.shared.isIdleTimerDisabled
      UIApplication.shared.isIdleTimerDisabled = true
    #endif
    running = true
    stopping = false
    measuring = trial == nil
    status = "Testing device speed"
    completed = 0
    cached = 0
    task = Task { [self] in
      defer {
        releasePower()
        measuring = false
        running = false
        stopping = false
        task = nil
      }
      do {
        #if LAYERSTREAM_DEVICE_BENCH && os(iOS)
          if let trial {
            status = "Testing Wi-Fi"
            try await DeviceTrial.run(trial) { [weak self] message, n, count in
              await self?.update(message, n, count)
            }
            if !Task.isCancelled { status = "Wi-Fi test complete" }
            return
          }
        #endif
        speeds = []
        let work = Task.detached(priority: .userInitiated) {
          var values = [Throughput.Result]()
          try Throughput.run(full: full) { result in
            values.append(result)
            #if LAYERSTREAM_DEVICE_BENCH && os(iOS)
              let output = URL.documentsDirectory.appendingPathComponent("speed.json")
              try JSONEncoder().encode(values).write(to: output, options: .atomic)
            #endif
          }
          return values
        }
        speeds = try await withTaskCancellationHandler {
          try await work.value
        } onCancel: {
          work.cancel()
        }
        if !Task.isCancelled { status = "Speed test complete" }
      } catch {
        if !Task.isCancelled {
          status = "Speed test stopped · " + error.localizedDescription
          lastError = error.localizedDescription
        }
      }
    }
  }

  func start(_ settings: Settings, remember: Bool) {
    guard task == nil else { return }
    do {
      guard !hot else { throw WorkerError.message("Let the device cool before starting.") }
      guard Job.name(settings.name), Job.valid(settings.token, "[A-Za-z0-9_-]{43}") else {
        throw WorkerError.message("Enter the paired worker name and a valid token.")
      }
      guard !settings.kinds.isEmpty else { throw WorkerError.message("Enable a task type first.") }
      guard (0.0001...10000).contains(settings.rate), (0.001...1e7).contains(settings.mbps),
        settings.rtt > 0, settings.rtt <= 60000, (256...4096).contains(settings.memory >> 20),
        (1...32).contains(settings.disk >> 30)
      else {
        throw WorkerError.message("Check the compute, network and memory limits.")
      }
      #if os(iOS)
        previousIdle = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
      #else
        activity = ProcessInfo.processInfo.beginActivity(
          options: [.userInitiated, .idleSystemSleepDisabled],
          reason: "Running LayerStream tasks")
      #endif
      completed = 0
      cached = 0
      running = true
      stopping = false
      status = "Connecting"
      task = Task { [self] in
        do {
          try await Worker.run(
            settings,
            paired: { [weak self] in
              if remember { await self?.rememberAcceptedPairing(settings) }
            }
          ) { [weak self] message, count, entries in
            await self?.update(message, count, entries)
          }
        } catch {
          if !Task.isCancelled {
            status = "Disconnected"
            lastError =
              (error as? WorkerError)?.errorDescription
              ?? "Could not complete the request. Check storage and pairing."
          }
        }
        releasePower()
        running = false
        stopping = false
        task = nil
      }
    } catch { lastError = error.localizedDescription }
  }

  private func rememberAcceptedPairing(_ settings: Settings) {
    guard !stopping else { return }
    do { try Pairing.store(settings.token, for: settings.url, name: settings.name) } catch {
      lastError = error.localizedDescription
    }
  }

  private func update(_ message: String, _ count: Int, _ entries: Int) {
    guard !stopping else { return }
    status = message
    completed = count
    cached = entries
  }

  private func releasePower() {
    #if os(iOS)
      UIApplication.shared.isIdleTimerDisabled = previousIdle
    #else
      if let activity { ProcessInfo.processInfo.endActivity(activity) }
      activity = nil
    #endif
  }

  var hot: Bool {
    let heat = ProcessInfo.processInfo.thermalState
    return heat == .serious || heat == .critical
  }

  func pause(_ reason: String = "Paused") {
    guard let task, !stopping else { return }
    stopping = true
    status = reason
    task.cancel()
    releasePower()
  }
}

@main struct LayerStreamHelper: App {
  @StateObject private var helper = Helper()
  var body: some Scene {
    #if os(macOS)
      MenuBarExtra {
        Controls(helper: helper).frame(width: 360, height: 520)
      } label: {
        Label(
          "LayerStream", systemImage: helper.running ? "waveform.circle.fill" : "waveform.circle")
      }.menuBarExtraStyle(.window)
    #else
      WindowGroup {
        Controls(helper: helper)
          .onAppear { helper.onLaunch() }
          .onReceive(
            NotificationCenter.default.publisher(for: UIApplication.willResignActiveNotification)
          ) { _ in
            helper.pause("Paused while inactive")
          }
          .onReceive(
            NotificationCenter.default.publisher(
              for: UIApplication.didReceiveMemoryWarningNotification)
          ) { _ in
            helper.pause("Paused for memory pressure")
          }
      }
    #endif
  }

}

struct Controls: View {
  @ObservedObject var helper: Helper
  @State private var showSpeed = false
  @AppStorage("endpoint") private var endpoint = ""
  @AppStorage("workerName") private var name = ""
  @AppStorage("memoryMiB") private var memory = 512
  @AppStorage("diskGiB") private var disk = 2
  @AppStorage("engine") private var engine = Engine.automatic
  @AppStorage("heads") private var heads = true
  @AppStorage("adapters") private var adapters = true
  @AppStorage("speed") private var speed = 1.0
  @AppStorage("network") private var network = 100.0
  @AppStorage("latency") private var latency = 20.0
  var body: some View {
    VStack(spacing: 16) {
      if helper.running {
        Spacer()
        Image(systemName: "waveform.circle.fill").font(.largeTitle)
        Text(helper.status).font(.headline).accessibilityAddTraits(.updatesFrequently)
        if !helper.measuring {
          Text("\(helper.completed) completed · \(helper.cached) cached inputs").font(.footnote)
        }
        #if os(iOS)
          Text("Keep LayerStream open and your screen unlocked.").font(.footnote)
        #endif
        Spacer()
        Button("Pause") { helper.pause() }
          .buttonStyle(.bordered).controlSize(.large).disabled(helper.stopping)
      } else {
        setup
        Button("Start helping") { start() }.buttonStyle(.borderedProminent).controlSize(.large)
      }
      #if os(macOS)
        Button("Quit LayerStream") {
          helper.pause()
          NSApplication.shared.terminate(nil)
        }
        .buttonStyle(.plain).foregroundStyle(.secondary)
      #endif
    }
    .padding()
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .background(Color.black.ignoresSafeArea())
    .foregroundStyle(helper.running ? Color(white: 0.48) : .white)
    .preferredColorScheme(.dark)
    .alert(
      "LayerStream",
      isPresented: Binding(
        get: { helper.lastError != nil }, set: { if !$0 { helper.lastError = nil } })
    ) {
      Button("OK") { helper.lastError = nil }
    } message: {
      Text(helper.lastError ?? "")
    }
    .confirmationDialog(
      "Clear all cached tensor files on this device?", isPresented: $helper.clearing
    ) {
      Button("Clear cache", role: .destructive) {
        do {
          try TensorStore.clear()
          helper.cached = 0
        } catch { helper.lastError = "Could not remove the cache." }
      }
    }
    #if os(iOS)
      .sheet(isPresented: $helper.scan) {
        QRScanner { text in
          helper.scan = false
          importInvitation(text)
        }
      }
    #endif
  }

  private var setup: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 12) {
        Text("LayerStream").font(.title2.bold())
        Text(helper.status).foregroundStyle(.secondary)
        HStack {
          Button("Paste pairing") {
            #if os(iOS)
              importInvitation(UIPasteboard.general.string)
            #else
              importInvitation(NSPasteboard.general.string(forType: .string))
            #endif
          }
          #if os(iOS)
            if QRScanner.available { Button("Scan QR") { helper.scan = true } }
          #endif
        }
        TextField(
          "https://coordinator:8794",
          text: Binding(
            get: { endpoint },
            set: {
              endpoint = $0
              helper.token = ""
              helper.remember = false
            }))
        TextField("Paired worker name", text: $name)
        SecureField("Pairing token", text: $helper.token)
        Toggle("Save token in Keychain", isOn: $helper.remember)
        HStack {
          Button("Load saved token") {
            guard let url = try? Pairing.endpoint(endpoint),
              let value = Pairing.read(url, name: name)
            else {
              helper.lastError = "No saved token for this address and worker name."
              return
            }
            helper.token = value
            helper.remember = true
          }
          Button("Forget token") {
            do {
              try Pairing.store(nil, for: Pairing.endpoint(endpoint), name: name)
              helper.token = ""
              helper.remember = false
            } catch { helper.lastError = error.localizedDescription }
          }
        }
        Divider()
        Picker("Compute", selection: $engine) {
          ForEach(Engine.allCases) { e in Text(e.rawValue).tag(e) }
        }
        Stepper("Working memory  \(memory) MiB", value: $memory, in: 256...4096, step: 128)
        Stepper("Cache  \(disk) GiB", value: $disk, in: 1...32)
        Button("Clear cached inputs") { helper.clearing = true }
        Toggle("Output head gradients", isOn: $heads)
        Toggle("LoRA gradients", isOn: $adapters)
        DisclosureGroup("Device speed", isExpanded: $showSpeed) {
          Text("Time per batch of synthetic gradients. Lower is faster. Wi-Fi time is excluded.")
            .font(.footnote).foregroundStyle(.secondary)
          Button("Run speed test") { helper.measure() }.disabled(helper.hot)
          ForEach(helper.speeds.indices, id: \.self) { i in
            let sample = helper.speeds[i]
            LabeledContent(sample.title + " · " + (sample.engine == "metal" ? "Metal" : "CPU")) {
              Text(String(format: "%.2f ms", sample.medianMs)).monospacedDigit()
            }.font(.footnote)
          }
        }
        DisclosureGroup("Scheduling estimates") {
          VStack {
            Text("Set relative compute speed and link estimates. These values are not measured.")
              .font(.footnote)
            LabeledContent("Relative speed") {
              TextField("1", value: $speed, format: .number).frame(width: 90)
            }
            LabeledContent("Link Mbps") {
              TextField("100", value: $network, format: .number).frame(width: 90)
            }
            LabeledContent("Round trip ms") {
              TextField("20", value: $latency, format: .number).frame(width: 90)
            }
          }
        }
        Text(
          "Pair only with your trusted coordinator. Inputs can contain private model weights and training data. Pause before clearing the cache."
        )
        .font(.footnote).foregroundStyle(.secondary)
        #if os(iOS)
          Text("Keep this app visible on Wi-Fi. Locking the screen or leaving the app pauses work.")
            .font(.footnote).foregroundStyle(.secondary)
        #endif
      }
      .textFieldStyle(.roundedBorder)
      #if os(iOS)
        .textInputAutocapitalization(.never)
        .autocorrectionDisabled()
      #endif
    }
  }

  private func importInvitation(_ text: String?) {
    guard let text, text.utf8.count <= 4096,
      let invitation = try? JSONDecoder().decode(Invitation.self, from: Data(text.utf8)),
      (try? Pairing.endpoint(invitation.url)) != nil,
      Job.valid(invitation.token, "[A-Za-z0-9_-]{43}")
    else {
      helper.lastError = "Use the pairing JSON supplied by your coordinator."
      return
    }
    endpoint = invitation.url
    name = invitation.name ?? name
    helper.token = invitation.token
    helper.remember = false
  }

  private func start() {
    #if os(iOS)
      let platform = UIDevice.current.userInterfaceIdiom == .pad ? "ipados" : "ios"
    #else
      let platform = "macos"
    #endif
    do {
      let worker = Settings(
        url: try Pairing.endpoint(endpoint), name: name, token: helper.token,
        platform: platform, engine: engine, memory: memory << 20, disk: disk << 30,
        kinds: (heads ? ["head"] : []) + (adapters ? ["lora"] : []),
        rate: speed, mbps: network, rtt: latency)
      helper.start(worker, remember: helper.remember)
    } catch { helper.lastError = error.localizedDescription }
  }
}
