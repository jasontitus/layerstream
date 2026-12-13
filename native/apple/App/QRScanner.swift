#if os(iOS)
  import SwiftUI
  import AVFoundation
  import VisionKit

  struct QRScanner: View {
    let onScan: (String) -> Void
    static var available: Bool { DataScannerViewController.isSupported }
    @Environment(\.dismiss) private var dismiss
    @StateObject private var camera = Camera()
    private final class Camera: ObservableObject {
      @Published var permission = false
      @Published var failed = false
    }

    var body: some View {
      NavigationStack {
        Group {
          if camera.failed {
            Text("Camera unavailable. Allow camera access in Settings or use Paste pairing.")
              .padding()
          } else if camera.permission {
            Preview(onScan: onScan, onFailure: { camera.failed = true })
          } else {
            ProgressView()
          }
        }
        .navigationTitle("Scan pairing code").navigationBarTitleDisplayMode(.inline)
        .toolbar { Button("Cancel") { dismiss() } }
      }.task {
        let allowed = await AVCaptureDevice.requestAccess(for: .video)
        if allowed && DataScannerViewController.isAvailable {
          camera.permission = true
        } else {
          camera.failed = true
        }
      }
    }

    private struct Preview: UIViewControllerRepresentable {
      let onScan: (String) -> Void
      let onFailure: () -> Void

      func makeCoordinator() -> Coordinator { Coordinator(onScan: onScan) }
      func makeUIViewController(context: Context) -> DataScannerViewController {
        let scanner = DataScannerViewController(
          recognizedDataTypes: [.barcode(symbologies: [.qr])],
          qualityLevel: .balanced, recognizesMultipleItems: false
        )
        scanner.delegate = context.coordinator
        DispatchQueue.main.async {
          do { try scanner.startScanning() } catch { onFailure() }
        }
        return scanner
      }
      func updateUIViewController(_ uiViewController: DataScannerViewController, context: Context) {
      }
      static func dismantleUIViewController(
        _ scanner: DataScannerViewController, coordinator: Coordinator
      ) {
        scanner.stopScanning()
      }
      final class Coordinator: DataScannerViewControllerDelegate {
        var found = false
        let onScan: (String) -> Void
        init(onScan: @escaping (String) -> Void) { self.onScan = onScan }
        func dataScanner(
          _ dataScanner: DataScannerViewController, didAdd addedItems: [RecognizedItem],
          allItems: [RecognizedItem]
        ) {
          guard !found else { return }
          for item in addedItems {
            if case .barcode(let qr) = item, let text = qr.payloadStringValue {
              found = true
              dataScanner.stopScanning()
              onScan(text)
              break
            }
          }
        }
      }
    }
  }
#endif
