// swift-tools-version: 5.9
import PackageDescription

let package = Package(
  name: "LayerStreamWorker",
  platforms: [.macOS(.v14), .iOS(.v17)],
  products: [.library(name: "LayerStreamWorker", targets: ["LayerStreamWorker"])],
  targets: [
    .target(
      name: "LayerStreamWorker", path: "Shared",
      swiftSettings: [
        .unsafeFlags(["-Xcc", "-DACCELERATE_NEW_LAPACK"])
      ]),
    .testTarget(
      name: "LayerStreamWorkerTests", dependencies: ["LayerStreamWorker"], path: "Tests",
      exclude: ["bench_hub.py"],
      swiftSettings: [
        .unsafeFlags(["-Xcc", "-DACCELERATE_NEW_LAPACK"])
      ]),
  ]
)
