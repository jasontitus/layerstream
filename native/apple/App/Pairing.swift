import Foundation
import Security

enum Pairing {
  static func endpoint(_ input: String) throws -> URL {
    guard var parts = URLComponents(string: input.trimmingCharacters(in: .whitespacesAndNewlines)),
      parts.scheme?.lowercased() == "https",
      let host = parts.host, !host.isEmpty,
      parts.user == nil, parts.password == nil,
      parts.query == nil, parts.fragment == nil,
      parts.percentEncodedPath == "" || parts.percentEncodedPath == "/",
      (1...65535).contains(parts.port ?? 443)
    else {
      throw WorkerError.message("Enter the HTTPS origin of the coordinator without a path.")
    }
    parts.scheme = "https"
    parts.path = ""
    if parts.port == 443 { parts.port = nil }
    guard let url = parts.url else { throw WorkerError.message("Invalid coordinator address.") }
    return url
  }

  private static func query(_ url: URL, name: String) -> [String: Any] {
    [
      kSecClass as String: kSecClassGenericPassword,
      kSecAttrService as String: Bundle.main.bundleIdentifier ?? "org.layerstream.helper",
      kSecAttrAccount as String: url.absoluteString + "/" + name,
      kSecUseDataProtectionKeychain as String: true,
    ]
  }

  static func read(_ url: URL, name: String) -> String? {
    var request = query(url, name: name)
    request[kSecReturnData as String] = true
    request[kSecMatchLimit as String] = kSecMatchLimitOne
    var result: CFTypeRef?
    guard SecItemCopyMatching(request as CFDictionary, &result) == errSecSuccess,
      let data = result as? Data
    else { return nil }
    return String(data: data, encoding: .utf8)
  }

  static func store(_ token: String?, for url: URL, name: String) throws {
    guard Job.name(name) else { throw WorkerError.message("Enter the paired worker name.") }
    let request = query(url, name: name)
    let status: OSStatus
    if let token {
      let attrs: [String: Any] = [
        kSecValueData as String: Data(token.utf8),
        kSecAttrAccessible as String: kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
      ]
      let update = SecItemUpdate(request as CFDictionary, attrs as CFDictionary)
      status =
        update == errSecItemNotFound
        ? SecItemAdd(request.merging(attrs) { _, new in new } as CFDictionary, nil)
        : update
    } else {
      status = SecItemDelete(request as CFDictionary)
    }
    guard status == errSecSuccess || (token == nil && status == errSecItemNotFound) else {
      throw WorkerError.message(
        "Keychain access failed. Check the app signature or pair without saving.")
    }
  }
}
