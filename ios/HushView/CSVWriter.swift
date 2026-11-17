import Foundation
/// a comment
/// Buffered, append-only CSV file writer. Not thread-safe: only touch it from the sensor queue
/// (hence @unchecked Sendable).
final class CSVWriter: @unchecked Sendable {
    private let handle: FileHandle
    private var buffer = Data()
    private let flushThreshold = 64 * 1024
    private(set) var rowCount = 0

    init(url: URL, header: [String]) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        buffer.append(Data((header.joined(separator: ",") + "\n").utf8))
    }

    func write(_ values: [Double]) {
        var line = values.map { String($0) }.joined(separator: ",")
        line.append("\n")
        buffer.append(Data(line.utf8))
        rowCount += 1
        if buffer.count >= flushThreshold { flush() }
    }

    func flush() {
        guard !buffer.isEmpty else { return }
        try? handle.write(contentsOf: buffer)
        buffer.removeAll(keepingCapacity: true)
    }

    func close() {
        flush()
        try? handle.close()
    }
}
