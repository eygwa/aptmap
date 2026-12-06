import SwiftUI

struct ContentView: View {
    var body: some View {
        TabView {
            Tab("Record", systemImage: "record.circle") { RecordView() }
            Tab("Sessions", systemImage: "folder") { SessionsView() }
        }
    }
}

// MARK: - Record

struct RecordView: View {
    @Environment(SensorRecorder.self) private var recorder

    var body: some View {
        NavigationStack {
            List {
                Section("Logging") {
                    LabeledContent("Sample rate", value: "\(Int(recorder.sampleRateHz)) Hz")
                    LabeledContent("Elapsed") {
                        if recorder.isRecording, let start = recorder.startDate {
                            Text(start, style: .timer).monospacedDigit()
                        } else {
                            Text("0:00").monospacedDigit()
                        }
                    }
                }
                
                Button {
                    recorder.isRecording ? recorder.stop() : recorder.start()
                } label: {
                    Label(recorder.isRecording ? "Stop recording" : "Start recording",
                          systemImage: recorder.isRecording ? "stop.fill" : "record.circle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(recorder.isRecording ? .red : .accentColor)
                .listRowInsets(EdgeInsets())
                .listRowBackground(Color.clear)

                if recorder.isRecording {
                    Button {
                        recorder.markRest()
                    } label: {
                        Label("Mark rest", systemImage: "pause.circle")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .listRowInsets(EdgeInsets())
                    .listRowBackground(Color.clear)

                    if !recorder.restTicks.isEmpty {
                        Section("Rest ticks") {
                            Text("[" + recorder.restTicks.map(String.init).joined(separator: ", ") + "]")
                                .font(.body.monospaced())
                                .textSelection(.enabled)
                        }
                    }
                }

                if let error = recorder.errorMessage {
                    Section { Text(error).foregroundStyle(.red) }
                }

                Section("Sensor Readings") {
                    let l = recorder.live
                    VectorRow(label: "User accel (m/s^2)", v: l.userAccel)
                    VectorRow(label: "Gravity (m/s^2)", v: l.gravity)
                    VectorRow(label: "Gyro (rad/s)", v: l.rotationRate)
                    VectorRow(label: "Roll/Pitch/Yaw (°)", v: l.attitude * (180 / .pi), digits: 1)
                    VectorRow(label: "Magnetometer (µT)", v: l.magneticField, digits: 1)
                    LabeledContent("Pressure (kPa)",
                                   value: l.pressureKPa.map { String(format: "%.3f", $0) } ?? "–")
                    LabeledContent("Rel. altitude (m)",
                                   value: l.relativeAltitude.map { String(format: "%.2f", $0) } ?? "–")
                }
                .monospacedDigit()

                if !recorder.sampleCounts.isEmpty {
                    Section("Samples written") {
                        ForEach(recorder.sampleCounts.sorted(by: { $0.key < $1.key }), id: \.key) { name, count in
                            LabeledContent(name, value: "\(count)")
                        }
                    }
                }

                Section("Sensors on this device") {
                    ForEach(recorder.availability, id: \.name) { item in
                        LabeledContent(item.name) {
                            Image(systemName: item.available ? "checkmark.circle.fill" : "xmark.circle")
                                .foregroundStyle(item.available ? .green : .secondary)
                        }
                    }
                }
            }
            .navigationTitle("HushView Logger")
        }
    }
}

private struct VectorRow: View {
    let label: String
    let v: SIMD3<Double>
    var digits = 3

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            HStack {
                ForEach(0..<3, id: \.self) { i in
                    Text(String(format: "%+.\(digits)f", v[i]))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .font(.system(.body, design: .monospaced))
        }
    }
}

// MARK: - Sessions

struct SessionsView: View {
    @Environment(SensorRecorder.self) private var recorder
    @State private var sessions: [URL] = []
    @State private var exportURL: ExportItem?
    @AppStorage("serverURL") private var serverURL = "http://192.168.1.100:8080/write_trace"
    @State private var uploadTarget: URL?       // session waiting for the URL prompt
    @State private var uploading: Set<URL> = []
    @State private var uploaded: Set<URL> = []
    @State private var uploadResult: UploadResult?

    var body: some View {
        NavigationStack {
            List {
                if sessions.isEmpty {
                    ContentUnavailableView("No recordings yet", systemImage: "waveform.path",
                                           description: Text("Record a walk on the Record tab."))
                }
                ForEach(sessions, id: \.self) { url in
                    HStack {
                        VStack(alignment: .leading) {
                            Text(url.lastPathComponent).font(.body.monospaced())
                            Text(sizeString(of: url)).font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        if uploading.contains(url) {
                            ProgressView()
                        } else {
                            Button {
                                uploadTarget = url
                            } label: {
                                Image(systemName: uploaded.contains(url) ? "checkmark.icloud" : "icloud.and.arrow.up")
                            }
                            .buttonStyle(.borderless)
                        }
                        Button {
                            exportURL = zipped(url).map(ExportItem.init)
                        } label: {
                            Image(systemName: "square.and.arrow.up")
                        }
                        .buttonStyle(.borderless)
                        .padding(.leading, 12)
                    }
                }
                .onDelete { offsets in
                    for i in offsets { try? FileManager.default.removeItem(at: sessions[i]) }
                    reload()
                }
            }
            .navigationTitle("Sessions")
            .toolbar { EditButton() }
            .onAppear(perform: reload)
            .refreshable { reload() }
            .sheet(item: $exportURL) { item in ShareSheet(url: item.url) }
            .alert("Send to server", isPresented: Binding(
                get: { uploadTarget != nil }, set: { if !$0 { uploadTarget = nil } })
            ) {
                TextField("http://host:8080/write_trace", text: $serverURL)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                Button("Cancel", role: .cancel) {}
                Button("Send") {
                    if let dir = uploadTarget { upload(dir) }
                }
            } message: {
                Text(uploadTarget?.lastPathComponent ?? "")
            }
            .alert(item: $uploadResult) { r in
                Alert(title: Text(r.title), message: Text(r.message))
            }
        }
    }

    private func reload() {
        let dir = SensorRecorder.sessionsDirectory
        let urls = (try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
        sessions = urls
            .filter(\.hasDirectoryPath)
            // hide the session that is still being written
            .filter { !(recorder.isRecording && $0.standardizedFileURL == recorder.currentSessionURL?.standardizedFileURL) }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    private func upload(_ dir: URL) {
        guard let endpoint = SessionUploader.endpoint(from: serverURL) else {
            uploadResult = UploadResult(title: "Invalid URL", message: serverURL)
            return
        }
        uploading.insert(dir)
        Task {
            defer { uploading.remove(dir) }
            do {
                let reply = try await SessionUploader.send(sessionDir: dir, to: endpoint)
                uploaded.insert(dir)
                uploadResult = UploadResult(title: "Sent \(dir.lastPathComponent)", message: reply)
            } catch {
                uploadResult = UploadResult(title: "Upload failed", message: error.localizedDescription)
            }
        }
    }

    private func sizeString(of dir: URL) -> String {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        let bytes = files.reduce(0) { $0 + ((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
        return ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }

    /// Zips a session folder into the temp directory so it can be AirDropped/shared as one file.
    private func zipped(_ dir: URL) -> URL? {
        let dest = FileManager.default.temporaryDirectory.appending(path: dir.lastPathComponent + ".zip")
        var result: URL?
        var coordError: NSError?
        NSFileCoordinator().coordinate(readingItemAt: dir, options: .forUploading, error: &coordError) { tmpZip in
            try? FileManager.default.removeItem(at: dest)
            if (try? FileManager.default.copyItem(at: tmpZip, to: dest)) != nil { result = dest }
        }
        return result
    }
}

private struct UploadResult: Identifiable {
    let id = UUID()
    let title: String
    let message: String
}

/// Sends a session folder to the server's /write_trace route, in the JSON shape
/// server/writetrace_supp.session_from_payload expects (same as server/send_session.py):
///   {"name": str, "meta": object, "device_motion": <csv text>, "barometer": <csv text> | null,
///    "rest_ticks": [int]}
enum SessionUploader {
    struct ServerError: LocalizedError {
        let status: Int
        let body: String
        var errorDescription: String? { "HTTP \(status): \(body)" }
    }

    /// Accepts "host:8080", "http://host:8080" or a full URL; a bare host gets /write_trace.
    static func endpoint(from text: String) -> URL? {
        var t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !t.contains("://") { t = "http://" + t }
        guard var c = URLComponents(string: t), c.host?.isEmpty == false else { return nil }
        if c.path.isEmpty || c.path == "/" { c.path = "/write_trace" }
        return c.url
    }

    static func send(sessionDir dir: URL, to endpoint: URL) async throws -> String {
        let body = try await Task.detached { try payload(for: dir) }.value
        var req = URLRequest(url: endpoint, timeoutInterval: 300) // server runs RoNIN before replying
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let (data, resp) = try await URLSession.shared.upload(for: req, from: body)
        let text = String(decoding: data, as: UTF8.self)
        let status = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else { throw ServerError(status: status, body: text) }
        return text
    }

    private static func payload(for dir: URL) throws -> Data {
        let dm = try String(contentsOf: dir.appending(path: "device_motion.csv"), encoding: .utf8)
        let baro = try? String(contentsOf: dir.appending(path: "barometer.csv"), encoding: .utf8)
        var meta: [String: Any] = [:]
        if let d = try? Data(contentsOf: dir.appending(path: "meta.json")),
           let m = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            meta = m
        }
        // Rest marks go top-level (see below), not inside meta.
        meta["rest_ticks"] = nil
        meta["rest_ticks_note"] = nil
        var restTicks: [Int] = []
        if let d = try? Data(contentsOf: dir.appending(path: "rest_ticks.json")),
           let r = try? JSONSerialization.jsonObject(with: d) as? [Int] {
            restTicks = r
        }

        let obj: [String: Any] = [
            "name": dir.lastPathComponent,
            "meta": meta,
            "device_motion": dm,
            "barometer": baro ?? NSNull(),
            "rest_ticks": restTicks,
        ]
        return try JSONSerialization.data(withJSONObject: obj)
    }
}

private struct ExportItem: Identifiable {
    let url: URL
    var id: URL { url }
}

/// System share sheet (AirDrop, Files, Mail, ...).
private struct ShareSheet: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
