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
        @Bindable var recorder = recorder
        NavigationStack {
            List {
                Section("Logging") {
                    Picker("Sample rate", selection: $recorder.sampleRateHz) {
                        Text("50 Hz").tag(50.0)
                        Text("100 Hz").tag(100.0)
                        Text("200 Hz").tag(200.0)
                    }
                    .disabled(recorder.isRecording)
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
                        Button {
                            exportURL = zipped(url).map(ExportItem.init)
                        } label: {
                            Image(systemName: "square.and.arrow.up")
                        }
                        .buttonStyle(.borderless)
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
