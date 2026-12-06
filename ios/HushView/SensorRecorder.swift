import CoreMotion
import Foundation
import Observation
import UIKit

/// Latest sensor values, for the on-screen live readout only (not what gets saved).
struct LiveReadings {
    var userAccel = SIMD3<Double>()   // g, gravity removed
    var gravity = SIMD3<Double>()     // g
    var rotationRate = SIMD3<Double>() // rad/s, bias-corrected
    var attitude = SIMD3<Double>()    // roll, pitch, yaw in radians
    var magneticField = SIMD3<Double>() // µT, raw
    var pressureKPa: Double?
    var relativeAltitude: Double?     // m since recording started
}

///RoNIN was written on android devices & i imavine their model wont work if my outputs dont look like theirs
///we need to normalize our outputs to match theirs, which are in m/s^2 instead of g
let g0 = -9.80665

/// Records Core Motion sensors to CSV files, one folder per session:
///
///   Documents/sessions/<yyyy-MM-dd_HH-mm-ss>/
///     device_motion.csv  fused: attitude, rotation rate, user accel, gravity, calibrated mag
///     accelerometer.csv  raw accelerometer (g, includes gravity)
///     gyroscope.csv      raw gyroscope (rad/s, not bias-corrected)
///     magnetometer.csv   raw magnetometer (µT, not calibrated)
///     barometer.csv      pressure (kPa) and relative altitude (m)
///     meta.json          device, rates, units, and how to convert timestamps to Unix time
///
/// Every CSV's first column `t` is seconds since the phone booted (Core Motion's clock),
/// shared by all files so streams line up. meta.json has the offset to Unix time.
@MainActor
@Observable
final class SensorRecorder {
    private(set) var isRecording = false
    private(set) var startDate: Date?
    private(set) var currentSessionURL: URL?
    private(set) var live = LiveReadings()
    private(set) var sampleCounts: [String: Int] = [:]
    /// 0-based row indices into device_motion.csv (excluding header) where "mark rest" was pressed.
    private(set) var restTicks: [Int] = []
    /// Fixed at 200 Hz (RoNIN's rate). Note: Core Motion on iPhone delivers at most ~100 Hz,
    /// so the CSVs come out at 100 Hz; the server upsamples to 200 Hz.
    let sampleRateHz: Double = 200
    var errorMessage: String?

    private let motion = CMMotionManager()
    private let altimeter = CMAltimeter()
    // All sensor callbacks and file writes happen on this one serial queue.
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "HushView.sensors"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInitiated
        return q
    }()
    private var writers: [String: CSVWriter] = [:]
    private var startUptime: TimeInterval = 0
    private var uiTimer: Timer?

    var availability: [(name: String, available: Bool)] {
        [
            ("Device motion", motion.isDeviceMotionAvailable),
            ("Accelerometer", motion.isAccelerometerAvailable),
            ("Gyroscope", motion.isGyroAvailable),
            ("Magnetometer", motion.isMagnetometerAvailable),
            ("Barometer", CMAltimeter.isRelativeAltitudeAvailable()),
        ]
    }

    static var sessionsDirectory: URL {
        URL.documentsDirectory.appending(path: "sessions", directoryHint: .isDirectory)
    }

    // MARK: - Start / stop

    func start() {
        guard !isRecording else { return }
        errorMessage = nil

        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let now = Date()
        let dir = Self.sessionsDirectory.appending(path: formatter.string(from: now), directoryHint: .isDirectory)

        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            writers = try makeWriters(in: dir)
        } catch {
            errorMessage = "Could not create session files: \(error.localizedDescription)"
            return
        }

        startDate = now
        startUptime = ProcessInfo.processInfo.systemUptime
        currentSessionURL = dir
        sampleCounts = [:]
        restTicks = []
        live = LiveReadings()
        isRecording = true
        UIApplication.shared.isIdleTimerDisabled = true // keep screen on; sensors pause when locked

        Self.startSensors(
            motion: motion, altimeter: altimeter, queue: queue, writers: writers,
            rateHz: sampleRateHz
        ) { [weak self] update in
            Task { @MainActor in self?.apply(update) }
        }
        uiTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refreshCounts() }
        }
    }

    func stop() {
        guard isRecording else { return }
        motion.stopDeviceMotionUpdates()
        motion.stopAccelerometerUpdates()
        motion.stopGyroUpdates()
        motion.stopMagnetometerUpdates()
        altimeter.stopRelativeAltitudeUpdates()
        uiTimer?.invalidate()
        uiTimer = nil

        // Let any queued callbacks finish, then close files on the sensor queue.
        queue.addOperation { [writers] in writers.values.forEach { $0.close() } }
        queue.waitUntilAllOperationsAreFinished()
        refreshCounts()
        writeMetadata()

        writers = [:]
        isRecording = false
        UIApplication.shared.isIdleTimerDisabled = false
    }

    /// Records the current device_motion tick (index of the latest written row).
    func markRest() {
        guard isRecording, let w = writers["device_motion"] else { return }
        // rowCount is mutated on the sensor queue; a one-sample-stale read is fine here.
        restTicks.append(max(w.rowCount - 1, 0))
    }

    // MARK: - Sensors

    private func makeWriters(in dir: URL) throws -> [String: CSVWriter] {
        let specs: [String: [String]] = [
            "device_motion": [
                "t",
                "qx", "qy", "qz", "qw",
                "roll", "pitch", "yaw",
                "rot_x", "rot_y", "rot_z",
                "user_acc_x", "user_acc_y", "user_acc_z",
                "grav_x", "grav_y", "grav_z",
                "mag_cal_x", "mag_cal_y", "mag_cal_z", "mag_cal_accuracy",
            ],
            "accelerometer": ["t", "acc_x", "acc_y", "acc_z"],
            "gyroscope": ["t", "gyro_x", "gyro_y", "gyro_z"],
            "magnetometer": ["t", "mag_x", "mag_y", "mag_z"],
            "barometer": ["t", "pressure_kpa", "rel_altitude_m"],
        ]
        var result: [String: CSVWriter] = [:]
        for (name, header) in specs {
            result[name] = try CSVWriter(url: dir.appending(path: "\(name).csv"), header: header)
        }
        return result
    }

    private enum LiveUpdate: Sendable {
        case motion(userAccel: SIMD3<Double>, gravity: SIMD3<Double>, rotation: SIMD3<Double>, attitude: SIMD3<Double>)
        case magnetometer(SIMD3<Double>)
        case barometer(pressureKPa: Double, relativeAltitude: Double)
        case error(String)
    }

    private func apply(_ update: LiveUpdate) {
        switch update {
        case let .motion(u, g, r, a):
            live.userAccel = u; live.gravity = g; live.rotationRate = r; live.attitude = a
        case let .magnetometer(m):
            live.magneticField = m
        case let .barometer(p, alt):
            live.pressureKPa = p; live.relativeAltitude = alt
        case let .error(msg):
            errorMessage = msg
        }
    }

    /// nonisolated so the handlers below run on the sensor queue, not the main actor.
    private nonisolated static func startSensors(
        motion: CMMotionManager, altimeter: CMAltimeter, queue: OperationQueue,
        writers w: [String: CSVWriter], rateHz: Double,
        onLive: @escaping @Sendable (LiveUpdate) -> Void
    ) {
        let interval = 1.0 / rateHz
        var motionTick = 0
        var magTick = 0

        if motion.isDeviceMotionAvailable {
            motion.deviceMotionUpdateInterval = interval
            // Gyro + accel fused attitude with drift-corrected yaw; no magnetometer in the
            // attitude, matching RoNIN's "game rotation vector". Raw mag is logged separately.
            motion.startDeviceMotionUpdates(using: .xArbitraryCorrectedZVertical, to: queue) { dm, _ in
                guard let dm else { return }
                let q = dm.attitude.quaternion
                let a = dm.attitude, r = dm.rotationRate, u = dm.userAcceleration, g = dm.gravity
                let m = dm.magneticField
                w["device_motion"]?.write([
                    dm.timestamp,
                    q.x, q.y, q.z, q.w,
                    a.roll, a.pitch, a.yaw,
                    r.x, r.y, r.z,
                    u.x * g0, u.y * g0, u.z * g0,
                    g.x * g0, g.y * g0, g.z * g0,
                    m.field.x, m.field.y, m.field.z, Double(m.accuracy.rawValue),
                ])
                motionTick += 1
                if motionTick % 10 == 0 { // ~10 Hz UI refresh
                    onLive(.motion(
                        userAccel: SIMD3(u.x, u.y, u.z) * g0,
                        gravity: SIMD3(g.x, g.y, g.z) * g0,
                        rotation: SIMD3(r.x, r.y, r.z),
                        attitude: SIMD3(a.roll, a.pitch, a.yaw)
                    ))
                }
            }
        }

        if motion.isAccelerometerAvailable {
            motion.accelerometerUpdateInterval = interval
            motion.startAccelerometerUpdates(to: queue) { d, _ in
                guard let d else { return }
                w["accelerometer"]?.write([
                    d.timestamp,
                    d.acceleration.x * g0,
                    d.acceleration.y * g0,
                    d.acceleration.z * g0
                ])
            }
        }

        if motion.isGyroAvailable {
            motion.gyroUpdateInterval = interval
            motion.startGyroUpdates(to: queue) { d, _ in
                guard let d else { return }
                w["gyroscope"]?.write([
                    d.timestamp,
                    d.rotationRate.x,
                    d.rotationRate.y,
                    d.rotationRate.z
                ])
            }
        }

        if motion.isMagnetometerAvailable {
            motion.magnetometerUpdateInterval = interval
            motion.startMagnetometerUpdates(to: queue) { d, _ in
                guard let d else { return }
                let f = d.magneticField
                w["magnetometer"]?.write([d.timestamp, f.x, f.y, f.z])
                magTick += 1
                if magTick % 10 == 0 { onLive(.magnetometer(SIMD3(f.x, f.y, f.z))) }
            }
        }

        if CMAltimeter.isRelativeAltitudeAvailable() {
            // Barometer runs at its own fixed rate (~1 Hz); the interval can't be set.
            altimeter.startRelativeAltitudeUpdates(to: queue) { d, error in
                if let error {
                    onLive(.error("Barometer: \(error.localizedDescription)"))
                    return
                }
                guard let d else { return }
                let p = d.pressure.doubleValue, alt = d.relativeAltitude.doubleValue
                w["barometer"]?.write([d.timestamp, p, alt])
                onLive(.barometer(pressureKPa: p, relativeAltitude: alt))
            }
        }
    }

    private func refreshCounts() {
        let w = writers
        // rowCount is only mutated on the sensor queue; a slightly stale read is fine for display.
        sampleCounts = w.mapValues(\.rowCount)
    }

    // MARK: - Metadata

    private func writeMetadata() {
        guard let dir = currentSessionURL, let startDate else { return }
        let device = UIDevice.current
        var systemInfo = utsname()
        uname(&systemInfo)
        let model = withUnsafeBytes(of: &systemInfo.machine) { buf in
            String(decoding: buf.prefix { $0 != 0 }, as: UTF8.self)
        }
        let meta: [String: Any] = [
            "app_version": Bundle.main.infoDictionary?["CFBundleShortVersionString"] ?? "",
            "device_model": model,
            "system_version": "\(device.systemName) \(device.systemVersion)",
            "start_unix": startDate.timeIntervalSince1970,
            "end_unix": Date().timeIntervalSince1970,
            "requested_rate_hz": sampleRateHz,
            // unix_time = t + time_offset
            "time_offset": startDate.timeIntervalSince1970 - startUptime,
            "time_note": "Column t in every CSV is seconds since boot. Unix time = t + time_offset.",
            "attitude_reference_frame": "xArbitraryCorrectedZVertical",
            "sample_counts": sampleCounts,
            "rest_ticks": restTicks,
            "rest_ticks_note": "0-based row indices into device_motion.csv (header excluded) where Mark rest was pressed.",
            "units": [
                "acc / user_acc / grav": "m/s^2",
                "gyro / rot": "rad/s",
                "mag / mag_cal": "microtesla",
                "roll / pitch / yaw": "rad",
                "pressure_kpa": "kPa",
                "rel_altitude_m": "m, relative to start of recording",
                "mag_cal_accuracy": "-1 uncalibrated, 0 low, 1 medium, 2 high",
            ],
            "device_axes": "x right, y toward top of screen, z out of screen",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: dir.appending(path: "meta.json"))
        }
        if let data = try? JSONSerialization.data(withJSONObject: restTicks) {
            try? data.write(to: dir.appending(path: "rest_ticks.json"))
        }
    }
}
