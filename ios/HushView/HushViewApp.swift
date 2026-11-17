import SwiftUI

@main
struct HushViewApp: App {
    @State private var recorder = SensorRecorder()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(recorder)
        }
    }
}
