# HushView iOS app

Sensor logger: records Core Motion (device motion, raw accelerometer, gyroscope, magnetometer) and the barometer to CSV, one folder per session.

## Project file

The Xcode project is generated from `project.yml` by [XcodeGen](https://github.com/yonaskolb/XcodeGen) (`brew install xcodegen`).
Re-run this after adding/removing Swift files or changing `project.yml`:

```bash
cd ios && xcodegen generate
```

Settings changed by hand in Xcode are overwritten on regenerate, so put them in `project.yml`.

## Running on your iPhone

The simulator has no motion sensors, so real data needs a phone.

1. `open ios/HushView.xcodeproj`
2. Select the **HushView** target → **Signing & Capabilities** → pick your Team (sign in with your Apple ID if asked). To keep this across regenerates, add `DEVELOPMENT_TEAM: <your team id>` under the target's `settings.base` in `project.yml`.
3. Plug in the iPhone, choose it in the device picker at the top, press ▶ (⌘R).
4. First run on the phone: enable **Settings → Privacy & Security → Developer Mode**, and trust the developer certificate under **Settings → General → VPN & Device Management** if prompted.

## Getting the data off the phone

- **Sessions** tab → share icon → AirDrop the zip to your Mac, or
- Files app → On My iPhone → HushView → sessions.

## Data format

See `meta.json` in each session. Every CSV's `t` column is seconds since boot (shared clock across files); Unix time = `t + time_offset`. Keep the screen on while recording — sensors pause when the phone locks.
