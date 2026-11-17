# HushView

**Find a quiet place to study, mapped by the people already walking through the building.**

HushView turns students' everyday movement into an indoor map and a live crowd heat map, then recommends low-density, quiet spots to study. It needs no cameras, beacons or building infrastructure: only the sensors already in a phone.

> Class project for *AI in Mobile Compute Environments*, UT Dallas, Fall 2026.
> Status: 🚧 in active development.

---

## How it works

```
Phone sensors ──► Positioning ──► Floor-plan model ──► Crowd heat map ──► Study-spot finder
 (IMU, mag,       (RoNIN-based     (traces → image →    (where people       (quiet, low-density
  barometer)       dead reckoning)  walls & open floor)  walk and settle)    places to sit)
```

1. **Sensing (iPhone).** Core Motion records the accelerometer, gyroscope, magnetometer and barometer while a user moves through a building.
2. **Positioning.** A learned inertial odometry model (based on [RoNIN](https://ronin.cs.sfu.ca/)) turns raw IMU data into walking trajectories, with no GPS or Wi-Fi required.
3. **Floor-plan generation.** Many users' trajectories are aggregated and rasterized into an image. An image-to-image model, following the approach of SmallMap's DualSTGAN, translates that noisy image into walls and open floor, which are then vectorized into a floor plan. The model is trained on synthetic floor plans with simulated, deliberately drifted traces.
4. **Crowd heat map.** Places where users settle (stay still for a sustained period) are aggregated per map cell into a live density layer.
5. **Study-spot finder.** The app shows the map with the heat map on top and treats density as a *negative* signal: it points you to open space away from the crowd.

## Design goals

- **Zero setup:** no installed sensors, beacons or campus network integration.
- **Efficient:** phones send compact data, not raw sensor streams; heavy models run on the server.
- **Privacy-preserving:** only aggregate density is displayed, with a minimum crowd size per zone. No individual's location is shown to other users.

## Project structure

*(planned; will change as the project develops)*

```
hushview/
├── ios/          # iPhone app: sensor logging, upload, map + heat map display
├── server/       # API, RoNIN inference, rasterization, map generation, heat map
├── training/     # synthetic floor-plan generator, map model training
├── data/         # recorded walks and ground-truth floor plans (not committed)
└── docs/         # proposal, figures, write-up
```

## Getting started

[TBD: setup steps for the iOS app, server and training environment]

## Roadmap

- [ ] Logging app (Core Motion + ARKit poses, CSV export)
- [ ] Stock RoNIN running on recorded walks
- [ ] Synthetic training-data generator
- [ ] Floor-plan model trained and tested on a real space
- [ ] End-to-end pipeline: phone → server → map on phone
- [ ] Crowd heat map overlay
- [ ] *Stretch:* fine-tune RoNIN using ARKit poses as ground truth
- [ ] *Stretch:* multi-floor buildings using the barometer
- [ ] *Stretch:* multi-player drift reduction

## Built on

- **RoNIN:** S. Herath, H. Yan, and Y. Furukawa, "RoNIN: Robust Neural Inertial Navigation in the Wild," ICRA 2020. [Project page](https://ronin.cs.sfu.ca/) · [Code](https://github.com/Sachini/ronin)
- **SmallMap:** Z. Hong, H. Wang, Y. Ding, G. Wang, T. He, and D. Zhang, "SmallMap: Low-cost Community Road Map Sensing with Uncertain Delivery Behavior," IMWUT 2024. [DOI](https://doi.org/10.1145/3659596)
- **CrowdInside:** M. Alzantot and M. Youssef, "CrowdInside: Automatic Construction of Indoor Floorplans," ACM SIGSPATIAL 2012. [arXiv](https://arxiv.org/abs/1209.3794)

## License

[TBD]