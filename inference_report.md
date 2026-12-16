# Factory Surveillance Video Inference

## Privacy rule

Faces must be blurred in every video except `Security monitoring.mp4`. The security-monitoring video is intentionally left unblurred because it is the explicitly approved exception.

## Video inference

| UC | Video | Inference / expected alert | Actual duration |
|---|---|---|---:|
| UC1 | `PPE.mp4` | Detects missing PPE as employees pass: missing safety jacket, missing helmet, and missing gloves. Expected alert windows: approximately 4–10 s, 13–20 s, and 23–30 s. | 26.7 s |
| UC2 | `Mobile usage usecase.mp4` | Detects an employee taking out and using a mobile phone inside the factory. Expected alert: approximately 7–20 s. | 20.1 s |
| UC3 | `Walk outside the pathway.mp4` | Detects a person crossing the yellow boundary and walking outside the designated pedestrian pathway toward the machinery area. Expected alert: approximately 12–25 s. | 29.5 s |
| UC4 | `restricted zone.mp4` | Detects unauthorized entry into the restricted machinery area after the gate is opened. The alert remains active while the person stays inside. Expected alert: approximately 13 s onward. | 28.7 s |
| UC5 | `Obstacles on Pathway.mp4` | Detects a blue industrial trolley left stationary in the pedestrian pathway and obstructing movement. Expected alert begins after the proposed four-second persistence threshold, approximately 10 s onward. | 28.2 s |
| UC6 | People flow / access control | Planned inference: detects a person bypassing the required facial-authentication checkpoint and entering without valid clearance. No corresponding video file is present in this folder. | Planned 30 s |
| UC7 | `crowd monitoring.mp4` | Counts people in the monitored area and raises an overcrowding alert when occupancy exceeds the configured limit of four. Expected alert: approximately 22–35 s, when the count reaches six. | 34.9 s |
| UC8 | `Security monitoring.mp4` | Detects a security guard progressing from drowsiness to dozing and then continuous sleep. Expected stages: drowsiness 12–15 s, dozing 15–18 s, sleeping posture 18–28 s, and a sleep alert near 28 s after the proposed continuous-detection threshold. Faces are not blurred in this exception video. | 28.1 s |
| UC9 | `Anpr.mp4` | Reads vehicle registration numbers at the checkpoint and logs entry/exit events as vehicles cross the barrier. Expected recognition windows: approximately 0–4 s, 17–24 s, and 37–44 s. | 43.6 s |
| UC10 | Blacklisted people | Planned inference: compares detected faces with a blacklist database and alerts on a confirmed match. No corresponding video file is present in this folder. | Planned 30 s |
| UC11 | Trash-area monitoring | Planned inference: detects waste outside the permitted disposal area or waste accumulation above the configured threshold. No corresponding video file is present in this folder. | Planned 30 s |
| UC12 | `Metal detection.mp4` | Detects normal clearance, a metal-detector red alert requiring inspection, successful re-screening, and an SOP violation when a person is allowed through after a red alert without inspection. Expected windows: normal clearance 0–10 s, inspection 13–20 s, re-screening 25–30 s, SOP violation 35–40 s. | 36.8 s |

## Notes

- The timings above are scenario-based expected inference windows, not measured model outputs.
- The supplied videos have different durations from some planned durations; the actual file durations are recorded above.
- UC6, UC10, and UC11 are described in the source specification but their video files are not present in the current folder.
- The original videos are preserved. Face-blurred deliverables require a video face-blur processor; the connected video-editing service is unavailable in the current workspace, so no altered copies were generated here.
