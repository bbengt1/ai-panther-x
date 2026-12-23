# Black Panther X hardware notes

Saved December 23, 2026, so the upgrade ideas are not lost. Nothing here has been purchased.

## Direction

Start with the Mac approach: program the robot from a Mac already on hand, using MirrorMe's free SDK. The later goal is for the robot to see and interact.

## Later additions

### Depth camera, $399 to $429

Either camera lets the robot see and avoid obstacles.

- [RealSense D435i](https://store.realsenseai.com/buy-intel-realsense-depth-camera-d435i.html), $399
- [Looper Insight 9](https://aifitlab.com/products/looper-robotics-insight-9-camera), $429

### Jetson Orin Nano Super, $399

The [Jetson Orin Nano Super developer kit](https://www.cnx-software.com/2026/07/22/nvidia-increases-the-price-of-jetson-modules-and-devkits-by-up-to-101/) can run AI vision and a local AI model on the robot. It is the most capable option, but with a camera it gets expensive.

The kit has no built-in microphone and no built-in speaker. NVIDIA's carrier-board specification lists USB, Ethernet, DisplayPort, camera connectors, and a 40-pin header with I2S audio pins, but no onboard mic or speaker. A USB microphone and a USB speaker can be plugged in. The 40-pin header can also take an audio board.
