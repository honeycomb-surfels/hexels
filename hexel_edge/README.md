<p align="center">
  <img src="assets/logo-wordmark.svg" width="360" alt="Hexel Edge">
</p>

**Turn photos and videos into a 3D scene on your iPhone or iPad and keep your data *private*.**
We’re working on the browser and Android versions of Hexel Edge.

| Platform | Status |
| --- | --- |
| iPad | ✓ Capture, train, and explore. [Install with Xcode](apple/iOS/README.md#build) |
| iPhone | ✓ Capture, train, and explore. [Install with Xcode](apple/iOS/README.md#build) |
| [Android](android/README.md#build) | View scenes on Android 8+. Build from two photos on Android 9+. |
| [Browser](viewer/README.md) | View scenes offline in a WebGL 2 browser. |

Hexel Edge doesn’t require you to supply a point cloud or clean up your photos.
We’re still improving the app and welcome [code contributions](https://github.com/honeycomb-surfels/hexels/pulls) and [financial support](https://toshi2k2.github.io/contact/).

<p align="center">
  <a href="apple/iOS/README.md#build"><strong>Build the app</strong></a> ·
  <a href="#get-started">Capture</a> ·
  <a href="#explore-truck-in-3d">Watch the demo</a> ·
  <a href="#surface-extraction">Extract a mesh</a>
</p>

<a name="truck-on-ipad"></a>

## Example from the app (trained from images *only* on an iPad)

![A new view of the blue flatbed truck rendered on iPad with photo texture.](assets/truck-ipad.png)

<p align="center"><strong>219 photos · 149,815 Hexels · 2,000 steps</strong><br>
  <sub>Novel view of Truck, trained and rendered entirely on an M2 iPad Pro.<br>
  Camera alignment took 4 min 42 s. Training took 1 min 58 s. Peak sampled memory was 262 MiB.<br>
  Images of the Truck scene from <a href="https://www.tanksandtemples.org/">Tanks and Temples</a> (Knapitsch et al., 2017).</sub>
</p>

**The only inputs were RGB photos.** No LiDAR or precomputed geometry was required.
Hexel Edge estimated the camera poses and built its own sparse point cloud on the iPad.

### Explore Truck in 3D

<p align="center">
  <a href="assets/truck-explore.mp4"><img src="assets/truck-explore.webp" width="864" alt="Orbit around the blue truck, turn to look across the hood, then walk past the front wheel."></a><br>
  <a href="assets/truck-explore.mp4"><strong>Watch the 10-second demo</strong> (MP4)</a>
</p>

**Orbit** turns around a point on the truck. **Look** turns the camera in
place. **Walk** moves it through the scene.

For this demo, an M2 iPad Pro trained **146,273 Hexels** for **5,000 steps**
on the same 219 photos. We scripted the **Explore** controls in the iPad
simulator and rendered the views offline on a Mac in **Photo texture** mode.

Each Hexel is a flat hexagon aligned with a surface. Its color can vary
from edge to edge. To our knowledge, ***Hexel Edge is the first iPhone and
iPad app with public source code that trains these surface-aligned
primitives from photos alone, entirely on device.***

## Get started

1. [Build the app in Xcode](apple/iOS/README.md#build) for a supported iPhone or iPad running iOS or iPadOS 18 or later.
2. In **Memories**, choose **Capture** or **Import**. Start with 20–40
   overlapping photos of a stationary subject. Move around it in a slow
   arc, keep the same lens and zoom, and select the photos in order.
3. Keep the app open while it builds the scene. Tap **Explore while building**
   to see the first pass, or **Pause and save** to continue later.
4. In **Explore in 3D**, tap a surface and drag to orbit it. Use **Walk**
   to move through the scene. Pause to let the view sharpen.

## Surface extraction

Choose **Create surface** under **Portable 3D**. Hexel Edge renders depth
from several viewpoints and fuses those depth maps into a triangle mesh.
Tap **View surface** to inspect it or **Share colored mesh** to export a
PLY file with vertex colors.

|                                         Geometry                                         |                                                   Photo texture                                                   |
| :---------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------: |
| ![Shaded mesh of the stepped gables and roof of a model building.](assets/dtu24-mesh.png) | ![The same triangles with the red brickwork and windows projected from training photos.](assets/dtu24-texture.png) |

**[DTU Scan 24](THIRD_PARTY.md#dtu-dataset)** · An M2 iPad trained on
42 photos and fused 24 depth maps into 164,792 triangles. Both views show
the same iPad mesh rendered on a Mac. The window frames and brickwork
come from the photos.

### Hexel surface extraction

To export individual Hexels, open **Advanced studio → 3D exports → Surface patches**.
Tap **Prepare export**, then **Export**. This PLY keeps the colored hexagons
separate, so you may see gaps between them.

## Share a scene

| Export       | Open with                                                                       |
| ------------ | ------------------------------------------------------------------------------- |
| `.html`    | A WebGL 2 browser. The optional photo texture embeds copies of training photos. |
| `.hexview` | The [web viewer](viewer/README.md) or [Android app](android/README.md)            |
| `.mp4`     | A video player                                                                  |
| `.ply`     | A mesh viewer that supports vertex colors                                       |

Use **Back up memory** to move an editable project to another device.
Backups include photos and are unencrypted.

[iPhone and iPad guide](apple/iOS/README.md) · [Mac CLI](apple/README.md) · [Scene preparation](tools/README.md)

Hexel Edge uses the [Honeycomb-Surfels](https://arxiv.org/abs/2610.37668)
representation by Prakhar Kaushik, Soumava Paul, and Alan Yuille.

[Citation](CITATION.cff) · [License](LICENSE) · [Third-party notices](THIRD_PARTY.md)
