<p align="center">
  <img src="assets/logo-wordmark.svg" width="320" alt="Hexel Edge">
</p>

Hexel Edge builds a 3D scene from overlapping photos, a video, or a guided
camera scan. Camera alignment, training, and rendering run on your iPhone
or iPad. Photo imports work without LiDAR or precomputed camera poses.

## Get started

1. [Build the app in Xcode](apple/iOS/README.md#build) for iOS or iPadOS 18 or later.
2. In **Memories**, choose **Capture** or **Import**. Start with 20–40
   overlapping photos of a stationary subject. Move around it in a slow
   arc, keep the same lens and zoom, and select the photos in order.
3. Keep the app open while it builds the scene. Tap **Explore while building**
   to see the first pass, or **Pause and save** to continue later.
4. In **Explore in 3D**, tap a surface and drag to orbit it. Use **Walk**
   to move through the scene. Pause to let the view sharpen.

## Share a scene

| Export | Open with |
| --- | --- |
| `.html` | A WebGL 2 browser. The optional photo texture embeds copies of training photos. |
| `.hexview` | The [web viewer](viewer/README.md) or [Android app](android/README.md) |
| `.mp4` | A video player |
| `.ply` | A mesh viewer that supports vertex colors |

Use **Back up memory** to move an editable project to another device.
Backups include photos and are unencrypted.

[iPhone and iPad guide](apple/iOS/README.md) · [Mac CLI](apple/README.md) · [Scene preparation](tools/README.md)

Hexel Edge uses the [Honeycomb-Surfels](https://arxiv.org/abs/2610.37668)
representation by Prakhar Kaushik, Soumava Paul, and Alan Yuille.

[Citation](CITATION.cff) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)
