# Hexel Edge for iPhone and iPad

## Build

Use an Apple silicon Mac with Xcode and a device running iOS or iPadOS 18
or later. Training requires an Apple7 or newer GPU.

1. Open [HexelsEdge.xcodeproj](HexelsEdge.xcodeproj) in Xcode.
2. Select the **HexelsEdge** target. In **Signing & Capabilities**, choose
   your development team and a unique bundle identifier. To keep your team
   setting local, copy `Config/LocalSigning.example.xcconfig` to
   `Config/LocalSigning.xcconfig` and set `DEVELOPMENT_TEAM` there.
3. Connect your iPhone or iPad, enable Developer Mode, select the device
   as the run destination, and run the **HexelsEdge** scheme.

Xcode fetches [ColmapSparse](https://github.com/lanxinger/colmap-metal)
for camera alignment. For an optional depth preview of the first photo,
run this command from `hexel_edge/` on the Mac before building.

```sh
sh apple/iOS/install-depth-model.sh
```

The script downloads and compiles Depth Anything V2 Small. Without it,
the app estimates depth from pairs of photos.

## Capture or import

In **Memories**, choose **Capture** for a guided scan or **Import** for
8–256 photos or a video up to five minutes long. Move sideways between
shots so nearby objects shift against the background. Keep the subject
still and avoid changing the zoom. If Capture asks you to slow down,
pause briefly and let it retry the shot. In dim light, add light or move
more slowly. If alignment fails, try a shorter sequence with more overlap
and fewer blurred frames.

Keep the app in the foreground. Use **Pause and save** to stop and
**Resume building** to continue. Training also pauses when the device
gets too hot or runs low on memory.

## Explore and refine

- **Orbit** rotates around a surface you tap. **Look** turns in place.
  In **Walk**, drag vertically to move forward or back and horizontally
  to step sideways.
- Pan with two fingers, pinch to zoom, or double-tap to reset.
- **Photo texture** projects nearby training photos onto the Hexels.
  Tap the photo icon to see the learned colors alone.
- **Refine further** continues from the saved fit. **Long refinement**
  sets a target of 10,000 or 30,000 total steps. **Fit view colors**
  adds view-dependent color to an existing fit.

Use **More options → Advanced studio** to open a
[prepared scene](../README.md#prepared-scene-format) or adjust training settings.

## Export and backup

**Make a movie** exports a silent MP4. **Prepare 3D file** saves a
`.hexview` without source photos. **Create surface** builds a colored mesh.
Areas seen from too few angles can have holes.

**Prepare offline web page** saves an interactive HTML file. **Include
photo texture** embeds up to 24 resized photos that anyone with the file
can extract. Choose **Hexels only** to leave them out.

Memories are stored locally and excluded from automatic backups. Before
removing the app, open the memory's menu and choose **Back up memory**.
Save the `.hexmemory` file outside the app. It contains unencrypted
photos that may include location data. Use **Import → Restore backup**
to open a copy.

[Mac CLI](../README.md) · [Native tests](Tests/README.md)
