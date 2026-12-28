# Native tests

Run from the `hexel_edge/` directory on a Mac with Xcode. The archive tests require Metal.

## Capture

```sh
swift build -c release --package-path apple \
  --scratch-path /tmp/hexel-edge-checks --product hexels-tests
CAPTURE_MAC_SDK=$(xcrun --sdk macosx --show-sdk-path)
xcrun swiftc -O -swift-version 6 -sdk "$CAPTURE_MAC_SDK" \
  -module-cache-path /tmp/hexel-edge-module-cache \
  -I /tmp/hexel-edge-checks/release \
  apple/iOS/HexelsEdge/DevicePolicy.swift \
  apple/iOS/HexelsEdge/CapturePixels.swift \
  apple/iOS/HexelsEdge/CaptureBundleRecorder.swift \
  apple/iOS/Tests/CapturePipelineChecks.swift \
  /tmp/hexel-edge-checks/release/HexelsMetal.o \
  -o /tmp/hexel-edge-capture-checks
/tmp/hexel-edge-capture-checks
```

## Device settings

```sh
xcrun swiftc -module-cache-path /tmp/hexel-edge-module-cache \
  apple/iOS/HexelsEdge/DevicePolicy.swift \
  apple/iOS/Tests/DevicePolicyChecks.swift -o /tmp/hexel-edge-policy-checks
/tmp/hexel-edge-policy-checks
```

## Library, video, and backups

```sh
xcrun swiftc -O -swift-version 6 -sdk "$CAPTURE_MAC_SDK" \
  -module-cache-path /tmp/hexel-edge-module-cache \
  apple/iOS/HexelsEdge/MemoryLibrary.swift apple/iOS/Tests/MemoryLibraryChecks.swift \
  -o /tmp/hexel-library-checks
/tmp/hexel-library-checks

xcrun swiftc -O -swift-version 6 -sdk "$CAPTURE_MAC_SDK" \
  -module-cache-path /tmp/hexel-edge-module-cache \
  -I /tmp/hexel-edge-checks/release \
  apple/iOS/HexelsEdge/MemoryMovie.swift apple/iOS/HexelsEdge/ClipSampler.swift \
  apple/iOS/Tests/MovieChecks.swift /tmp/hexel-edge-checks/release/HexelsMetal.o \
  -o /tmp/hexel-movie-checks
/tmp/hexel-movie-checks

xcrun swiftc -O -swift-version 6 -sdk "$CAPTURE_MAC_SDK" \
  -module-cache-path /tmp/hexel-edge-module-cache \
  -I /tmp/hexel-edge-checks/release \
  apple/iOS/HexelsEdge/DevicePolicy.swift apple/iOS/HexelsEdge/MemoryLibrary.swift \
  apple/iOS/HexelsEdge/MemoryArchive.swift apple/iOS/Tests/MemoryArchiveChecks.swift \
  /tmp/hexel-edge-checks/release/HexelsMetal.o \
  -o /tmp/hexel-edge-checks/release/archive-checks
/tmp/hexel-edge-checks/release/archive-checks
```
