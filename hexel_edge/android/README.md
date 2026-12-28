# Hexel Edge for Android

The app requires Android 8 or later and an Android System WebView with
WebGL 2. Tap **Scenes** to open a `.hexview` file in the [viewer](../viewer/README.md).

## Build from two photos (Android 9+)

1. Photograph a still, textured subject. Move a few centimetres to the right
   and take a second photo without turning the phone or changing the zoom.
2. Choose **Scenes → Build from two photos**. Select the left photo first.
3. Use the arrows to switch views or drag to orbit. Choose
   **Scenes → Save stereo scene to Files** to keep a copy.

Stereo estimates relative depth. Plain walls, reflections and surfaces
visible in only one photo can leave gaps. For multi-photo training, use
the [iPhone and iPad app](../apple/iOS/README.md).

The app works offline and reads only the files you select. Each successful
build replaces the previous stereo scene in private app storage. You can
reopen or delete it under **Scenes**.

## Build

From `hexel_edge/android/`, use JDK 17, Gradle 8.9 and Android SDK 35.

```sh
gradle :app:assembleDebug
gradle :app:testReleaseUnitTest :app:lintRelease :app:assembleRelease
```

Install the debug APK from `app/build/outputs/apk/debug/`. The release APK
is unsigned.
