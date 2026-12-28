# App icon

Edit [app-icon.svg](../../../assets/app-icon.svg). With Cairo installed, run
these commands from `hexel_edge/` to regenerate the artwork and update the icon.

```sh
python3 -m pip install -r assets/requirements.txt
python3 assets/render_assets.py
cp assets/app-icon.png apple/iOS/HexelsEdge/Assets.xcassets/AppIcon.appiconset/AppIcon.png
```
