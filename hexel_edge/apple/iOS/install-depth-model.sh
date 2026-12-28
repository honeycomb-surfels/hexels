#!/bin/sh
# Prepare the optional model on the development Mac before building the app.
set -eu
cd "$(dirname "$0")"
model=DepthAnythingV2SmallF16
url="https://ml-assets.apple.com/coreml/models/Image/DepthEstimation/DepthAnything/$model.mlpackage.zip"
digest=8e875979ec82fa46f292468a7567a520b2aa07c41008c32141f3396da05a4067
if [ -e "DepthModels/$model.mlmodelc" ]; then
    echo "Depth model is already installed."
    exit 0
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl --proto '=https' --proto-redir '=https' -fLSs "$url" -o "$work/model.zip"
(cd "$work" && printf '%s  model.zip\n' "$digest" | shasum -a 256 --check)
unzip -q "$work/model.zip" "$model.mlpackage/*" -d "$work"
xcrun coremlcompiler compile "$work/$model.mlpackage" "$work"
mv "$work/$model.mlmodelc" DepthModels/
