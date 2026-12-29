#!/bin/sh
# Rebuild responsive previews from the original desktop captures with libwebp.
set -eu
cd "$(dirname "$0")/../site/assets"
mkdir -p preview
for source in dark/*.png; do
    file=$(basename "$source" .png)
    for width in 750 1250; do
        cwebp -quiet -resize "$width" 0 -q 90 -sharp_yuv "$source" -o "preview/$file-$width.webp"
    done
done
