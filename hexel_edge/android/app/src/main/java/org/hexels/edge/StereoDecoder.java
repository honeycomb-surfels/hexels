package org.hexels.edge;

import android.annotation.TargetApi;
import android.content.ContentResolver;
import android.graphics.Bitmap;
import android.graphics.ColorSpace;
import android.graphics.ImageDecoder;
import android.net.Uri;
import java.io.IOException;

/** ImageDecoder applies stored orientation and decodes to a bounded sRGB image. */
@TargetApi(28)
final class StereoDecoder {
    private final int width, height;
    private final int[] pixels;

    private StereoDecoder(ContentResolver resolver, Uri uri) throws IOException {
        Bitmap image = ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri), (decoder, info, source) -> {
            int w = info.getSize().getWidth(), h = info.getSize().getHeight();
            if (info.isAnimated() || w < 96 || h < 96 || (long) w * h > 100_000_000) {
                throw new IllegalArgumentException("Use a still photo between 96 pixels per side and 100 megapixels.");
            }
            float scale = Math.min(1f, (float) StereoPair.MAX_EDGE / Math.max(w, h));
            if (Math.round(Math.min(w, h) * scale) < 96) {
                throw new IllegalArgumentException("Choose two standard photos instead of panoramas.");
            }
            decoder.setTargetSize(Math.round(w * scale), Math.round(h * scale));
            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
        });
        try {
            width = image.getWidth();
            height = image.getHeight();
            pixels = new int[width * height];
            image.getPixels(pixels, 0, width, 0, 0, width, height);
        } finally {
            image.recycle();
        }
    }

    static byte[] build(ContentResolver resolver, Uri left, Uri right) throws IOException {
        StereoDecoder first = new StereoDecoder(resolver, left);
        StereoDecoder second = new StereoDecoder(resolver, right);
        if (first.width != second.width || first.height != second.height) {
            throw new IllegalArgumentException("Use two uncropped photos with the same shape and orientation.");
        }
        return StereoPair.reconstruct(first.pixels, second.pixels, first.width, first.height);
    }
}
