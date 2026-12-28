package org.hexels.edge;

import static org.junit.Assert.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Random;
import org.junit.Test;

public final class StereoPairTest {
    private static final int W = 192, H = 128;

    private static int[] texture(int seed) {
        Random random = new Random(seed);
        int[] image = new int[W * H];
        for (int i = 0; i < image.length; i++) image[i] = random.nextInt() | 0xff000000;
        return image;
    }

    // Two separately textured planes at a 3:1 depth ratio. Right camera
    // sees the near surface 15 pixels to the left, the far surface 5.
    private static int[] rightView(int[] left, int vertical) {
        int[] right = texture(73);
        for (int y = 0; y < H; y++) {
            if (y + vertical < 0 || y + vertical >= H) continue;
            int d = y < H / 2 ? 15 : 5;
            System.arraycopy(left, y * W + d, right, (y + vertical) * W, W - d);
        }
        return right;
    }

    @Test public void reconstructsDepthAndColorWithVerticalShift() {
        int[] left = texture(27);
        for (int dy : new int[]{-3, 0, 4}) {
            byte[] model = StereoPair.reconstruct(left, rightView(left, dy), W, H);
            ByteBuffer in = ByteBuffer.wrap(model).order(ByteOrder.LITTLE_ENDIAN);
            assertEquals("HEXVIEW1", new String(model, 0, 8, StandardCharsets.US_ASCII));
            int size = in.getInt(8);
            assertEquals(0, size % 4);
            int rows = (model.length - 12 - size) / 80;
            String json = new String(model, 12, size, StandardCharsets.UTF_8);
            assertTrue(json.contains("\"primitive_count\":" + rows + ","));
            assertTrue(json.contains("," + (63.5f + dy) + "]"));
            int near = 0, far = 0;
            for (int i = 12 + size; i < model.length; i += 80) {
                float d = 1.15f * W / in.getFloat(i + 8);
                int x = Math.round(in.getFloat(i) * d + 95.5f);
                int y = Math.round(in.getFloat(i + 4) * d + 63.5f);
                if (Math.abs(y - H / 2) < 6) continue;
                assertEquals(y < H / 2 ? 15f : 5f, d, 0.25f);
                if (y < H / 2) near++; else far++;
                int expected = left[y * W + x];
                for (int j = 0; j < 3; j++) {
                    assertEquals((expected >>> (16 - j * 8)) & 255, Math.round(in.getFloat(i + 36 + j * 4) * 255));
                }
            }
            assertTrue(near > W * H / 4 && far > W * H / 4);
        }
    }

    @Test public void rejectsReversedDuplicateBlankAndUnrelatedViews() {
        int[] left = texture(27), blank = new int[W * H];
        assertThrows(IllegalArgumentException.class, () -> StereoPair.reconstruct(rightView(left, 0), left, W, H));
        assertThrows(IllegalArgumentException.class, () -> StereoPair.reconstruct(left, left, W, H));
        assertThrows(IllegalArgumentException.class, () -> StereoPair.reconstruct(blank, blank, W, H));
        assertThrows(IllegalArgumentException.class, () -> StereoPair.reconstruct(left, texture(17), W, H));
        assertThrows(IllegalArgumentException.class, () -> StereoPair.reconstruct(left, new int[2], W, H));
    }

    @Test public void rejectsSingleFlatTranslation() {
        int[] left = texture(11), shifted = new int[W * H];
        for (int y = 0; y < H; y++) System.arraycopy(left, y * W + 8, shifted, y * W, W - 8);
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
            () -> StereoPair.reconstruct(left, shifted, W, H));
        assertTrue(error.getMessage().contains("near object"));
    }
}
