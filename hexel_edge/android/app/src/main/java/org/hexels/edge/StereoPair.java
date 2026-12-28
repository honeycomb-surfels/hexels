package org.hexels.edge;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.concurrent.CancellationException;

/** Rectified stereo for a short, level sideways camera translation. Distances
 * are in baseline units. No metric calibration or camera rotation is inferred. */
final class StereoPair {
    static final int MAX_EDGE = 448;
    private static final int BORDER = 5; // 5x5 census inside a 7x7 support window
    private static final String RETAKE = "Too few matching details. Pick the left photo first, "
        + "then the right. Keep the camera level, use one zoom and try a textured, still subject.";

    private static void checkCancelled() {
        if (Thread.currentThread().isInterrupted()) throw new CancellationException();
    }

    private static int[] luminance(int[] rgb) {
        int[] gray = new int[rgb.length];
        for (int i = 0; i < rgb.length; i++) {
            int c = rgb[i];
            gray[i] = (77 * ((c >> 16) & 255) + 150 * ((c >> 8) & 255) + 29 * (c & 255)) >> 8;
        }
        return gray;
    }

    private static int[] census(int[] gray, int w, int h) {
        int[] code = new int[gray.length];
        for (int y = 2; y < h - 2; y++) for (int x = 2; x < w - 2; x++) {
            int p = y * w + x, bits = 0;
            for (int v = -2; v <= 2; v++) for (int u = -2; u <= 2; u++) {
                bits = (bits << 1) | (gray[p + v * w + u] < gray[p] ? 1 : 0);
            }
            code[p] = bits;
        }
        return code;
    }

    // Allow a small common vertical offset. Vote only with textured patches
    // that have a clear winning match over all other scan lines.
    private static int align(int[] a, int[] b, int w, int h, int limit) {
        int radius = Math.min(12, h / 20);
        int[] votes = new int[2 * radius + 1];
        int anchors = 0;
        for (int y = radius + BORDER; y < h - radius - BORDER; y += 8) {
            checkCancelled();
            for (int x = limit + BORDER; x < w - BORDER; x += 8) {
                int p = y * w + x, best = 200, runner = 200, line = 0;
                if (Integer.bitCount(a[p]) < 4 || Integer.bitCount(a[p]) > 20) continue;
                anchors++;
                for (int j = 0; j < votes.length; j++) {
                    int score = 200, q = p + (j - radius) * w;
                    for (int d = 0; d <= limit; d++, q--) {
                        int cost = Integer.bitCount(a[p] ^ b[q])
                            + Integer.bitCount(a[p - 3] ^ b[q - 3])
                            + Integer.bitCount(a[p + 3] ^ b[q + 3])
                            + Integer.bitCount(a[p - 3 * w] ^ b[q - 3 * w])
                            + Integer.bitCount(a[p + 3 * w] ^ b[q + 3 * w]);
                        score = Math.min(score, cost);
                    }
                    if (score < best) { runner = best; best = score; line = j; }
                    else runner = Math.min(runner, score);
                }
                if (best <= 35 && runner >= best + 3) votes[line]++;
            }
        }
        int best = 0;
        for (int i = 1; i < votes.length; i++) if (votes[i] > votes[best]) best = i;
        if (votes[best] < Math.max(6, anchors / 30)) throw new IllegalArgumentException(RETAKE);
        return best - radius;
    }

    // One byte per candidate. The two directions share the same cost volume.
    private static byte[] costs(int[] left, int[] right, int[] a, int[] b,
                                int w, int h, int dy, int limit) {
        int n = w * h;
        byte[] volume = new byte[n * (limit + 1)];
        Arrays.fill(volume, (byte) 127);
        int[] sum = new int[n];
        for (int d = 0; d <= limit; d++) {
            checkCancelled();
            for (int y = 1; y < h; y++) {
                int row = 0;
                for (int x = 1; x < w; x++) {
                    int p = y * w + x, q = p + dy * w - d;
                    if (x >= d && y + dy >= 0 && y + dy < h) {
                        row += 4 * Integer.bitCount(a[p] ^ b[q])
                            + Math.min(30, Math.abs(left[p] - right[q]));
                    }
                    sum[p] = row + sum[p - w];
                }
            }
            for (int y = BORDER + Math.max(0, -dy); y < h - BORDER - Math.max(0, dy); y++) {
                for (int x = BORDER + d; x < w - BORDER; x++) {
                    int p = y * w + x;
                    int total = sum[p + 3*w + 3] - sum[p + 3*w - 4]
                        - sum[p - 4*w + 3] + sum[p - 4*w - 4];
                    volume[p * (limit + 1) + d] = (byte) ((total + 24) / 49);
                }
            }
        }
        return volume;
    }

    private static int winner(byte[] costs, int start, int stride, int limit) {
        int best = 0, score = 127;
        for (int d = 0; d <= limit; d++) {
            int cost = costs[start + d * stride];
            if (cost < score) { score = cost; best = d; }
        }
        if (best < 2 || best == limit || score > 39) return 0;
        for (int d = 0; d <= limit; d++) {
            if (Math.abs(d - best) > 1 && costs[start + d * stride] < score + 4) return 0;
        }
        return best;
    }

    static byte[] reconstruct(int[] left, int[] right, int w, int h) {
        if (w < 96 || h < 96 || w > MAX_EDGE || h > MAX_EDGE
                || left.length != w * h || right.length != w * h) {
            throw new IllegalArgumentException("Use two matching photos at least 96 pixels on each side.");
        }
        int[] gray = luminance(left), other = luminance(right);
        int[] a = census(gray, w, h), b = census(other, w, h);
        int limit = Math.min(64, w / 6);
        int dy = align(a, b, w, h, limit);
        byte[] volume = costs(gray, other, a, b, w, h, dy, limit);
        float[] disparity = new float[w * h];
        int stride = limit + 1;
        for (int y = BORDER; y < h - BORDER; y++) {
            checkCancelled();
            for (int x = BORDER; x < w - BORDER; x++) {
                int p = y * w + x, d = winner(volume, p * stride, 1, limit);
                if (d == 0) continue;
                // For fixed right x, the left x advances one pixel per disparity.
                int back = winner(volume, (p - d) * stride, stride + 1, Math.min(limit, w - 1 - x + d));
                if (Math.abs(back - d) > 1) continue;
                int k = p * stride + d;
                int low = volume[k - 1], high = volume[k + 1];
                int curvature = low + high - 2 * volume[k];
                disparity[p] = d + (curvature > 0 ? 0.5f * (low - high) / curvature : 0);
            }
        }
        // Remove isolated hits and bridge only small, depth-consistent gaps.
        float[] smooth = new float[w * h], neighbors = new float[9];
        int count = 0, matched = 0, dominant = 0;
        int[] histogram = new int[limit + 1];
        for (int y = BORDER; y < h - BORDER; y++) for (int x = BORDER; x < w - BORDER; x++) {
            int p = y * w + x, n = 0;
            for (int v = -1; v <= 1; v++) for (int u = -1; u <= 1; u++) {
                float d = disparity[p + v * w + u];
                if (d > 0) neighbors[n++] = d;
            }
            if (n < 4) continue;
            Arrays.sort(neighbors, 0, n);
            float median = neighbors[n / 2];
            if (disparity[p] == 0) {
                if (n < 5 || neighbors[n-1] - neighbors[0] > 1) continue;
            } else {
                if (Math.abs(disparity[p] - median) > 1) continue;
                matched++;
                dominant = Math.max(dominant, ++histogram[Math.round(median)]);
            }
            smooth[p] = median;
            count++;
        }
        if (matched < w * h / 4) throw new IllegalArgumentException(RETAKE);
        if (dominant > 0.95f * matched) {
            throw new IllegalArgumentException("Almost everything shifted by the same amount. "
                + "Include a near object and a textured background. Slide right without turning the phone.");
        }
        return export(left, smooth, w, h, dy, count);
    }

    private static String frame(int w, int h, float f, float cx, float cy, int eye) {
        return "{\"width\":" + w + ",\"height\":" + h + ",\"intrinsics\":[" + f + "," + f + "," + cx + "," + cy
            + "],\"camera_to_world\":[1,0,0," + eye + ",0,1,0,0,0,0,1,0,0,0,0,1]}";
    }

    private static byte[] export(int[] left, float[] disparity, int w, int h, int dy, int count) {
        float cx = (w - 1) / 2f, cy = (h - 1) / 2f, f = Math.max(w, h) * 1.15f;
        String header = "{\"version\":1,\"primitive_count\":" + count
            + ",\"background\":[0.067,0.075,0.078],\"frames\":[" + frame(w,h,f,cx,cy,0)
            + "," + frame(w,h,f,cx,cy+dy,1) + "]}";
        byte[] json = header.getBytes(StandardCharsets.UTF_8);
        int size = (json.length + 3) & ~3;
        ByteBuffer out = ByteBuffer.allocate(12 + size + count * 80).order(ByteOrder.LITTLE_ENDIAN);
        out.put("HEXVIEW1".getBytes(StandardCharsets.US_ASCII)).putInt(size).put(json);
        while (out.position() % 4 != 0) out.put((byte) ' ');
        for (int p = 0; p < disparity.length; p++) {
            if (disparity[p] == 0) continue;
            float pixel = 1 / disparity[p], scale = (float) Math.log(0.85f * pixel);
            out.putFloat((p % w - cx) * pixel).putFloat((p / w - cy) * pixel).putFloat(f * pixel);
            out.putFloat(scale).putFloat(scale).putFloat(1).putFloat(0).putFloat(0).putFloat(0);
            for (int shift = 16; shift >= 0; shift -= 8) out.putFloat(((left[p] >> shift) & 255) / 255f);
            for (int i = 0; i < 6; i++) out.putFloat(0);
            out.putFloat(6).putFloat(3);
        }
        return out.array();
    }
}
