#include <metal_stdlib>

using namespace metal;

// V1, isotropic softness, fixed population. Each primitive is 20 contiguous
// floats: center[3], logScale[2], quaternionWXYZ[4], RGB[3], gradU[3],
// gradV[3], opacityLogit, logSoftness. Host code supplies conservative tile
// lists sorted by center depth and must rebuild them after geometry updates.
constant uint kParameterStride = 20;
constant float kAlphaCutoff = 1.0f / 255.0f;
constant float kAlphaMaximum = 0.99f;
constant float kTransmittanceCutoff = 0.0001f;
constant float kMinimumSoftness = 0.0001f;
constant float kHexSlant = 0.8660254f;

struct SceneUniforms {
    float4 cameraOrigin;
    float4 cameraRight;
    float4 cameraDown;
    float4 cameraForward;
    float4 intrinsics;       // fx, fy, cx, cy, in stored-image pixel coordinates.
    float4 backgroundNear;  // RGB, near camera-z depth.
    uint4 dimensions;       // width, height, tilesX, tileSize.
};

struct AdamUniforms {
    uint parameterCount;
    uint step;
    float beta1;
    float beta2;
    float epsilon;
    float beta1Power;
    float beta2Power;
    float rateMultiplier;
};

struct HexelSample {
    float3 relativeCenter;
    float3 intersection;
    float3 axisU;
    float3 axisV;
    float3 normal;
    float4 unitQuaternion;
    float inverseQuaternionNorm;
    float2 inverseScale;
    float u;
    float v;
    float depth;
    float denominator;
    float distance;
    float2 distanceGradient;
    float opacity;
    float rawSoftness;
    float softness;
    float boundary;
    float rawAlpha;
    float alpha;
    float3 color;
};

inline float stableSigmoid(float value) {
    // Avoid overflowing exp for the opacity/soft boundary extremes.
    if (value >= 0.0f) {
        return 1.0f / (1.0f + exp(-value));
    }
    float exponential = exp(value);
    return exponential / (1.0f + exponential);
}

inline float3 cameraRay(uint2 pixel, constant SceneUniforms &scene) {
    // Integer image coordinates denote pixel centers. d is deliberately not
    // normalized: its ray parameter is camera-z depth, not Euclidean range.
    float x = (float(pixel.x) - scene.intrinsics.z) / scene.intrinsics.x;
    float y = (float(pixel.y) - scene.intrinsics.w) / scene.intrinsics.y;
    return scene.cameraRight.xyz * x + scene.cameraDown.xyz * y
        + scene.cameraForward.xyz;
}

inline void hexDistance(float u, float v,
                        thread float &distance, thread float2 &gradient) {
    float first = kHexSlant * u + 0.5f * v;
    float second = kHexSlant * u - 0.5f * v;
    // Match the CUDA edge tie convention: second slant wins a slant tie;
    // either slant wins a tie against the horizontal edge.
    bool secondWins = abs(second) >= abs(first);
    float slant = secondWins ? second : first;
    if (abs(v) > abs(slant)) {
        distance = abs(v) - 1.0f;
        gradient = float2(0.0f, v >= 0.0f ? 1.0f : -1.0f);
    } else {
        float sign = slant >= 0.0f ? 1.0f : -1.0f;
        distance = abs(slant) - 1.0f;
        gradient = float2(kHexSlant * sign,
                          (secondWins ? -0.5f : 0.5f) * sign);
    }
}

// Per-view geometry is shared by the RGB, median-depth and adjoint passes.
// Five float4 values (80 bytes) per primitive, independent of image size.
struct PreparedHexel {
    float4 centerAndPlane;
    float4 axisUAndInverseScale;
    float4 axisVAndInverseScale;
    float4 normalAndOpacity;
    float2 inverseNormAndSoftness;
    half4 viewColor; // Occupies the remaining eight bytes of the 80-byte row.
};

kernel void prepareHexels(device const float *parameters [[buffer(0)]],
                          constant SceneUniforms &scene [[buffer(3)]],
                          device PreparedHexel *geometry [[buffer(8)]],
                          device const half4 *coefficients [[buffer(10)]],
                          constant uint &useViewColor [[buffer(11)]],
                          uint primitiveID [[thread_position_in_grid]]) {
    device const float *row = parameters + primitiveID * kParameterStride;
    float3 center = float3(row[0], row[1], row[2])
        - scene.cameraOrigin.xyz;
    float4 rawQuaternion = float4(row[5], row[6], row[7], row[8]);
    // Parameter validation rejects zero and nonfinite quaternion norms.
    float inverseNorm = rsqrt(dot(rawQuaternion, rawQuaternion));
    float4 q = rawQuaternion * inverseNorm;
    float w = q.x, x = q.y, y = q.z, z = q.w;
    float3 axisU = float3(1.0f - 2.0f * (y * y + z * z),
                          2.0f * (x * y + w * z), 2.0f * (x * z - w * y));
    float3 axisV = float3(2.0f * (x * y - w * z),
                          1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x));
    float3 normal = float3(2.0f * (x * z + w * y), 2.0f * (y * z - w * x),
                           1.0f - 2.0f * (x * x + y * y));
    half4 correction = 0;
    if (useViewColor && dot(center, center) > 1e-12f) {
        float4 direction = float4(-normalize(center), 1);
        uint start = 3 * primitiveID;
        float3 rgb = float3(dot(direction, float4(coefficients[start])),
                            dot(direction, float4(coefficients[start + 1])),
                            dot(direction, float4(coefficients[start + 2])));
        correction.xyz = half3(clamp(rgb, -0.3f, 0.3f));
    }
    geometry[primitiveID] = {
        float4(center, dot(normal, center)),
        float4(axisU, exp(-row[3])), float4(axisV, exp(-row[4])),
        float4(normal, stableSigmoid(row[18])), float2(inverseNorm, exp(row[19])), correction
    };
}

inline bool evaluateHexel(device const float *parameters, device const PreparedHexel *geometry,
                          uint primitiveID, float3 ray, constant SceneUniforms &scene,
                          thread HexelSample &sample) {
    PreparedHexel plane = geometry[primitiveID];
    sample.normal = plane.normalAndOpacity.xyz;
    sample.denominator = dot(sample.normal, ray);
    if (sample.denominator == 0.0f) {
        return false;
    }
    sample.depth = plane.centerAndPlane.w / sample.denominator;
    if (!isfinite(sample.depth) || sample.depth < scene.backgroundNear.w) {
        return false;
    }
    sample.relativeCenter = plane.centerAndPlane.xyz;
    sample.intersection = sample.depth * ray - sample.relativeCenter;
    sample.axisU = plane.axisUAndInverseScale.xyz;
    sample.axisV = plane.axisVAndInverseScale.xyz;
    sample.inverseScale = float2(plane.axisUAndInverseScale.w, plane.axisVAndInverseScale.w);
    sample.u = dot(sample.intersection, sample.axisU) * sample.inverseScale.x;
    sample.v = dot(sample.intersection, sample.axisV) * sample.inverseScale.y;
    if (!isfinite(sample.u) || !isfinite(sample.v)) {
        return false;
    }
    hexDistance(sample.u, sample.v, sample.distance, sample.distanceGradient);
    sample.opacity = plane.normalAndOpacity.w;
    sample.rawSoftness = plane.inverseNormAndSoftness.y;
    sample.softness = max(sample.rawSoftness, kMinimumSoftness);
    sample.boundary = stableSigmoid(-sample.softness * sample.distance);
    sample.rawAlpha = sample.opacity * sample.boundary;
    sample.alpha = min(sample.rawAlpha, kAlphaMaximum);
    if (sample.alpha < kAlphaCutoff) {
        return false;
    }
    device const float *row = parameters + primitiveID * kParameterStride;
    sample.inverseQuaternionNorm = plane.inverseNormAndSoftness.x;
    sample.unitQuaternion = float4(row[5], row[6], row[7], row[8]) * sample.inverseQuaternionNorm;
    // V1 CUDA rendering leaves the spatial color field unclamped. Clamping a
    // displayed image is a separate operation and must not change this loss.
    sample.color = float3(plane.viewColor.xyz) + float3(row[9], row[10], row[11])
        + sample.u * float3(row[12], row[13], row[14])
        + sample.v * float3(row[15], row[16], row[17]);
    return true;
}

inline uint tileForPixel(uint2 pixel, constant SceneUniforms &scene) {
    return (pixel.y / scene.dimensions.w) * scene.dimensions.z
        + pixel.x / scene.dimensions.w;
}

template <bool returnMedianDepth, bool includeDepth = false>
inline float4 compositeHexels(device const float *parameters, device const PreparedHexel *geometry,
                             device const uint *tilePrimitiveIDs,
                             device const uint *tileOffsets, constant SceneUniforms &scene, uint2 pixel,
                             thread float4 &layers) {
    uint tile = tileForPixel(pixel, scene);
    float3 ray = cameraRay(pixel, scene);
    float3 color = float3(0.0f);
    float medianDepth = 0.0f;
    float transmittance = 1.0f;
    for (uint entry = tileOffsets[tile]; entry < tileOffsets[tile + 1]; ++entry) {
        HexelSample sample;
        if (!evaluateHexel(parameters, geometry, tilePrimitiveIDs[entry], ray, scene, sample)) {
            continue;
        }
        float remaining = transmittance * (1.0f - sample.alpha);
        // Match CUDA: the threshold-crossing primitive is not accumulated.
        if (remaining < kTransmittanceCutoff) {
            break;
        }
        if (includeDepth) {
            // Reproject actual foreground and background layers around the
            // median. A single surface can occupy several opacity quantiles.
            layers = select(layers, float4(sample.depth),
                            float4(transmittance) > float4(0.87f, 0.68f, 0.32f, 0.13f));
        }
        if (returnMedianDepth || includeDepth) {
            // This retains the last accepted plane reached with T > 0.5,
            // including the crossing hit. Coverage is reported separately.
            if (transmittance > 0.5f) {
                medianDepth = sample.depth;
            }
        }
        if (!returnMedianDepth) {
            color += transmittance * sample.alpha * sample.color;
        }
        transmittance = remaining;
    }
    if (returnMedianDepth) {
        return float4(medianDepth, 0.0f, 0.0f, 1.0f - transmittance);
    }
    color += transmittance * scene.backgroundNear.xyz;
    return float4(color, includeDepth ? medianDepth : 1.0f - transmittance);
}

// Reproject Hexel intersections into nearby training cameras. Disagreement
// between source colors weakens the correction at occlusions.
kernel void renderPhotoView(device const float *parameters [[buffer(0)]],
                            device const uint *ids [[buffer(1)]],
                            device const uint *offsets [[buffer(2)]],
                            constant SceneUniforms &scene [[buffer(3)]],
                            device float4 *rendered [[buffer(4)]],
                            device const PreparedHexel *geometry [[buffer(8)]],
                            constant SceneUniforms *sources [[buffer(9)]],
                            array<texture2d<float>,4> photos [[texture(0)]],
                            array<texture2d<float>,4> depthsFromSource [[texture(4)]],
                            uint2 pixel [[thread_position_in_grid]]) {
    if (any(pixel >= scene.dimensions.xy)) return;
    float4 layers = 0;
    float4 result = compositeHexels<false,true>(parameters, geometry, ids, offsets, scene, pixel, layers);
    // Preserve the configured background on rays with no Hexel support.
    if (result.w <= 0) {
        rendered[pixel.y * scene.dimensions.x + pixel.x] = float4(saturate(result.xyz), 1.0f);
        return;
    }
    float3 base = saturate(result.xyz * scene.cameraRight.w);
    float3 direction = cameraRay(pixel, scene);
    float3 ray = result.w * direction;
    float3 bearing = normalize(direction);
    float inverseRange = 1.0f / max(length(ray), scene.backgroundNear.w);
    float2 pixelSize = result.w / scene.intrinsics.xy;
    // The measured layers handle small surface offsets. Probe larger gaps
    // on both sides of the median, including a distant background plane.
    constexpr float depths[] = {1.0f, 0.92f, 1.08f, 0.75f, 1.25f, 0.5f, 1.5f, 2.0f, 8.0f};
    // Gestures sample the median and two neighbors on each side.
    // The same camera ranking and exposure correction apply at rest.
    bool moving = scene.cameraForward.w > 0;
    constexpr float preview[] = {1.0f, 0.97f, 1.03f, 0.84f, 1.19f};
    constexpr uint depthCount = sizeof(depths) / sizeof(float);
    uint count = moving ? sizeof(preview) / sizeof(float) : depthCount + 4;
    // A tight depth distribution supports a sharper projection. Keep
    // the wider filter at occlusions and on auxiliary depth guesses.
    float spread = abs(layers.w - layers.x) / result.w;
    float maxUncertainty = mix(0.25f, 7.0f, smoothstep(0.02f, 0.20f, spread));
    float detail = scene.cameraOrigin.w;
    float proximity = 0.0f;
    float3 correction = 0.0f;
    float support = 0.0f;
    constexpr sampler trilinear(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    constexpr sampler depthSample(coord::normalized, address::clamp_to_edge, filter::nearest);
    for (uint j = 0; j < count; ++j) {
        bool measured = !moving && j >= depthCount;
        float ratio = moving ? preview[j] :
            (measured ? clamp(layers[j - depthCount] / result.w, 0.05f, 20.0f) : depths[j]);
        float3 point = scene.cameraOrigin.xyz + ratio * ray;
        float3 sum = 0.0f;
        float3 mx = 0, my = 0, moments = 0;
        float2 centroid = 0;
        float weight = 0.0f, squaredWeights = 0.0f, second = 0.0f;
        // Let Metal issue the four independent texture reads together.
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            constant SceneUniforms &s = sources[i];
            float3 v = point - s.cameraOrigin.xyz;
            float z = dot(v, s.cameraForward.xyz);
            if (z < s.backgroundNear.w) continue;
            float2 pixelScale = s.intrinsics.xy / z;
            float2 uv = float2(dot(v,s.cameraRight.xyz),dot(v,s.cameraDown.xyz))
                * pixelScale + s.intrinsics.zw;
            if (any(uv < -0.5f) || any(uv >= float2(s.dimensions.xy)-0.5f)) continue;
            // Reprojection is less sensitive to depth error when the source
            // and target rays agree. Keep a baseline penalty for axial motion.
            float baseline = s.cameraOrigin.w * inverseRange / (moving ? 1.0f : ratio);
            // Fast math affects only filtering and blending. Keep camera
            // projection and training arithmetic at full precision.
            float3 delta = bearing - fast::normalize(v);
            float parallax = dot(delta, delta) + mix(0.08f, 0.15f, detail) * baseline * baseline;
            // Project the target pixel into the source. Model 1% relative
            // depth error at measured layers, 3% for auxiliary depths. Bound
            // extra blur below three texels even at high parallax.
            float2 footprint = ratio * pixelSize * pixelScale;
            float area = footprint.x * footprint.y;
            float uncertainty = (j == 0 || measured ? 0.0001f : 0.0009f) * parallax * s.intrinsics.x * s.intrinsics.y;
            float cap = !moving && (measured || j == 0) ? maxUncertainty : 7.0f;
            float lod = 0.5f * fast::log2(max(1.0f, area + min(cap, uncertainty)));
            float2 st = (uv + 0.5f) * (1.0f / float2(s.dimensions.xy));
            float4 rgba = photos[i].sample(trilinear, st, level(lod));
            float3 rgb = min(rgba.w, rgba.xyz * s.cameraRight.w) + (1.0f - rgba.w) * s.backgroundNear.xyz;
            float3 diff = rgb - base;
            // Downweight crops as a projection leaves the photo to avoid a hard
            // color seam. Permit brightness variation between nearby exposures.
            float2 edge = min(uv + 0.5f, float2(s.dimensions.xy) - uv - 0.5f);
            float margin = 0.02f * float(min(s.dimensions.x, s.dimensions.y));
            float fade = mix(1.0f, smoothstep(0.0f, margin, min(edge.x, edge.y)), detail);
            float visibility = 1;
            if (!moving) {
                // Reject projections behind a surface or in front of it.
                // Sparse source rays have unreliable depth, so let color
                // agreement decide there instead of creating hard holes.
                float2 d = depthsFromSource[i].sample(depthSample, st, level(0.0f)).xy;
                float dz = abs(z - d.x) / max(z, d.x);
                float valid = smoothstep(0.4f, 0.95f, d.y);
                visibility = 1 - 0.98f * valid * smoothstep(0.02f, 0.10f, dz);
            }
            // Magnifying an undersampled source provides less evidence.
            float confidence = s.cameraDown.w * visibility * fade;
            float tolerance = moving ? mix(0.12f, 0.4f, detail) : 0.38f;
            float w = confidence * min(1.0f, area) /
                ((0.0001f + parallax) * (1.0f + dot(diff,diff) / tolerance));
            if (j == 0) proximity = max(proximity, confidence / (1.0f + parallax / 0.0025f));
            if (!moving) {
                float2 offset = float2(dot(scene.cameraRight.xyz, delta), dot(scene.cameraDown.xyz, delta));
                centroid += w * offset;
                mx += w * offset.x * rgb;
                my += w * offset.y * rgb;
                moments += w * offset.xxy * offset.xyy;
            }
            weight += w;
            squaredWeights += w * w;
            sum += w * rgb;
            second += w * dot(rgb,rgb);
        }
        if (weight <= 0.0f) continue;
        float3 rgb = sum / weight;
        // The inverse effective sample count is one for a lone projection
        // and at most one half for two or more equally weighted photos.
        // A single dominant view can hide disagreement at an occluding edge.
        float concentration = saturate(squaredWeights / max(weight * weight, 1e-20f));
        float overlap = saturate(2.0f * (1.0f - concentration));
        // Correct the weighted variance at native resolution. Bound the
        // correction where the other cameras barely see the surface.
        float varianceScale = max(0.12f, 1.0f - detail * concentration);
        float deviation = sqrt(max(0.0f, (second / weight - dot(rgb,rgb)) / (3.0f * varianceScale)));
        if (!moving) {
            // Fit a local affine RGB field over ray directions. The intercept
            // is the requested view. Regularize poorly spread rays and bound
            // extrapolation when all training cameras lie on the same side.
            centroid /= weight;
            float3 cov = moments / weight - centroid.xxy * centroid.xyy;
            float3 cx = mx / weight - centroid.x * rgb;
            float3 cy = my / weight - centroid.y * rgb;
            float lambda = max(1e-5f, 0.1f * (cov.x + cov.z) + 0.15f * dot(centroid, centroid));
            cov.xz += lambda;
            float determinant = max(1e-10f, cov.x * cov.z - cov.y * cov.y);
            float2 projection = (cov.zx * centroid - cov.y * centroid.yx) / determinant;
            float3 shift = cx * projection.x + cy * projection.y;
            rgb = saturate(rgb - shift / (1.0f + 3.0f * dot(shift, shift)));
        }
        float cost = deviation + mix(0.3f, 0.2f, detail) * distance(rgb,base) / sqrt(3.0f);
        float penalty = moving ? mix(0.1f, 0.08f, detail) : 0.1f;
        float prior = measured ? 0.0f : penalty * abs(fast::log(ratio));
        // Bound the photometric penalty where no depth aligns every
        // camera. The blend below still falls back to trained color.
        float residual = moving ? cost : cost / (1.0f + 5.0f * cost);
        float scale = moving ? mix(0.08f, 0.075f, detail) : 0.062f;
        float evidence = fast::sqrt(weight) * fast::exp(-(residual + prior) / scale);
        // Preserve fine detail at low parallax. At uncertain depths blend
        // toward the trained appearance instead of copying a single photo.
        evidence *= mix(0.1f, 1.0f, mix(overlap, 1.0f, proximity));
        if (moving && j == 0) evidence *= (2.0f - detail) * (1.0f + proximity);
        if (!moving && !measured) evidence *= 0.3f;
        float blend = mix(0.26f, 0.60f, detail) + mix(0.59f, 0.36f, detail) / (1.0f + cost * cost / 0.0225f);
        blend *= mix(1.0f, 0.3f, smoothstep(0.06f, 0.24f, deviation));
        correction += evidence * (rgb-base) * mix(blend, 0.99f, proximity);
        support += evidence;
    }
    // At rest, each source already passed projection, visibility and
    // ray-angle tests. A rotated camera can still see the same surface.
    // Gestures skip visibility maps and keep the optical-axis guard.
    float trust = moving ? 1.0f - 0.75f * smoothstep(0.04f, 0.31f, scene.cameraDown.w) : 1.0f;
    if (support > 0) base += trust * correction / (support + 0.02f * detail);
    rendered[pixel.y * scene.dimensions.x + pixel.x] = float4(base,1.0f);
}

kernel void renderHexels(device const float *parameters [[buffer(0)]],
                         device const uint *tilePrimitiveIDs [[buffer(1)]],
                         device const uint *tileOffsets [[buffer(2)]],
                         constant SceneUniforms &scene [[buffer(3)]],
                         device float4 *rendered [[buffer(4)]],
                         device const PreparedHexel *geometry [[buffer(8)]],
                         uint2 pixel [[thread_position_in_grid]]) {
    if (pixel.x >= scene.dimensions.x || pixel.y >= scene.dimensions.y) return;
    float4 layers = 0;
    float4 color = compositeHexels<false>(parameters, geometry, tilePrimitiveIDs, tileOffsets, scene, pixel, layers);
    // Training passes leave the spare component at zero. Only the viewer
    // supplies an exposure, and coverage must remain unchanged.
    if (scene.cameraRight.w > 0.0f) color.xyz *= scene.cameraRight.w;
    rendered[pixel.y * scene.dimensions.x + pixel.x] = color;
}

kernel void renderHexelsMedianDepth(device const float *parameters [[buffer(0)]],
                                    device const uint *tilePrimitiveIDs [[buffer(1)]],
                                    device const uint *tileOffsets [[buffer(2)]],
                                    constant SceneUniforms &scene [[buffer(3)]],
                                    device float2 *rendered [[buffer(4)]],
                                    device const PreparedHexel *geometry [[buffer(8)]],
                                    uint2 pixel [[thread_position_in_grid]]) {
    if (pixel.x >= scene.dimensions.x || pixel.y >= scene.dimensions.y) return;
    float4 layers = 0;
    rendered[pixel.y * scene.dimensions.x + pixel.x]
        = compositeHexels<true>(parameters, geometry, tilePrimitiveIDs, tileOffsets, scene, pixel, layers).xw;
}

// Attribute a sparse grid of training residuals to the strongest visible
// contributor, retaining its local coordinates for directional splitting.
kernel void splitContributors(device const float *parameters [[buffer(0)]],
                              device const uint *ids [[buffer(1)]],
                              device const uint *offsets [[buffer(2)]],
                              constant SceneUniforms &scene [[buffer(3)]],
                              device float4 *owners [[buffer(4)]],
                              constant uint &phase [[buffer(7)]],
                              device const PreparedHexel *geometry [[buffer(8)]],
                              uint2 cell [[thread_position_in_grid]]) {
    uint2 pixel = 2 * cell + uint2(phase & 1, phase >> 1);
    if (any(pixel >= scene.dimensions.xy)) return;
    uint tile = tileForPixel(pixel, scene);
    float3 ray = cameraRay(pixel, scene);
    float4 best = float4(0.0f);
    float transmittance = 1.0f;
    for (uint i = offsets[tile]; i < offsets[tile + 1]; ++i) {
        HexelSample sample;
        if (!evaluateHexel(parameters, geometry, ids[i], ray, scene, sample)) continue;
        float remaining = transmittance * (1.0f - sample.alpha);
        if (remaining < kTransmittanceCutoff) break;
        float weight = transmittance * sample.alpha;
        if (weight > best.w) best = float4(float(ids[i]), sample.u, sample.v, weight);
        if (remaining <= best.w) break;
        transmittance = remaining;
    }
    owners[pixel.y * scene.dimensions.x + pixel.x] = best;
}

// Accumulate one observation per visible Hexel and camera. Match the
// reference compositing cutoff, including the skipped threshold-crossing hit.
kernel void collectViewColor(device const float *parameters [[buffer(0)]],
                             device const uint *ids [[buffer(1)]],
                             device const uint *offsets [[buffer(2)]],
                             constant SceneUniforms &scene [[buffer(3)]],
                             device const float4 *image [[buffer(4)]],
                             device const float4 *target [[buffer(5)]],
                             device atomic_float *votes [[buffer(6)]],
                             device const PreparedHexel *geometry [[buffer(8)]],
                             uint2 pixel [[thread_position_in_grid]]) {
    bool active = all(pixel < scene.dimensions.xy);
    pixel = min(pixel, scene.dimensions.xy - 1);
    uint tile = tileForPixel(pixel, scene);
    uint index = pixel.y * scene.dimensions.x + pixel.x;
    float3 residual = clamp(target[index].xyz - image[index].xyz, -0.32f, 0.32f);
    float3 ray = cameraRay(pixel, scene);
    float transmittance = 1;
    for (uint i = offsets[tile]; i < offsets[tile + 1]; ++i) {
        HexelSample sample;
        bool hit = active && evaluateHexel(parameters, geometry, ids[i], ray, scene, sample);
        if (hit && transmittance * (1 - sample.alpha) < kTransmittanceCutoff) {
            active = false;
            hit = false;
        }
        if (!simd_any(hit)) continue;
        float weight = hit ? transmittance * sample.alpha : 0;
        if (hit) transmittance *= 1 - sample.alpha;
        float4 vote = simd_sum(float4(residual, 1) * weight);
        if (simd_is_first()) {
            for (uint c = 0; c < 4; ++c)
                atomic_fetch_add_explicit(votes + 4 * ids[i] + c, vote[c], memory_order_relaxed);
        }
    }
}

inline void storeGradient3(thread float *gradient, uint offset, float3 value) {
    gradient[offset] = value.x;
    gradient[offset + 1] = value.y;
    gradient[offset + 2] = value.z;
}

inline float4 quaternionVJP(thread const HexelSample &sample,
                            float3 gradientU, float3 gradientV,
                            float3 gradientNormal) {
    float w = sample.unitQuaternion.x;
    float x = sample.unitQuaternion.y;
    float y = sample.unitQuaternion.z;
    float z = sample.unitQuaternion.w;
    float4 gradient;
    gradient.x = 2.0f * (z * (gradientU.y - gradientV.x)
        + y * (gradientNormal.x - gradientU.z)
        + x * (gradientV.z - gradientNormal.y));
    gradient.y = 2.0f * (y * (gradientU.y + gradientV.x)
        + z * (gradientU.z + gradientNormal.x)
        - 2.0f * x * (gradientV.y + gradientNormal.z)
        + w * (gradientV.z - gradientNormal.y));
    gradient.z = 2.0f * (x * (gradientU.y + gradientV.x)
        - 2.0f * y * (gradientU.x + gradientNormal.z)
        + z * (gradientV.z + gradientNormal.y)
        + w * (gradientNormal.x - gradientU.z));
    gradient.w = 2.0f * (-2.0f * z * (gradientU.x + gradientV.y)
        + w * (gradientU.y - gradientV.x)
        + x * (gradientU.z + gradientNormal.x)
        + y * (gradientV.z + gradientNormal.y));
    // Chain through q = rawQuaternion / ||rawQuaternion||.
    return sample.inverseQuaternionNorm
        * (gradient - sample.unitQuaternion * dot(sample.unitQuaternion, gradient));
}

kernel void backwardHexels(device const float *parameters [[buffer(0)]],
                           device const uint *tilePrimitiveIDs [[buffer(1)]],
                           device const uint *tileOffsets [[buffer(2)]],
                           constant SceneUniforms &scene [[buffer(3)]],
                           device const float4 *rendered [[buffer(4)]],
                           device const float4 *target [[buffer(5)]],
                           device atomic_float *gradient [[buffer(6)]],
                           constant uint2 &options [[buffer(7)]],
                           device const PreparedHexel *geometry [[buffer(8)]],
                           uint2 cell [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // In sampled mode each 8x8 group still addresses one 16x16 tile. Visit
    // each pixel of a 2x2 cell once in four phases, staggered across cells.
    uint2 pixel = cell;
    if (options.y != 0) {
        uint hash = (cell.x + cell.y * 65537u) * 2654435761u;
        uint phase = (hash >> 30) ^ (options.y - 1);
        pixel = 2 * cell + uint2(phase & 1, phase >> 1);
    }
    // All lanes of a SIMD group
    // therefore replay the same primitive list, including nonuniform edge
    // groups. Invalid pixels still participate in every SIMD reduction.
    bool active = pixel.x < scene.dimensions.x && pixel.y < scene.dimensions.y;
    uint2 safePixel = min(pixel, scene.dimensions.xy - uint2(1));
    uint pixelID = safePixel.y * scene.dimensions.x + safePixel.x;
    float3 finalColor = rendered[pixelID].xyz;
    float normalization = 2.0f
        / (3.0f * float(scene.dimensions.x) * float(scene.dimensions.y));
    float3 lossGradient = options.x != 0
        ? target[pixelID].xyz : normalization * (finalColor - target[pixelID].xyz);
    if (options.y != 0) lossGradient *= 4.0f;
    float3 ray = cameraRay(safePixel, scene);
    // A partial group along an image edge may have fewer than 20 lanes.
    uint lanes = simd_sum(1u);
    float3 prefixColor = float3(0.0f);
    float transmittance = 1.0f;
    uint tile = tileForPixel(safePixel, scene);

    for (uint entry = tileOffsets[tile]; entry < tileOffsets[tile + 1]; ++entry) {
        if (simd_all(!active)) {
            break;
        }
        uint primitiveID = tilePrimitiveIDs[entry];
        uint base = primitiveID * kParameterStride;
        float localGradient[20] = {0.0f};
        HexelSample sample;
        bool hit = active && evaluateHexel(parameters, geometry, primitiveID, ray, scene, sample);
        if (hit && transmittance * (1.0f - sample.alpha) < kTransmittanceCutoff) {
            active = false;
            hit = false;
        }
        // A projected tile may only contain hits in one strip of rows. Elide
        // all 20 reductions for a miss only when the entire SIMD group agrees.
        if (!simd_any(hit)) continue;
        if (hit) {
            float remaining = transmittance * (1.0f - sample.alpha);
            device const float *row = parameters + base;
            float weight = transmittance * sample.alpha;
            float3 nextPrefix = prefixColor + weight * sample.color;
            float3 colorGradient = weight * lossGradient;
            // C_after is obtained from the stored final composite. This expression
            // avoids division by tiny transmittance: 1-alpha is at least 0.01.
            float alphaGradient = dot(lossGradient,
                transmittance * sample.color
                - (finalColor - nextPrefix) / (1.0f - sample.alpha));

            storeGradient3(localGradient, 9, colorGradient);
            storeGradient3(localGradient, 12, sample.u * colorGradient);
            storeGradient3(localGradient, 15, sample.v * colorGradient);

            float distanceGradient = 0.0f;
            float logSoftnessGradient = 0.0f;
            float opacityGradient = 0.0f;
            if (sample.rawAlpha <= kAlphaMaximum) {
                float boundaryFactor = alphaGradient * sample.opacity
                    * sample.boundary * (1.0f - sample.boundary);
                distanceGradient = -sample.softness * boundaryFactor;
                if (sample.rawSoftness > kMinimumSoftness) {
                    logSoftnessGradient = -sample.distance * sample.rawSoftness
                        * boundaryFactor;
                }
                opacityGradient = alphaGradient * sample.boundary
                    * sample.opacity * (1.0f - sample.opacity);
            }
            localGradient[18] = opacityGradient;
            localGradient[19] = logSoftnessGradient;

            float uGradient = dot(colorGradient, float3(row[12], row[13], row[14]))
                + distanceGradient * sample.distanceGradient.x;
            float vGradient = dot(colorGradient, float3(row[15], row[16], row[17]))
                + distanceGradient * sample.distanceGradient.y;
            localGradient[3] = -uGradient * sample.u;
            localGradient[4] = -vGradient * sample.v;

            float3 axisUGradient = uGradient * sample.inverseScale.x * sample.intersection;
            float3 axisVGradient = vGradient * sample.inverseScale.y * sample.intersection;
            float3 intersectionGradient = uGradient * sample.inverseScale.x * sample.axisU
                + vGradient * sample.inverseScale.y * sample.axisV;
            float depthGradient = dot(intersectionGradient, ray);
            float numeratorGradient = depthGradient / sample.denominator;
            float denominatorGradient = -depthGradient * sample.depth / sample.denominator;
            float3 normalGradient = numeratorGradient * sample.relativeCenter
                + denominatorGradient * ray;
            float3 centerGradient = -intersectionGradient
                + numeratorGradient * sample.normal;
            storeGradient3(localGradient, 0, centerGradient);
            float4 rotationGradient = quaternionVJP(sample, axisUGradient,
                                                   axisVGradient, normalGradient);
            for (uint component = 0; component < 4; ++component) {
                localGradient[5 + component] = rotationGradient[component];
            }
            prefixColor = nextPrefix;
            transmittance = remaining;
        }
        // Never put these reductions inside the per-pixel hit branch: every
        // active SIMD lane must enter every reduction with a value (or zero).
        // Write all components in parallel, one per lane. Keep the scalar
        // writer for short groups so edge pixels contribute every component.
        float update = 0.0f;
        #pragma unroll
        for (uint component = 0; component < kParameterStride; ++component) {
            float total = simd_sum(localGradient[component]);
            if (lane == component) update = total;
            if (lanes < kParameterStride && lane == 0 && total != 0.0f) {
                atomic_fetch_add_explicit(gradient + base + component, total,
                                          memory_order_relaxed);
            }
        }
        if (lanes >= kParameterStride && update != 0.0f) {
            atomic_fetch_add_explicit(gradient + base + lane, update, memory_order_relaxed);
        }
    }
}

kernel void adamUpdate(device float *parameters [[buffer(0)]],
                       device const float *gradient [[buffer(1)]],
                       device float *firstMoment [[buffer(2)]],
                       device float *secondMoment [[buffer(3)]],
                       constant AdamUniforms &adam [[buffer(4)]],
                       device const float *learningRates [[buffer(5)]],
                       uint parameterID [[thread_position_in_grid]]) {
    if (parameterID >= adam.parameterCount) {
        return;
    }
    float rate = adam.rateMultiplier * learningRates[parameterID % kParameterStride];
    // A zero learning rate freezes both the parameter and its optimizer state.
    if (rate == 0.0f) {
        return;
    }
    float value = gradient[parameterID];
    float first = adam.beta1 * firstMoment[parameterID] + (1.0f - adam.beta1) * value;
    float second = adam.beta2 * secondMoment[parameterID]
        + (1.0f - adam.beta2) * value * value;
    firstMoment[parameterID] = first;
    secondMoment[parameterID] = second;
    float correctedFirst = first / (1.0f - adam.beta1Power);
    float correctedSecond = second / (1.0f - adam.beta2Power);
    parameters[parameterID] -= rate * correctedFirst
        / (sqrt(correctedSecond) + adam.epsilon);
}

// The paper uses the standard 11-tap, sigma 1.5 Gaussian, with same-size zero padding.
constant float photoGaussian[6] = {0.266011725f, 0.213005538f, 0.109360690f,
    0.036000772f, 0.007598758f, 0.001028380f};

struct PhotoMoments {
    float3 prediction, target, squaredPrediction, squaredTarget, cross;
};

struct PhotoDerivative {
    float4 meanAndSSIM;
    float3 square, cross;
};

kernel void photoMoments(device const float4 *prediction [[buffer(0)]],
                         device const float4 *target [[buffer(1)]],
                         device PhotoMoments *horizontal [[buffer(2)]],
                         constant uint2 &size [[buffer(6)]],
                         uint2 pixel [[thread_position_in_grid]]) {
    PhotoMoments sums = {};
    for (int offset = -5; offset <= 5; ++offset) {
        int x = int(pixel.x) + offset;
        if (x < 0 || x >= int(size.x)) continue;
        uint index = pixel.y * size.x + uint(x);
        float3 a = prediction[index].xyz;
        float3 b = target[index].xyz;
        float weight = photoGaussian[abs(offset)];
        sums.prediction += weight * a;
        sums.target += weight * b;
        sums.squaredPrediction += weight * a * a;
        sums.squaredTarget += weight * b * b;
        sums.cross += weight * a * b;
    }
    horizontal[pixel.y * size.x + pixel.x] = sums;
}

kernel void photoDerivatives(device const PhotoMoments *horizontal [[buffer(2)]],
                             device PhotoDerivative *derivatives [[buffer(3)]],
                             constant uint2 &size [[buffer(6)]],
                             uint2 pixel [[thread_position_in_grid]]) {
    PhotoMoments sums = {};
    for (int offset = -5; offset <= 5; ++offset) {
        int y = int(pixel.y) + offset;
        if (y < 0 || y >= int(size.y)) continue;
        PhotoMoments sample = horizontal[uint(y) * size.x + pixel.x];
        float weight = photoGaussian[abs(offset)];
        sums.prediction += weight * sample.prediction;
        sums.target += weight * sample.target;
        sums.squaredPrediction += weight * sample.squaredPrediction;
        sums.squaredTarget += weight * sample.squaredTarget;
        sums.cross += weight * sample.cross;
    }
    float3 x = sums.prediction;
    float3 y = sums.target;
    float3 luminanceNumerator = 2 * x * y + 0.0001f;
    float3 contrastNumerator = 2 * (sums.cross - x * y) + 0.0009f;
    float3 luminanceDenominator = x * x + y * y + 0.0001f;
    float3 contrastDenominator = sums.squaredPrediction + sums.squaredTarget - x*x - y*y + 0.0009f;
    float3 inverseDenominator = 1 / (luminanceDenominator * contrastDenominator);
    float3 ssim = luminanceNumerator * contrastNumerator * inverseDenominator;
    float3 dLuminance = contrastNumerator * inverseDenominator;
    float3 dContrast = luminanceNumerator * inverseDenominator;
    float3 dSquare = -ssim / contrastDenominator;
    float3 dMean = 2 * (y * (dLuminance - dContrast) + x * (-ssim / luminanceDenominator - dSquare));
    derivatives[pixel.y * size.x + pixel.x] = {float4(dMean, ssim.x + ssim.y + ssim.z), dSquare, 2 * dContrast};
}

kernel void photoHorizontalAdjoint(device const PhotoDerivative *derivatives [[buffer(3)]],
                                   device PhotoDerivative *adjoint [[buffer(4)]],
                                   constant uint2 &size [[buffer(6)]],
                                   uint2 pixel [[thread_position_in_grid]]) {
    PhotoDerivative sum = {};
    for (int offset = -5; offset <= 5; ++offset) {
        int x = int(pixel.x) + offset;
        if (x < 0 || x >= int(size.x)) continue;
        PhotoDerivative sample = derivatives[pixel.y * size.x + uint(x)];
        float weight = photoGaussian[abs(offset)];
        sum.meanAndSSIM.xyz += weight * sample.meanAndSSIM.xyz;
        sum.square += weight * sample.square;
        sum.cross += weight * sample.cross;
    }
    adjoint[pixel.y * size.x + pixel.x] = sum;
}

kernel void photoImageGradient(device const float4 *prediction [[buffer(0)]],
                               device const float4 *target [[buffer(1)]],
                               device const PhotoDerivative *derivatives [[buffer(3)]],
                               device const PhotoDerivative *adjoint [[buffer(4)]],
                               device float4 *gradient [[buffer(5)]],
                               constant uint2 &size [[buffer(6)]],
                               constant uint &smoothLoss [[buffer(7)]],
                               uint2 pixel [[thread_position_in_grid]]) {
    uint index = pixel.y * size.x + pixel.x;
    float3 x = prediction[index].xyz;
    float3 y = target[index].xyz;
    float3 dSSIM = 0;
    for (int offset = -5; offset <= 5; ++offset) {
        int row = int(pixel.y) + offset;
        if (row < 0 || row >= int(size.y)) continue;
        PhotoDerivative sample = adjoint[uint(row) * size.x + pixel.x];
        float weight = photoGaussian[abs(offset)];
        dSSIM += weight * (sample.meanAndSSIM.xyz + 2 * x * sample.square + y * sample.cross);
    }
    float3 residual = x - y;
    // Charbonnier during fine fitting. The published V1 path keeps L1.
    float3 squared = residual * residual + 0.0025f;
    float3 slope = smoothLoss ? residual * rsqrt(squared) : sign(residual);
    float3 error = smoothLoss ? sqrt(squared) - 0.05f : abs(residual);
    float3 dLoss = (0.8f * slope - 0.2f * dSSIM) / (3.0f * float(size.x) * float(size.y));
    float loss = 0.8f * dot(error, float3(1)) + 0.2f * (3 - derivatives[index].meanAndSSIM.w);
    gradient[index] = float4(dLoss, loss);
}
