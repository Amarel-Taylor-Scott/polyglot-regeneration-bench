#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kWidth = 540;
constexpr int kHeight = 960;
constexpr int kFps = 24;
constexpr float kDuration = 4.0f;
constexpr int kNumFrames = 96;
constexpr int kSampleRate = 48000;
constexpr int kAudioChannels = 2;
constexpr int kAudioSamples = static_cast<int>(kDuration * kSampleRate);
constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

struct Vec2 {
    float x, y;
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

inline float dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline float length(Vec2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }

struct Color {
    float r, g, b;
    Color operator+(const Color& o) const { return {r + o.r, g + o.g, b + o.b}; }
    Color operator*(float s) const { return {r * s, g * s, b * s}; }
    Color operator*(const Color& o) const { return {r * o.r, g * o.g, b * o.b}; }
};

inline Color lerpColor(const Color& a, const Color& b, float t) {
    return {lerpf(a.r, b.r, t), lerpf(a.g, b.g, t), lerpf(a.b, b.b, t)};
}

// Deterministic hashes & 2D value noise
inline uint32_t hashU32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float hash21(int x, int y, uint32_t seed = 0U) {
    uint32_t h = hashU32(static_cast<uint32_t>(x) * 374761393U +
                         static_cast<uint32_t>(y) * 668265263U + seed);
    return static_cast<float>(h & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
}

float valueNoise(float x, float y, uint32_t seed = 0U) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    float fx = x - ix;
    float fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash21(ix, iy, seed);
    float b = hash21(ix + 1, iy, seed);
    float c = hash21(ix, iy + 1, seed);
    float d = hash21(ix + 1, iy + 1, seed);
    return lerpf(lerpf(a, b, ux), lerpf(c, d, ux), uy);
}

float fbm(float x, float y, uint32_t seed = 0U) {
    float v = 0.0f;
    float amp = 0.5f;
    for (int i = 0; i < 3; ++i) {
        v += amp * valueNoise(x, y, seed + static_cast<uint32_t>(i * 97));
        x *= 2.03f;
        y *= 2.03f;
        amp *= 0.5f;
    }
    return v;
}

// SDF primitives
float sdCircle(Vec2 p, Vec2 c, float r) {
    return length(p - c) - r;
}

float sdTaperedCapsule(Vec2 p, Vec2 a, Vec2 b, float ra, float rb) {
    Vec2 pa = p - a;
    Vec2 ba = b - a;
    float baba = dot(ba, ba);
    float h = (baba > 1e-6f) ? clampf(dot(pa, ba) / baba, 0.0f, 1.0f) : 0.0f;
    float d = length(pa - ba * h);
    return d - lerpf(ra, rb, h);
}

float sdTriangle(Vec2 p, Vec2 a, Vec2 b, Vec2 c) {
    Vec2 e0 = b - a, e1 = c - b, e2 = a - c;
    Vec2 v0 = p - a, v1 = p - b, v2 = p - c;
    Vec2 pq0 = v0 - e0 * clampf(dot(v0, e0) / dot(e0, e0), 0.0f, 1.0f);
    Vec2 pq1 = v1 - e1 * clampf(dot(v1, e1) / dot(e1, e1), 0.0f, 1.0f);
    Vec2 pq2 = v2 - e2 * clampf(dot(v2, e2) / dot(e2, e2), 0.0f, 1.0f);
    float s = (e0.x * e2.y - e0.y * e2.x >= 0.0f) ? 1.0f : -1.0f;
    float d0 = dot(pq0, pq0), d1 = dot(pq1, pq1), d2 = dot(pq2, pq2);
    float s0 = s * (v0.x * e0.y - v0.y * e0.x);
    float s1 = s * (v1.x * e1.y - v1.y * e1.x);
    float s2 = s * (v2.x * e2.y - v2.y * e2.x);
    float d = std::min({d0, d1, d2});
    float inside = std::min({s0, s1, s2});
    return -std::sqrt(d) * (inside >= 0.0f ? 1.0f : -1.0f);
}

float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return lerpf(b, a, h) - k * h * (1.0f - h);
}

// Scene layout constants
constexpr float kLampX = 365.0f;
constexpr float kLampBulbY = 268.0f;
constexpr float kFoxStopX = 268.0f;

float groundY(float x) {
    float u = smoothstep(0.0f, static_cast<float>(kWidth), x);
    float mound = std::exp(-((x - kLampX) * (x - kLampX)) / (95.0f * 95.0f));
    return 706.0f - 76.0f * u - 8.5f * mound;
}

float groundSlopeAngle(float x) {
    float dy = groundY(x + 1.0f) - groundY(x - 1.0f);
    return std::atan2(dy, 2.0f);
}

float ridgeFarY(float x) {
    return 546.0f - 44.0f * std::sin(x * 0.0062f + 0.45f) - 16.0f * std::sin(x * 0.017f - 0.8f);
}

float ridgeMidY(float x) {
    return 606.0f + 18.0f * std::cos(x * 0.0085f - 0.55f) - 7.0f * std::sin(x * 0.021f);
}

float lampIntensity(float t) {
    if (t < 2.50f) return 0.0f;
    float dt = t - 2.50f;
    float rise = 1.0f - std::exp(-dt * 15.0f);
    float surge = 1.0f + 0.09f * std::exp(-dt * 9.0f) * std::sin(dt * 40.0f);
    float shimmer = 1.0f + 0.014f * std::sin(dt * 7.1f);
    return clampf(rise * surge * shimmer, 0.0f, 1.15f);
}

float foxPosX(float t) {
    // Walks in smoothly from x = -58 at t=0, decelerates from t=1.75 to t=2.25, stops at x=268.
    constexpr float startX = -58.0f;
    constexpr float v0 = (kFoxStopX - startX) / 2.00f; // 163 px/s effective
    if (t <= 1.75f) {
        return startX + v0 * t;
    }
    if (t < 2.25f) {
        float u = (t - 1.75f) / 0.50f;
        float decel = u - 0.5f * u * u; // smooth stop: integral of (1 - u)
        return startX + v0 * 1.75f + v0 * 0.50f * decel;
    }
    return kFoxStopX;
}

struct Snowflake {
    float x0, y0;
    float vx, vy;
    float radius;
    float amp;
    float freq;
    float phase;
    float alpha;
    int layer; // 0=far, 1=mid, 2=near
};

std::vector<Snowflake> buildSnowflakes() {
    std::vector<Snowflake> flakes;
    flakes.reserve(320);
    auto rand01 = [](uint32_t s) {
        return static_cast<float>(hashU32(s) & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
    };
    for (int i = 0; i < 320; ++i) {
        uint32_t s = static_cast<uint32_t>(i * 7919 + 1337);
        int layer = (i < 160) ? 0 : ((i < 280) ? 1 : 2);
        Snowflake f{};
        f.layer = layer;
        f.x0 = rand01(s + 1) * static_cast<float>(kWidth);
        f.y0 = rand01(s + 2) * static_cast<float>(kHeight);
        if (layer == 0) {
            f.radius = lerpf(1.0f, 1.7f, rand01(s + 3));
            f.vy = lerpf(32.0f, 54.0f, rand01(s + 4));
            f.vx = lerpf(10.0f, 18.0f, rand01(s + 5));
            f.amp = lerpf(4.0f, 10.0f, rand01(s + 6));
            f.alpha = lerpf(0.30f, 0.55f, rand01(s + 7));
        } else if (layer == 1) {
            f.radius = lerpf(1.9f, 3.0f, rand01(s + 3));
            f.vy = lerpf(62.0f, 95.0f, rand01(s + 4));
            f.vx = lerpf(16.0f, 28.0f, rand01(s + 5));
            f.amp = lerpf(8.0f, 16.0f, rand01(s + 6));
            f.alpha = lerpf(0.50f, 0.80f, rand01(s + 7));
        } else {
            f.radius = lerpf(3.8f, 6.8f, rand01(s + 3));
            f.vy = lerpf(105.0f, 150.0f, rand01(s + 4));
            f.vx = lerpf(24.0f, 38.0f, rand01(s + 5));
            f.amp = lerpf(10.0f, 20.0f, rand01(s + 6));
            f.alpha = lerpf(0.22f, 0.42f, rand01(s + 7));
        }
        f.freq = lerpf(1.4f, 3.2f, rand01(s + 8));
        f.phase = rand01(s + 9) * 2.0f * kPi;
        flakes.push_back(f);
    }
    return flakes;
}

// Compute lamp illumination color & strength at a world point (px, py)
float computeLampConeLight(float px, float py, float lampI) {
    if (lampI <= 0.0f) return 0.0f;
    float dx = px - kLampX;
    float dy = py - kLampBulbY;
    float d2 = dx * dx + dy * dy;
    float d = std::sqrt(d2);
    float cosA = dy / std::max(d, 1.0f);
    // Wide downward light cone + soft spill around lantern
    float cone = smoothstep(-0.18f, 0.58f, cosA);
    float falloff = 1.0f / (1.0f + d2 / (195.0f * 195.0f));
    float nearGlow = 0.75f * std::exp(-d / 55.0f);
    return lampI * (1.85f * cone * falloff + nearGlow);
}

// Evaluate fox at world pixel (px, py), compositing directly onto base color
Color shadeFoxPixel(Vec2 worldP, const Color& bg, float t, float foxX, float lampI) {
    float baseY = groundY(foxX);
    float slopeAng = groundSlopeAngle(foxX);
    // Transform worldP into fox-local frame (origin at fox paws on ground, +x forward, -y up)
    Vec2 rel = {worldP.x - foxX, worldP.y - baseY};
    float cs = std::cos(-slopeAng);
    float sn = std::sin(-slopeAng);
    Vec2 p = {rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs};

    // Quick reject bounding box
    if (p.x < -75.0f || p.x > 52.0f || p.y < -82.0f || p.y > 12.0f) {
        return bg;
    }

    float walkAmp = smoothstep(2.25f, 1.85f, t);
    float walkPhase = (foxX + 58.0f) * 0.145f;
    float bob = walkAmp * 1.8f * std::abs(std::sin(walkPhase));

    // Head pitch: looks up toward lamp from t=2.12s to t=2.45s, subtle perk at t=2.55s
    float lookUp = smoothstep(2.12f, 2.46f, t);
    float perk = smoothstep(2.50f, 2.62f, t) * (1.0f - smoothstep(2.62f, 3.10f, t));
    float headPitch = lookUp * 0.56f + perk * 0.07f + walkAmp * 0.03f * std::sin(walkPhase);

    // Tail sway
    float tailSway = std::sin(t * 2.4f) * (1.0f - 0.35f * walkAmp) * 2.8f
                   + walkAmp * 2.0f * std::sin(walkPhase);

    // Leg kinematics
    auto legFoot = [&](float baseX, float phaseOff) -> Vec2 {
        float ph = walkPhase + phaseOff;
        float stride = walkAmp * 9.5f * std::sin(ph);
        float lift = walkAmp * 5.2f * std::max(0.0f, -std::cos(ph));
        return {baseX + stride, -lift};
    };

    Vec2 fBackFar = legFoot(-18.0f, kPi);
    Vec2 fBackNear = legFoot(-15.0f, 0.0f);
    Vec2 fFrontFar = legFoot(14.0f, 0.25f);
    Vec2 fFrontNear = legFoot(17.0f, kPi + 0.25f);

    Vec2 hip = {-18.5f, -27.5f + bob};
    Vec2 shoulder = {13.5f, -29.5f + bob};

    // Tail curve points (4 segments)
    Vec2 t0 = {-21.0f, -27.5f + bob};
    Vec2 t1 = {-35.0f, -25.0f + bob + tailSway * 0.35f};
    Vec2 t2 = {-48.0f, -31.5f + bob + tailSway * 0.75f};
    Vec2 t3 = {-57.0f, -43.5f + bob + tailSway};

    // Head-local transform (neck pivot at shoulder + (4, -6))
    Vec2 neck = {17.5f, -35.5f + bob};
    Vec2 hpRel = p - neck;
    float hcs = std::cos(headPitch);
    float hsn = std::sin(headPitch);
    Vec2 hp = {hpRel.x * hcs - hpRel.y * hsn, hpRel.x * hsn + hpRel.y * hcs};

    // SDFs for parts
    float dBackFarLeg = sdTaperedCapsule(p, hip + Vec2{-2.0f, 0.0f}, fBackFar, 4.6f, 2.3f);
    float dFrontFarLeg = sdTaperedCapsule(p, shoulder + Vec2{2.0f, 0.0f}, fFrontFar, 4.2f, 2.1f);
    float dBackNearLeg = sdTaperedCapsule(p, hip, fBackNear, 4.8f, 2.4f);
    float dFrontNearLeg = sdTaperedCapsule(p, shoulder, fFrontNear, 4.4f, 2.2f);

    float dTorso = sdTaperedCapsule(p, hip + Vec2{-1.0f, 0.0f}, shoulder + Vec2{1.5f, 0.0f}, 9.8f, 11.2f);
    float dChest = sdCircle(p, shoulder + Vec2{3.5f, 2.0f}, 8.8f);
    float dNeck = sdTaperedCapsule(p, shoulder + Vec2{1.0f, -1.0f}, neck + Vec2{1.5f, -2.0f}, 8.0f, 6.6f);
    float dBody = smin(smin(dTorso, dChest, 3.0f), dNeck, 2.5f);

    // Tail SDF
    float dt0 = sdTaperedCapsule(p, t0, t1, 5.2f, 7.6f);
    float dt1 = sdTaperedCapsule(p, t1, t2, 7.6f, 8.0f);
    float dt2 = sdTaperedCapsule(p, t2, t3, 8.0f, 2.5f);
    float dTail = std::min({dt0, dt1, dt2});

    // Head SDF (in head-local coords hp)
    float dSkull = sdCircle(hp, {3.5f, -4.5f}, 9.2f);
    float dSnout = sdTaperedCapsule(hp, {4.5f, -2.5f}, {19.5f, -0.8f}, 6.2f, 2.1f);
    float dHead = smin(dSkull, dSnout, 2.0f);

    // Ears
    float dEarFar = sdTriangle(hp, {1.5f, -10.5f}, {7.5f, -10.0f}, {5.0f, -24.5f}) - 0.8f;
    float dEarNear = sdTriangle(hp, {-3.5f, -10.0f}, {4.0f, -10.5f}, {-1.0f, -25.5f}) - 0.9f;
    float dEarNearInner = sdTriangle(hp, {-1.8f, -11.5f}, {2.2f, -11.8f}, {-0.6f, -21.5f}) - 0.4f;

    // Eye & Nose
    float dNose = sdCircle(hp, {20.2f, -1.3f}, 1.85f);
    float dEye = sdCircle(hp, {8.6f, -6.2f}, 1.55f);
    float dCatchlight = sdCircle(hp, {9.1f, -6.7f}, 0.65f);

    // Combined silhouette for anti-aliasing and lighting
    float dFarLegs = std::min(dBackFarLeg, dFrontFarLeg);
    float dNearLegs = std::min(dBackNearLeg, dFrontNearLeg);
    float dAllHead = std::min({dHead, dEarFar, dEarNear});
    float dFox = std::min({dFarLegs, dTail, dBody, dNearLegs, dAllHead});

    if (dFox > 1.5f) return bg;

    // Base twilight colors vs warm lit colors
    float localLamp = computeLampConeLight(worldP.x, worldP.y, lampI);
    float warmMix = clampf(localLamp * 1.15f, 0.0f, 1.0f);

    // Directional rim from lamp (upper-right)
    Vec2 toLamp = {kLampX - worldP.x, kLampBulbY - worldP.y};
    float lenL = std::max(length(toLamp), 1.0f);
    Vec2 lDir = {toLamp.x / lenL, toLamp.y / lenL};

    Color furCool = {0.42f, 0.21f, 0.20f};
    Color furWarm = {0.88f, 0.42f, 0.16f};
    Color furCol = lerpColor(furCool, furWarm, warmMix);

    Color creamCool = {0.56f, 0.60f, 0.70f};
    Color creamWarm = {0.98f, 0.89f, 0.76f};
    Color creamCol = lerpColor(creamCool, creamWarm, warmMix);

    Color darkCool = {0.09f, 0.09f, 0.13f};
    Color darkWarm = {0.17f, 0.11f, 0.10f};
    Color darkCol = lerpColor(darkCool, darkWarm, warmMix);

    // Layer compositing (painter's order with smooth AA)
    Color out = bg;
    auto blendPart = [&](float sdf, const Color& c) {
        float a = smoothstep(0.8f, -0.8f, sdf);
        out = lerpColor(out, c, a);
    };

    // 1. Far legs (shadowed)
    {
        float sock = smoothstep(-7.0f, -12.0f, p.y);
        Color c = lerpColor(darkCol, furCol * 0.68f, sock);
        blendPart(dFarLegs, c);
    }

    // 2. Tail (with white tip)
    {
        float tipDist = length(p - t3);
        float whiteTip = smoothstep(14.5f, 9.5f, tipDist);
        float shade = 0.80f + 0.20f * smoothstep(-3.0f, 5.0f, -(p.y - (-34.0f)));
        Color c = lerpColor(furCol * shade, creamCol, whiteTip);
        // Warm rim on top edge of tail
        if (warmMix > 0.01f) {
            float rim = smoothstep(-2.5f, 0.0f, dTail) * clampf(lDir.y * -0.5f + 0.5f, 0.0f, 1.0f);
            c = c + Color{0.35f, 0.20f, 0.06f} * (rim * warmMix);
        }
        blendPart(dTail, c);
    }

    // 3. Body & Chest ruff
    {
        float bellyMask = smoothstep(-20.0f, -13.0f, p.y) * smoothstep(2.0f, 16.0f, p.x);
        float ruff = smoothstep(11.0f, 22.0f, p.x) * smoothstep(-35.0f, -24.0f, p.y);
        float creamMask = clampf(std::max(bellyMask * 0.7f, ruff), 0.0f, 1.0f);
        float topShade = 0.78f + 0.25f * smoothstep(-18.0f, -38.0f, p.y);
        Color c = lerpColor(furCol * topShade, creamCol, creamMask);
        if (warmMix > 0.01f) {
            float rim = smoothstep(-3.2f, 0.0f, dBody) * smoothstep(-28.0f, -39.0f, p.y);
            c = c + Color{0.40f, 0.22f, 0.07f} * (rim * warmMix);
        }
        blendPart(dBody, c);
    }

    // 4. Near legs
    {
        float sock = smoothstep(-6.5f, -13.5f, p.y);
        Color c = lerpColor(darkCol, furCol * 0.95f, sock);
        blendPart(dNearLegs, c);
    }

    // 5. Far ear
    {
        float earTip = smoothstep(-16.0f, -22.5f, hp.y);
        Color c = lerpColor(furCol * 0.75f, darkCol, earTip);
        blendPart(dEarFar, c);
    }

    // 6. Head & cheek cream & snout
    {
        float cheekCream = smoothstep(-3.0f, 2.5f, hp.y) * smoothstep(-3.0f, 11.0f, hp.x);
        Color c = lerpColor(furCol, creamCol, cheekCream * 0.92f);
        if (warmMix > 0.01f) {
            float rim = smoothstep(-3.0f, 0.0f, dHead) * smoothstep(2.0f, 16.0f, hp.x);
            c = c + Color{0.42f, 0.24f, 0.08f} * (rim * warmMix);
        }
        blendPart(dHead, c);
    }

    // 7. Near ear
    {
        float earTip = smoothstep(-17.0f, -23.5f, hp.y);
        Color c = lerpColor(furCol, darkCol, earTip);
        blendPart(dEarNear, c);
        blendPart(dEarNearInner, lerpColor({0.30f, 0.16f, 0.18f}, {0.72f, 0.44f, 0.36f}, warmMix));
    }

    // 8. Nose & Eye
    blendPart(dNose, darkCol * 0.75f);
    blendPart(dEye, {0.04f, 0.04f, 0.06f});
    {
        float catchStrength = 0.28f + 0.72f * warmMix;
        Color catchCol = lerpColor({0.65f, 0.75f, 0.95f}, {1.0f, 0.94f, 0.72f}, warmMix);
        float ca = smoothstep(0.6f, -0.6f, dCatchlight) * catchStrength;
        out = lerpColor(out, catchCol, ca);
    }

    return out;
}

// Street lamp SDF & shading
Color shadeLampPixel(float px, float py, const Color& bg, float lampI) {
    if (px < kLampX - 36.0f || px > kLampX + 36.0f || py < 214.0f || py > 650.0f) {
        return bg;
    }

    float baseY = groundY(kLampX);
    float dx = px - kLampX;
    float adx = std::abs(dx);

    // Iron post & pedestal
    float dPost = 1e6f;
    if (py >= 294.0f && py <= baseY + 6.0f) {
        float tPost = clampf((py - 294.0f) / (baseY - 294.0f), 0.0f, 1.0f);
        float hw = lerpf(3.4f, 5.4f, tPost);
        // Decorative collars
        if (py > 596.0f) {
            float tb = clampf((py - 596.0f) / (baseY + 6.0f - 596.0f), 0.0f, 1.0f);
            hw = lerpf(7.5f, 15.0f, std::pow(tb, 0.8f));
        } else if (std::abs(py - 595.0f) < 4.5f || std::abs(py - 468.0f) < 3.5f || std::abs(py - 303.0f) < 4.0f) {
            hw += 3.2f;
        }
        dPost = adx - hw;
    }

    // Lantern bezel & cross-bars & roof
    float dCap = 1e6f;
    if (py >= 232.0f && py <= 250.0f) {
        float u = (py - 232.0f) / 18.0f;
        float hw = lerpf(2.0f, 24.5f, std::pow(u, 0.78f));
        dCap = adx - hw;
    } else if (py >= 218.0f && py < 232.0f) {
        float hw = lerpf(0.6f, 2.8f, (py - 218.0f) / 14.0f);
        dCap = adx - hw;
    } else if (py >= 290.0f && py <= 296.0f) {
        float u = (py - 290.0f) / 6.0f;
        float hw = lerpf(13.5f, 8.5f, u);
        dCap = adx - hw;
    }

    // Lantern glass cage & vertical ribs
    float glassTop = 250.0f;
    float glassBot = 290.0f;
    float dGlass = 1e6f;
    float dRibs = 1e6f;
    if (py >= glassTop && py <= glassBot) {
        float u = (py - glassTop) / (glassBot - glassTop);
        float hw = lerpf(20.5f, 12.5f, u);
        dGlass = adx - hw;
        // Side ribs and center rib
        float ribCenter = adx - 1.3f;
        float ribSide = std::abs(adx - hw * 0.94f) - 1.5f;
        dRibs = std::min(ribCenter, ribSide);
    }

    float dIron = std::min({dPost, dCap, dRibs});
    Color out = bg;

    // Glass pane rendering
    if (dGlass < 1.2f) {
        float ga = smoothstep(0.8f, -0.8f, dGlass);
        Color darkGlass = {0.10f, 0.14f, 0.22f};
        // Subtle sky reflection on dark glass
        darkGlass = darkGlass + Color{0.05f, 0.07f, 0.12f} * smoothstep(20.0f, -15.0f, dx);

        float distBulb = std::hypot(dx, py - kLampBulbY);
        float bulbCore = std::exp(-distBulb * distBulb / (11.0f * 11.0f));
        Color litGlass = lerpColor({0.95f, 0.56f, 0.14f}, {1.0f, 0.97f, 0.80f}, bulbCore);
        Color glassCol = lerpColor(darkGlass, litGlass * (0.95f + 0.35f * bulbCore), clampf(lampI, 0.0f, 1.0f));
        out = lerpColor(out, glassCol, ga * (0.78f + 0.22f * clampf(lampI, 0.0f, 1.0f)));
    }

    // Iron silhouette with sky rim on left and warm rim when lit
    if (dIron < 1.2f) {
        float ia = smoothstep(0.8f, -0.8f, dIron);
        Color iron = {0.055f, 0.072f, 0.11f};
        // Cool dusk rim light on left side
        if (dx < 0.0f) {
            iron = iron + Color{0.06f, 0.09f, 0.15f} * smoothstep(-1.0f, -5.0f, dx);
        }
        // Warm glow on undersides near lantern when lit
        if (lampI > 0.0f) {
            float nearLantern = std::exp(-std::abs(py - 285.0f) / 48.0f);
            iron = iron + Color{0.32f, 0.16f, 0.04f} * (nearLantern * lampI);
        }
        out = lerpColor(out, iron, ia);
    }

    return out;
}

// Procedural stereo audio synthesizer
void synthesizeAudio(std::vector<int16_t>& pcmOut) {
    pcmOut.resize(kAudioSamples * kAudioChannels);
    std::vector<float> left(kAudioSamples, 0.0f);
    std::vector<float> right(kAudioSamples, 0.0f);

    // 1. Gentle winter wind (filtered noise with slow stereo drift)
    uint32_t rngL = 1234567U;
    uint32_t rngR = 7654321U;
    auto white = [](uint32_t& s) -> float {
        s = s * 1664525U + 1013904223U;
        return (static_cast<float>(s >> 8) / static_cast<float>(0x00800000U)) * 2.0f - 1.0f;
    };

    float lpL1 = 0.0f, lpL2 = 0.0f;
    float lpR1 = 0.0f, lpR2 = 0.0f;
    for (int i = 0; i < kAudioSamples; ++i) {
        float t = static_cast<float>(i) / kSampleRate;
        float env = smoothstep(0.0f, 0.45f, t) * smoothstep(4.0f, 3.45f, t);
        float gust = 0.72f + 0.28f * std::sin(t * 1.15f + 0.4f);
        float cutoff = 0.012f + 0.008f * std::sin(t * 1.7f);

        float nL = white(rngL);
        float nR = white(rngR);
        lpL1 += cutoff * (nL - lpL1);
        lpL2 += (cutoff * 0.65f) * (lpL1 - lpL2);
        lpR1 += cutoff * (nR - lpR1);
        lpR2 += (cutoff * 0.65f) * (lpR1 - lpR2);

        left[i] += lpL2 * 0.28f * gust * env;
        right[i] += lpR2 * 0.28f * gust * env;
    }

    // 2. Soft snow-crunch footsteps while fox walks (t = 0.25s .. 2.10s)
    const float stepTimes[] = {0.26f, 0.56f, 0.86f, 1.16f, 1.46f, 1.76f, 2.05f};
    uint32_t stepRng = 9876543U;
    for (int sIdx = 0; sIdx < 7; ++sIdx) {
        float st = stepTimes[sIdx];
        float fx = foxPosX(st);
        float pan = clampf(fx / static_cast<float>(kWidth), 0.1f, 0.65f);
        float gainL = std::cos(pan * 0.5f * kPi);
        float gainR = std::sin(pan * 0.5f * kPi);
        int startSample = static_cast<int>(st * kSampleRate);
        int durSamples = static_cast<int>(0.075f * kSampleRate);
        float hpPrev = 0.0f, hpOut = 0.0f;
        float lp = 0.0f;
        for (int j = 0; j < durSamples && startSample + j < kAudioSamples; ++j) {
            float u = static_cast<float>(j) / durSamples;
            float env = std::sin(u * kPi) * std::exp(-u * 3.8f);
            float w = white(stepRng);
            // Crunch band-pass + subtle low thump
            hpOut = 0.82f * (hpOut + w - hpPrev);
            hpPrev = w;
            lp += 0.25f * (hpOut - lp);
            float thump = std::sin(2.0f * kPi * 115.0f * (static_cast<float>(j) / kSampleRate)) * std::exp(-u * 8.0f);
            float sig = (lp * 0.14f + thump * 0.045f) * env;
            left[startSample + j] += sig * gainL;
            right[startSample + j] += sig * gainR;
        }
    }

    // 3. Delicate felt-bell / celesta dusk notes + warm lamp bloom at t=2.50s
    struct Note {
        float time;
        float freq;
        float dur;
        float amp;
        float pan;
    };
    const Note notes[] = {
        {0.18f, 293.66f, 1.4f, 0.11f, 0.38f}, // D4
        {0.85f, 440.00f, 1.4f, 0.10f, 0.56f}, // A4
        {1.52f, 349.23f, 1.3f, 0.09f, 0.44f}, // F4
        {2.08f, 329.63f, 1.0f, 0.08f, 0.52f}, // E4
        // Warm lamp ignition chord at 2.50s (D major warmth lift!)
        {2.50f, 293.66f, 1.5f, 0.14f, 0.50f}, // D4
        {2.51f, 369.99f, 1.5f, 0.13f, 0.62f}, // F#4
        {2.52f, 440.00f, 1.5f, 0.12f, 0.38f}, // A4
        {2.54f, 587.33f, 1.45f, 0.11f, 0.55f}, // D5
        {3.08f, 659.25f, 0.90f, 0.08f, 0.46f}, // E5
    };

    for (const auto& n : notes) {
        int s0 = static_cast<int>(n.time * kSampleRate);
        int sLen = static_cast<int>(n.dur * kSampleRate);
        float gL = std::cos(n.pan * 0.5f * kPi);
        float gR = std::sin(n.pan * 0.5f * kPi);
        for (int j = 0; j < sLen && s0 + j < kAudioSamples; ++j) {
            float lt = static_cast<float>(j) / kSampleRate;
            float fadeOut = smoothstep(kDuration, kDuration - 0.35f, n.time + lt);
            float atk = smoothstep(0.0f, 0.014f, lt);
            float dec = std::exp(-lt * 2.4f);
            float env = atk * dec * fadeOut;
            float s = std::sin(2.0f * kPi * n.freq * lt) * 0.78f
                    + std::sin(2.0f * kPi * (n.freq * 2.0f) * lt) * 0.18f * std::exp(-lt * 5.0f)
                    + std::sin(2.0f * kPi * (n.freq * 3.0f) * lt) * 0.04f * std::exp(-lt * 9.0f);
            float val = s * n.amp * env;
            left[s0 + j] += val * gL;
            right[s0 + j] += val * gR;
        }
    }

    // 4. Subtle warm lamp click + warm filament hum from t=2.50s
    {
        int s0 = static_cast<int>(2.50f * kSampleRate);
        for (int j = 0; s0 + j < kAudioSamples; ++j) {
            float lt = static_cast<float>(j) / kSampleRate;
            float fadeOut = smoothstep(kDuration, kDuration - 0.35f, 2.50f + lt);
            // Soft switch click
            float click = std::sin(2.0f * kPi * 1400.0f * lt) * std::exp(-lt * 260.0f) * 0.06f;
            // Warm gentle 120Hz + 180Hz pad glow
            float humEnv = smoothstep(0.0f, 0.18f, lt) * fadeOut;
            float hum = (std::sin(2.0f * kPi * 146.83f * lt) * 0.045f +
                         std::sin(2.0f * kPi * 220.00f * lt) * 0.025f) * humEnv;
            left[s0 + j] += (click * 0.45f + hum) * 0.9f;
            right[s0 + j] += (click * 0.75f + hum) * 1.0f;
        }
    }

    // Soft-clip safety limiter & convert to s16le
    float peak = 0.0f;
    for (int i = 0; i < kAudioSamples; ++i) {
        peak = std::max(peak, std::max(std::abs(left[i]), std::abs(right[i])));
    }
    float scale = (peak > 0.85f) ? (0.85f / peak) : 1.0f;
    for (int i = 0; i < kAudioSamples; ++i) {
        float l = std::tanh(left[i] * scale);
        float r = std::tanh(right[i] * scale);
        pcmOut[2 * i] = static_cast<int16_t>(clampf(l, -0.95f, 0.95f) * 32767.0f);
        pcmOut[2 * i + 1] = static_cast<int16_t>(clampf(r, -0.95f, 0.95f) * 32767.0f);
    }
}

bool writeAll(int fd, const void* buf, size_t len) {
    const uint8_t* ptr = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::write(fd, ptr + sent, len - sent);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string audioTarget;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--audio" && i + 1 < argc) {
            audioTarget = argv[++i];
        }
    }

    auto tStart = std::chrono::steady_clock::now();

    // Synthesize stereo audio upfront (small: ~768 KB)
    std::vector<int16_t> pcm;
    synthesizeAudio(pcm);

    // Launch background writer for audio FIFO if provided so video + audio stream concurrently
    std::thread audioThread;
    bool audioOk = true;
    if (!audioTarget.empty()) {
        audioThread = std::thread([&]() {
            int afd = ::open(audioTarget.c_str(), O_WRONLY);
            if (afd < 0) {
                audioOk = false;
                return;
            }
            audioOk = writeAll(afd, pcm.data(), pcm.size() * sizeof(int16_t));
            ::close(afd);
        });
    }

    // Precompute per-column ground, slope, and background ridges
    std::vector<float> gY(kWidth), rFar(kWidth), rMid(kWidth);
    for (int x = 0; x < kWidth; ++x) {
        float fx = static_cast<float>(x);
        gY[x] = groundY(fx);
        rFar[x] = ridgeFarY(fx);
        rMid[x] = ridgeMidY(fx);
    }

    // Precompute static star positions
    struct Star { float x, y, r, phase; };
    std::vector<Star> stars;
    for (int i = 0; i < 48; ++i) {
        uint32_t s = static_cast<uint32_t>(i * 4099 + 77);
        float sx = (hashU32(s + 1) % 540);
        float sy = 18.0f + (hashU32(s + 2) % 360);
        float sr = 0.7f + 0.7f * (static_cast<float>(hashU32(s + 3) & 255U) / 255.0f);
        float sp = static_cast<float>(hashU32(s + 4) & 255U) * 0.025f;
        stars.push_back({sx, sy, sr, sp});
    }

    // Distant pine tree silhouettes on mid ridge
    struct Tree { float x, h, w; };
    const Tree trees[] = {
        {42.0f, 44.0f, 16.0f}, {74.0f, 58.0f, 20.0f}, {108.0f, 38.0f, 14.0f},
        {468.0f, 48.0f, 17.0f}, {504.0f, 62.0f, 21.0f}
    };

    const auto flakes = buildSnowflakes();

    std::vector<Color> fb(kWidth * kHeight);
    std::vector<uint8_t> rgbOut(kWidth * kHeight * 3);

    const int hwThreads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));

    for (int frame = 0; frame < kNumFrames; ++frame) {
        float t = static_cast<float>(frame) / static_cast<float>(kFps);
        float lampI = lampIntensity(t);
        float foxX = foxPosX(t);
        float foxGroundY = groundY(foxX);

        // Render rows in parallel across threads
        std::vector<std::thread> workers;
        workers.reserve(hwThreads);
        for (int tid = 0; tid < hwThreads; ++tid) {
            int y0 = (kHeight * tid) / hwThreads;
            int y1 = (kHeight * (tid + 1)) / hwThreads;
            workers.emplace_back([&, y0, y1]() {
                for (int y = y0; y < y1; ++y) {
                    float py = static_cast<float>(y);
                    for (int x = 0; x < kWidth; ++x) {
                        float px = static_cast<float>(x);
                        Color col;

                        if (py < gY[x] - 1.5f) {
                            // Dusk sky gradient
                            float skyT = clampf(py / 640.0f, 0.0f, 1.0f);
                            Color skyTop = {0.045f, 0.075f, 0.165f};
                            Color skyMid = {0.115f, 0.168f, 0.300f};
                            Color skyHoriz = {0.265f, 0.275f, 0.405f};
                            col = (skyT < 0.58f)
                                ? lerpColor(skyTop, skyMid, skyT / 0.58f)
                                : lerpColor(skyMid, skyHoriz, (skyT - 0.58f) / 0.42f);

                            // Subtle warm dusk horizon glow on the left
                            float duskWarm = std::exp(-std::pow((py - 510.0f) / 140.0f, 2.0f)) *
                                             (0.7f + 0.3f * (1.0f - px / kWidth));
                            col = col + Color{0.11f, 0.06f, 0.09f} * duskWarm;

                            // Stars in upper sky
                            if (py < 395.0f) {
                                for (const auto& st : stars) {
                                    if (std::abs(px - st.x) < 2.5f && std::abs(py - st.y) < 2.5f) {
                                        float d = std::hypot(px - st.x, py - st.y);
                                        if (d < st.r + 1.2f) {
                                            float fade = smoothstep(395.0f, 110.0f, py);
                                            float tw = 0.68f + 0.32f * std::sin(t * 2.8f + st.phase);
                                            float a = smoothstep(st.r + 0.8f, 0.0f, d) * fade * tw * 0.65f;
                                            col = col + Color{0.82f, 0.88f, 1.0f} * a;
                                        }
                                    }
                                }
                            }

                            // Far mountain ridge
                            float dFar = py - rFar[x];
                            if (dFar > -1.5f) {
                                float a = smoothstep(-1.5f, 1.5f, dFar);
                                Color ridgeCol = lerpColor({0.10f, 0.15f, 0.27f}, {0.17f, 0.22f, 0.35f},
                                                           clampf((620.0f - py) / 120.0f, 0.0f, 1.0f));
                                col = lerpColor(col, ridgeCol, a);
                            }

                            // Mid snowy ridge + distant pine silhouettes
                            float dMid = py - rMid[x];
                            for (const auto& tr : trees) {
                                if (std::abs(px - tr.x) < tr.w) {
                                    float baseTreeY = rMid[static_cast<int>(clampf(tr.x, 0.0f, kWidth - 1.0f))] + 3.0f;
                                    if (py <= baseTreeY && py >= baseTreeY - tr.h) {
                                        float u = (py - (baseTreeY - tr.h)) / tr.h;
                                        // 3 tiered pine boughs
                                        float tier = std::fmod(u * 3.0f, 1.0f);
                                        float tw = tr.w * (0.28f * u + 0.72f * (0.35f + 0.65f * tier));
                                        float dt = std::abs(px - tr.x) - tw;
                                        float ta = smoothstep(1.0f, -1.0f, dt);
                                        col = lerpColor(col, {0.075f, 0.110f, 0.195f}, ta * 0.92f);
                                    }
                                }
                            }
                            if (dMid > -1.5f) {
                                float a = smoothstep(-1.5f, 1.5f, dMid);
                                Color midCol = {0.20f, 0.27f, 0.42f};
                                col = lerpColor(col, midCol, a);
                            }
                        } else {
                            // Foreground snowy slope
                            float depth = py - gY[x];
                            float n1 = fbm(px * 0.015f, py * 0.025f, 41U);
                            float n2 = valueNoise(px * 0.08f, py * 0.08f, 99U);
                            float crest = smoothstep(28.0f, 0.0f, depth);

                            Color snowBright = {0.50f, 0.60f, 0.78f};
                            Color snowDeep = {0.27f, 0.35f, 0.52f};
                            col = lerpColor(snowDeep, snowBright, 0.55f * crest + 0.45f * n1);
                            col = col + Color{0.03f, 0.04f, 0.06f} * (n2 - 0.5f);

                            // Subtle paw prints behind the walking fox
                            if (px > 5.0f && px < foxX - 10.0f && depth < 9.0f && depth > 1.5f) {
                                float stepMod = std::fmod(px + 200.0f, 28.0f);
                                float pawD = std::hypot((stepMod - 14.0f) * 0.7f, (depth - 4.8f) * 1.6f);
                                float pawPrint = smoothstep(4.2f, 1.8f, pawD);
                                col = col * (1.0f - 0.18f * pawPrint);
                            }

                            // Soft anti-aliased edge against background ridge
                            if (depth < 1.5f) {
                                float edgeA = smoothstep(-1.5f, 1.5f, depth);
                                Color bgRidge = {0.20f, 0.27f, 0.42f};
                                col = lerpColor(bgRidge, col, edgeA);
                            }

                            // Warm lamp pool on snow
                            if (lampI > 0.0f) {
                                float dx = px - kLampX;
                                float dy = (py - gY[x]) * 2.1f; // elliptical ground pool
                                float dxSpot = px - (kLampX - 18.0f); // center pool slightly forward/under cone
                                float r2 = (dxSpot * dxSpot) / (195.0f * 195.0f) + (dy * dy) / (185.0f * 185.0f);
                                float pool = std::exp(-r2 * 1.45f) * lampI;

                                // Fox cast shadow onto snow away from lamp
                                float shadow = 0.0f;
                                if (px <= foxX + 12.0f && px >= foxX - 95.0f && depth < 36.0f) {
                                    float sxCenter = foxX - 24.0f - depth * 0.65f;
                                    float sDist = std::hypot((px - sxCenter) * 0.55f, (depth - 4.0f) * 1.2f);
                                    shadow = smoothstep(22.0f, 6.0f, sDist) * 0.52f;
                                }
                                // Lamp post base shadow
                                float postShadow = smoothstep(14.0f, 2.0f, std::hypot(px - (kLampX + 2.0f), depth - 2.0f)) * 0.35f;
                                pool *= (1.0f - std::max(shadow, postShadow));

                                Color warmLight = {1.00f, 0.72f, 0.32f};
                                Color warmCore = {1.00f, 0.88f, 0.60f};
                                Color poolCol = lerpColor(warmLight, warmCore, smoothstep(0.35f, 1.0f, pool));
                                col = col + poolCol * (pool * 0.68f);
                            } else {
                                // Faint ambient contact shadow under fox even before lamp lights up
                                float sx = foxX - 3.0f;
                                float sDist = std::hypot((px - sx) * 0.5f, (depth - 2.0f) * 1.5f);
                                float ao = smoothstep(15.0f, 4.0f, sDist) * 0.24f;
                                col = col * (1.0f - ao);
                            }
                        }

                        // Atmospheric volumetric lamp cone & lantern halo (in sky + soft over foreground)
                        if (lampI > 0.0f) {
                            float dx = px - kLampX;
                            float dy = py - kLampBulbY;
                            float d = std::hypot(dx, dy);
                            float cosA = dy / std::max(d, 1.0f);
                            float cone = smoothstep(0.18f, 0.76f, cosA);
                            float coneFade = std::exp(-d / 280.0f) * smoothstep(490.0f, 60.0f, d);
                            float halo = 0.75f * std::exp(-d / 34.0f) + 0.22f * std::exp(-d / 110.0f);
                            float beam = lampI * (0.28f * cone * coneFade + 0.42f * halo);
                            // Keep volumetric haze lighter below ground level
                            if (py > gY[x]) beam *= 0.35f;
                            Color beamCol = lerpColor({1.0f, 0.66f, 0.22f}, {1.0f, 0.90f, 0.62f}, std::exp(-d / 48.0f));
                            col = col + beamCol * beam;
                        }

                        // Composite lamp post & lantern
                        col = shadeLampPixel(px, py, col, lampI);

                        // Composite fox
                        col = shadeFoxPixel({px, py}, col, t, foxX, lampI);

                        fb[y * kWidth + x] = col;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        // Render snowflakes across 3 depth layers
        for (const auto& f : flakes) {
            float fy = std::fmod(f.y0 + f.vy * t, static_cast<float>(kHeight + 16)) - 8.0f;
            float fx = std::fmod(f.x0 + f.vx * t + f.amp * std::sin(t * f.freq + f.phase) + kWidth * 4.0f,
                                 static_cast<float>(kWidth));

            float lampGlow = computeLampConeLight(fx, fy, lampI);
            float warm = clampf(lampGlow * 1.4f, 0.0f, 1.0f);
            Color flakeCool = {0.78f, 0.86f, 0.98f};
            Color flakeWarm = {1.00f, 0.91f, 0.66f};
            Color flakeCol = lerpColor(flakeCool, flakeWarm, warm);
            float brightness = 1.0f + 0.55f * warm;

            float rad = f.radius + 1.2f;
            int xMin = std::max(0, static_cast<int>(std::floor(fx - rad)));
            int xMax = std::min(kWidth - 1, static_cast<int>(std::ceil(fx + rad)));
            int yMin = std::max(0, static_cast<int>(std::floor(fy - rad)));
            int yMax = std::min(kHeight - 1, static_cast<int>(std::ceil(fy + rad)));

            for (int py = yMin; py <= yMax; ++py) {
                for (int px = xMin; px <= xMax; ++px) {
                    float d = std::hypot(static_cast<float>(px) - fx, static_cast<float>(py) - fy);
                    float a = (f.layer == 2)
                        ? smoothstep(f.radius, 0.0f, d) * f.alpha
                        : smoothstep(f.radius + 0.7f, f.radius * 0.25f, d) * f.alpha;
                    if (a > 0.001f) {
                        Color& dst = fb[py * kWidth + px];
                        dst = lerpColor(dst, flakeCol * brightness, clampf(a, 0.0f, 1.0f));
                    }
                }
            }
        }

        // Subtle vignette & ACES-like tone mapping to sRGB uint8
        for (int y = 0; y < kHeight; ++y) {
            float vy = (static_cast<float>(y) / kHeight - 0.5f) * 2.0f;
            for (int x = 0; x < kWidth; ++x) {
                float vx = (static_cast<float>(x) / kWidth - 0.5f) * 2.0f;
                float vig = 1.0f - 0.14f * (vx * vx * 0.65f + vy * vy * 0.55f);
                Color c = fb[y * kWidth + x] * vig;

                // Soft filmic shoulder + gamma 2.2 encoding
                auto toByte = [](float v) -> uint8_t {
                    v = std::max(0.0f, v);
                    v = (v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f);
                    v = std::pow(clampf(v, 0.0f, 1.0f), 1.0f / 2.2f);
                    return static_cast<uint8_t>(clampf(v * 255.0f + 0.5f, 0.0f, 255.0f));
                };
                int idx = (y * kWidth + x) * 3;
                rgbOut[idx] = toByte(c.r);
                rgbOut[idx + 1] = toByte(c.g);
                rgbOut[idx + 2] = toByte(c.b);
            }
        }

        if (!writeAll(STDOUT_FILENO, rgbOut.data(), rgbOut.size())) {
            std::fprintf(stderr, "Failed writing video frame %d\n", frame);
            return 1;
        }
    }

    if (audioThread.joinable()) {
        audioThread.join();
    }
    if (!audioOk) {
        std::fprintf(stderr, "Failed writing audio stream\n");
        return 1;
    }

    auto tEnd = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - tStart).count();
    std::fprintf(stderr, "render_ms=%lld\n", static_cast<long long>(ms));
    return 0;
}
