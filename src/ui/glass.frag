// A soap bubble lit in a studio: clear body, thin-film colours, a window and a strip light in its
// skin. The film drawing of the identity (promo/hissatsu/opus56/glass.cjs) for one small bubble.
// All lengths are in points, y down; `d` is in radii. Colours are mixed in linear light.
precision highp float;
in vec2 P;
flat in vec4 shape, motion, tint, strip, cell, reach, part0, part1, part2;
uniform vec2 u_screen;
uniform float u_ppp;
uniform float u_R;
uniform sampler2D u_behind;
out vec4 O;

vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }

vec3 raw(vec2 p) {
    p = clamp(p, reach.xy, reach.zw) * u_ppp;
    vec2 at = vec2(p.x, u_screen.y * u_ppp - p.y) + cell.xy;
    return texture(u_behind, at / vec2(textureSize(u_behind, 0))).rgb;
}

vec3 hear(vec3 T, vec4 part, float i, vec2 d) {
    float a = motion.w * 0.45 + i * 2.094;
    float near = 1.0 - smoothstep(0.1, 1.35, length(d - 0.6 * vec2(cos(a), sin(a))));
    return mix(T, linear(part.rgb), clamp(1.7 * sqrt(part.a) * near, 0.0, 0.92));
}

// A soft light panel, as the skin reflects it in the direction `p`.
float panel(vec2 p, vec2 at, vec2 size, float turn, float soft) {
    vec2 d = p - at;
    float c = cos(turn), s = sin(turn);
    d = abs(vec2(d.x * c + d.y * s, d.y * c - d.x * s));
    vec2 e = 1.0 - smoothstep(size - soft, size + soft, d);
    return e.x * e.y;
}

float bell(float x, float w) { return exp(-x * x / (w * w)); }

// Each voice on Main feeds a luminous arterial spiral band around the perimeter.
vec3 blood_stream(vec4 part, float k, float a, float r, float t, float heat) {
    float s = part.a;
    if (s <= 0.0) return vec3(0.0);
    float phase = a + 3.8 * r - 1.6 * t + k * 2.094 + 0.38 * sin(2.4 * t + k);
    float band = bell(sin(phase * 0.5), 0.085 + 0.28 * s);
    return vec3(0.91, 0.13 + 0.037 * k, 0.145 + 0.043 * k)
        * band * pow(s, 0.36) * smoothstep(0.40, 0.63, r)
        * (1.0 - smoothstep(0.84, 0.98, r)) * min(1.0, heat * 4.0);
}

// A viscous pendant drop of blood with two-octave hemoglobin marbling, dark clots,
// gravity sedimentation, lower refracted crescent and sharp studio clearcoat reflections.
vec3 blood(vec2 D) {
    float stretch = motion.x;
    float t = motion.w, heat = motion.z, seed = shape.w;
    float sx = 1.0 - 0.09 * abs(stretch);
    float up = 1.40 + stretch * (stretch > 0.0 ? 0.77 : 0.52);
    float down = 1.0 + max(0.0, -stretch) * 0.56;
    vec2 q = vec2(D.x / sx, D.y / (D.y < 0.0 ? up : down));
    float neck = clamp(-q.y, 0.0, 1.0);
    float width = 1.0 - 0.70 * pow(neck, 1.85);
    q.x /= width;
    float a = atan(q.y, q.x + 0.00001);
    float r = length(q);
    if (motion.y > 0.0) {
        float slosh = 0.28 * cos(2.0 * a + 5.0 * t) + 0.16 * cos(3.0 * a - 7.0 * t + seed);
        r /= 1.0 + motion.y * slosh;
    }
    r += heat * (0.016 * sin(3.0 * a + 5.1 * t) + 0.010 * cos(5.0 * a - 6.4 * t)) * smoothstep(0.44, 1.0, r);
    float edge = max(0.006, 0.65 * fwidth(r));
    float alpha = 1.0 - smoothstep(1.0 - edge, 1.0 + edge, r);
    if (alpha < 0.001) discard;
    float z = sqrt(max(0.0, 1.0 - r * r));

    // Two warped octaves in lens space; the second follows the folds of the first.
    float drift = seed + 0.52 * t;
    vec2 flow = vec2(D.x, q.y) * vec2(8.5, 10.5) + z * vec2(3.2, -4.3);
    float fold = sin(flow.x + drift + 1.6 * sin(flow.y - 0.6 * drift));
    float fine = sin(2.1 * flow.y + 2.6 * fold + 1.7 * sin(2.0 * flow.x + 0.8 * drift));
    float marble = 0.68 * fold + 0.32 * fine;
    float clot = smoothstep(0.22, 0.82, marble);
    float vein = 1.0 - smoothstep(0.015, 0.23, abs(marble + 0.17));
    float sediment = smoothstep(-0.45, 0.82, q.y + 0.12 * marble);
    float depth = z * width;
    float density = 1.38 + 1.26 * sediment + 0.86 * clot + 0.54 * vein + 0.28 * marble;
    float through = exp(-depth * density);
    vec3 rgb = vec3(0.11, 0.004, 0.021) + vec3(0.88, 0.048, 0.125) * through;
    rgb += vec3(0.44, 0.028, 0.052) * (1.0 - clot) * neck * neck;
    rgb += vec3(0.31, 0.009, 0.037) * z * (1.0 - vein) * smoothstep(0.0, 0.86, -marble);
    rgb *= 1.0 - z * (0.35 * clot + 0.24 * vein);
    if (part0.a + part1.a + part2.a > 0.0 && heat > 0.001) {
        rgb += blood_stream(part0, 0.0, a, r, t, heat)
            + blood_stream(part1, 1.0, a, r, t, heat)
            + blood_stream(part2, 2.0, a, r, t, heat);
    }

    // Refracted lower crescent, fine meniscus, then the dark outer lip.
    float gather = max(0.0, dot(q, vec2(0.55, 0.83)));
    rgb += vec3(0.72, 0.043, 0.049) * bell(r - 0.865, 0.071) * gather * gather;
    rgb *= 1.0 - 0.61 * bell(r - 0.939, 0.026);
    rgb += vec3(0.58, 0.14, 0.11) * bell(r - 0.907, 0.014) * bell(a - 1.09, 0.57);
    rgb = mix(rgb, vec3(0.25, 0.003, 0.042), smoothstep(0.958, 1.0, r));

    // Sharp studio clearcoat reflections tuned for app scale.
    float drop_px = shape.z * u_ppp;
    float aa = min(0.04, 0.48 / drop_px);
    float key = bell(r - 0.795, 0.039 + aa) * bell(a + 2.48, 0.29);
    float strip_hi = bell(r - 0.874, 0.012 + aa) * bell(a + 2.51, 0.47);
    float pin = bell(r - 0.815, 0.052 + aa) * bell(a + 2.28, 0.092);
    float bounce = bell(r - 0.894, 0.014 + aa) * bell(a + 0.66, 0.32);
    rgb = mix(rgb, vec3(1.0, 0.945, 0.907), min(1.0, 1.35 * key + 0.80 * strip_hi + pin + 0.69 * bounce));

    // Softly cap brightness behind the dB readout without flattening the marbling.
    float core = length(D / vec2(0.73, 0.42));
    rgb = mix(min(rgb, vec3(0.32, 0.045, 0.086)), rgb, smoothstep(0.88, 1.24, core));
    return mix(raw(P), clamp(rgb, 0.0, 1.0), alpha);
}

void main() {
    bool is_blood = strip.a > 1.5;
    float is_light = is_blood ? (strip.a - 2.0) : strip.a;
    if (tint.a > 0.5) {
        if (!is_blood && distance(P, shape.xy) > shape.z + 1.0) discard;
        O = vec4(raw(P), 1.0);
        return;
    }
    float r = shape.z, t = motion.w, heat = motion.z, seed = shape.w;
    vec2 D = (P - shape.xy) / r;
    if (is_blood) {
        O = vec4(blood(D), 1.0);
        return;
    }
    float stretch = abs(motion.x);
    vec2 d = D * vec2(1.0 + stretch * 0.5, 1.0 / (1.0 + stretch));
    if (motion.y + heat > 0.0) {
        float a = atan(d.y, d.x);
        d /= 1.0 + motion.y * (0.6 * cos(2.0 * a + t * 15.0) + 0.4 * cos(3.0 * a - t * 19.0 + seed))
            + heat * 0.011 * (cos(5.0 * a + t * 8.0 + seed) + 0.7 * cos(4.0 * a - t * 11.0));
    }
    float q = length(d), cover = clamp(0.5 - (q - 1.0) * r * u_ppp, 0.0, 1.0);
    if (cover <= 0.0) discard;
    // The outermost pixel reflects everything at once and would sparkle.
    q = min(q, 1.0 - 0.6 / (r * u_ppp));
    float q2 = q * q, z = sqrt(1.0 - q2), g = 1.0 - z;
    // The sound ripples the skin.
    vec2 n = d + heat * 0.03 * z * vec2(cos(7.0 * d.x + 3.0 * d.y + t * 9.0 + seed), sin(6.0 * d.y - 4.0 * d.x + t * 8.0 + seed));

    vec3 body = hear(hear(hear(linear(tint.rgb), part0, 0.0, d), part1, 1.0, d), part2, 2.0, d);

    // What is behind, magnified in the middle and pulled in at the edge, each colour a bit more.
    float m = 1.0 / 1.3 + 0.72 * q2 * q2 * q2 * q2;
    vec2 at = shape.xy + (n - d) * r * 0.55;
    vec3 v = vec3(raw(at + D * r * m * (1.0 - 0.07 * q2)).r, raw(at + D * r * m).g, raw(at + D * r * m * (1.0 + 0.07 * q2)).b);
    float gather = max(dot(d, vec2(0.62, 0.78)), 0.0);
    v = linear(v) * pow(max(body, vec3(0.012)), vec3(0.35 * (0.62 + 0.75 * g * g + 0.25 * z)));
    v *= 1.0 - 0.32 * g * g * (1.0 - gather);
    // The middle stays clear for the value, the colour is in the skin.
    v = mix(v, body * (0.52 + 0.55 * z - 0.42 * n.y), mix(0.08, 0.38, pow(q, 2.5)));

    // The film: its thickness drifts, and so do the colours that interfere in it.
    float s1 = sin(d.y * 3.1 + t * 0.9 + seed), s2 = sin(d.x * 2.7 - t * 0.7 + seed * 1.7 + s1 * 1.4);
    float h = 0.40 + 0.17 * d.y + 0.085 * sin(d.x * 2.3 + s2 * 1.5 + t * 0.6) + 0.05 * s2 + 0.03 * sin(6.0 * d.y + 4.0 * s2 + 3.0 * s1);
    vec3 wave = 0.5 - 0.5 * cos(sqrt(1.0 - 0.565 * q2) * h * 16.713 / vec3(0.65, 0.545, 0.45));
    float film = 0.95 * (0.05 + 0.95 * pow(g, 1.25)) * (0.62 + 0.38 * s1 * s2);

    // The studio in the skin: a window with a mullion, a strip light, the floor, the window's echo.
    vec2 p = 2.0 * z * n / (2.0 * z * z + 0.25);
    float soft = 0.03 + 1.2 / (r * u_ppp), sky = 0.55 - 0.7 * z * n.y;
    float window = panel(p, vec2(-0.60, -0.66), vec2(0.25, 0.33), 0.35, soft)
        * (1.0 - 0.8 * panel(p, vec2(-0.60, -0.66), vec2(0.012 + soft * 0.4, 0.6), 0.35, soft * 0.5));
    float strip_ = panel(p, vec2(1.05, -0.12), vec2(0.075, 0.75), 0.22, soft * 1.5);
    float low = panel(p, vec2(0.1, 1.75), vec2(1.1, 0.16), 0.0, 0.22);
    float echo = panel(-p, vec2(-0.72, -0.70), vec2(0.13, 0.19), 0.35, soft * 1.5);
    float fresnel = 0.035 + 0.62 * pow(g, 5.0);
    vec3 tone = 0.45 + 1.1 * wave;
    v = v * (1.0 - fresnel * 0.75 - film * 0.42) + film * wave * 1.15 * (0.75 + 0.4 * sky);
    v += fresnel * sky * 0.64 * tone + (window * 0.84 + strip_ * 0.44) * (0.78 + 0.32 * wave) + (low * 0.16 + echo * 0.30) * tone;
    // The light that entered at the top left gathers at the bottom right.
    v += 0.15 * gather * gather * exp(-(q - 0.80) * (q - 0.80) / 0.020) * (0.35 + 1.5 * body);
    v = mix(v, 0.86 + 0.14 * (1.0 - exp((0.86 - v) / 0.14)), step(0.86, v));
    // On a light strip, light alone would not show where the bubble ends.
    v = mix(v, body * 0.45, is_light * 0.5 * smoothstep(1.0 - 2.2 / r, 1.0, q));
    O = vec4(mix(raw(P), pow(clamp(v, 0.0, 1.0), vec3(1.0 / 2.2)), cover), 1.0);
}
