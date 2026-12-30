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

// Each voice on Main feeds a narrow stream. Lighter reds transmit more light.
float stream(vec4 part, float i, vec2 flow) {
    float a = motion.w * 0.45 + i * 2.094;
    float width = 1.0 - smoothstep(0.0, 0.60, length(flow - 0.68 * vec2(cos(a), sin(a))));
    return width * sqrt(part.a) * dot(part.rgb, vec3(2.4, 0.6, 0.3));
}

// A pendant drop. At each height the cross-section is a circle, narrower at the neck.
vec3 blood(vec2 D) {
    float down = max(motion.x, 0.0), up = max(-motion.x, 0.0);
    float heat = motion.z, t = motion.w, seed = shape.w;
    float pulse = heat * (0.5 + 0.5 * sin(7.0 * t + seed));
    vec2 d = D;
    if (motion.y + heat > 0.0) {
        float a = atan(d.y, d.x);
        float slosh = 0.36 * cos(2.0 * a + 5.0 * t) + 0.20 * cos(3.0 * a - 7.0 * t + seed);
        float ripple = 0.008 * heat * sin(4.0 * a - 6.0 * t + seed);
        d /= 1.0 + motion.y * slosh + ripple + 0.008 * pulse;
    }
    float height = d.y < 0.0 ? 1.40 + down - 0.45 * up : 1.05 + up;
    float y = d.y / height, neck = clamp(-y, 0.0, 1.0);
    float width = (1.0 - 0.25 * down) * (1.0 - 0.70 * pow(neck, 1.85));
    float depth2 = (1.0 - y * y) * width * width - d.x * d.x;

    // The gradient of squared depth gives both pixel coverage and the normal, even in a slosh.
    vec2 slope = vec2(dFdx(depth2), -dFdy(depth2));
    float edge = depth2 / max(length(slope), 0.00001);
    float cover = smoothstep(-0.65, 0.65, edge);
    if (cover <= 0.0) discard;

    // Fully opaque blood behind the readout needs neither refraction nor lighting.
    float core = dot(d * d, vec2(0.82, 1.85));
    const vec3 venous = vec3(52, 7, 15) / 255.0;
    if (core <= 0.34 && cover == 1.0) return venous;
    float z = sqrt(max(depth2, 0.0));
    float pixels = shape.z * u_ppp;

    // Depth bends the broad folds. Their finer filaments also ripple the clearcoat.
    float drift = heat * sin(0.85 * t + seed);
    float fold = sin(dot(d, vec2(7.5, -4.5)) + 5.2 * z + seed + drift);
    float thread = sin(dot(d, vec2(15.0, 8.0)) - 6.0 * depth2 + 2.1 * fold - drift);
    float vein = 1.0 - smoothstep(0.0, 0.58, abs(fold + 0.67 * thread));
    vec3 n = normalize(vec3(-0.5 * pixels * slope + 0.018 * vec2(thread, fold), z));

    // Twist the three streams on Main. Track colours vary the density and warmth of the red.
    vec3 dye = tint.rgb;
    float absorption = 5.7 + 0.45 * dye.b - 1.9 * dye.r;
    if (part0.a + part1.a + part2.a > 0.0) {
        float turn = 6.0 * z + 0.25 * sin(2.0 * t + 5.0 * y + seed);
        vec2 flow = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * d;
        float streams = stream(part0, 0.0, flow) + stream(part1, 1.0, flow) + stream(part2, 2.0, flow);
        absorption = max(2.8, absorption - streams);
    }

    // Clots settle in the belly, while the thin stem and plasma veins transmit more red.
    float sediment = smoothstep(0.10, 0.88, d.y);
    float thickness = z * smoothstep(0.0, 0.65, z);
    float through = exp(-thickness * (absorption + 1.6 * sediment + 1.4 * fold - 1.4 * neck));
    vec3 arterial = vec3(0.54, 0.003, 0.017) + vec3(0.39, 0.007, 0.030) * dye;
    vec3 v = linear(vec3(17, 1, 4) / 255.0) + arterial * through;
    v += vec3(1.0, 0.024, 0.055) * (vein * (0.49 + 0.19 * pulse) + 0.44 * neck * neck);
    v += linear(raw(P - n.xy * shape.z * 0.21)) * vec3(0.42, 0.045, 0.06) * through;

    // Light entering the upper left pools on the far side of the meniscus.
    float gather = max(dot(n.xy, vec2(0.60, 0.80)), 0.0);
    float pool = exp(-48.0 * (z - 0.48) * (z - 0.48));
    v += vec3(0.62, 0.018, 0.034) * gather * gather * pool;

    // A hard studio strip on the cheek, a neck pin light and a reflection opposite the key.
    float soft = 0.008 + 0.78 / pixels;
    float spot = smoothstep(0.10, 0.42, -n.y) * (1.0 - smoothstep(0.40, 0.72, neck));
    spot *= smoothstep(0.24, 0.6, -n.x);
    float band = abs(n.z - 0.57);
    float arc = (1.0 - smoothstep(0.018, 0.018 + soft, band)) * spot;
    float pin = 1.0 - smoothstep(0.012, 0.032 + soft, length(vec2(d.x + 0.074, d.y + 0.85 * height)));
    v += vec3(0.12, 0.022, 0.029) * spot * exp(-44.0 * band * band);

    // Keep the black lip and the red line just inside it distinct at small fader sizes.
    float inset = edge / max(1.0, 0.055 * pixels);
    float rim = 1.0 - smoothstep(0.06, 0.75, abs(inset - 1.28));
    float glint = rim * smoothstep(0.75, 0.92, gather);
    v += vec3(0.68, 0.009, 0.028) * rim;
    v += vec3(1.0, 0.92, 0.86) * (1.25 * arc + pin + 0.62 * glint);
    v = mix(linear(vec3(20, 1, 4) / 255.0), v, smoothstep(0.18, 1.05, inset));

    v = mix(linear(venous), v, smoothstep(0.34, 0.73, core));
    return mix(raw(P), pow(clamp(v, 0.0, 1.0), vec3(1.0 / 2.2)), cover);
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
