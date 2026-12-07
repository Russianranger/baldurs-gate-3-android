#!/usr/bin/env python3
"""Generate clean-room original procedural ic_launcher.png icons (dark obsidian + gold D20 emblem)."""
import math, os, struct, zlib

SIZES = {
    "mipmap-mdpi": 48,
    "mipmap-hdpi": 72,
    "mipmap-xhdpi": 96,
    "mipmap-xxhdpi": 144,
    "mipmap-xxxhdpi": 192,
}

def write_png(path, w, h, rgba):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(rgba[y * w * 4:(y + 1) * w * 4])
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)

def dist_seg(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

def render_icon(n):
    rgba = bytearray(n * n * 4)
    cx, cy = n * 0.5, n * 0.5
    rad = n * 0.37
    # Outer hexagon + inner triangle (D20 silhouette)
    outer = [(cx + rad * math.cos(math.radians(60 * k - 90)),
              cy + rad * math.sin(math.radians(60 * k - 90))) for k in range(6)]
    inner = [(cx + rad * 0.58 * math.cos(math.radians(120 * k - 90)),
              cy + rad * 0.58 * math.sin(math.radians(120 * k - 90))) for k in range(3)]
    edges = [(outer[i], outer[(i + 1) % 6]) for i in range(6)]
    edges += [(inner[i], inner[(i + 1) % 3]) for i in range(3)]
    edges += [(inner[0], outer[0]), (inner[0], outer[1]), (inner[0], outer[5]),
              (inner[1], outer[1]), (inner[1], outer[2]), (inner[1], outer[3]),
              (inner[2], outer[3]), (inner[2], outer[4]), (inner[2], outer[5])]
    lw = max(1.4, n * 0.024)
    for y in range(n):
        for x in range(n):
            dx, dy = (x + 0.5 - cx) / (n * 0.5), (y + 0.5 - cy) / (n * 0.5)
            d = math.hypot(dx, dy)
            # Rounded-square obsidian background with crimson radial glow
            rx = max(abs(dx) - 0.72, 0.0)
            ry = max(abs(dy) - 0.72, 0.0)
            rd = math.hypot(rx, ry) - 0.24
            if rd > 0.02:
                continue
            alpha = int(max(0.0, min(1.0, (0.02 - rd) / 0.04)) * 255)
            glow = max(0.0, 1.0 - d * 1.05)
            r = int(18 + 92 * glow * glow)
            g = int(14 + 20 * glow * glow)
            b = int(22 + 24 * glow)

            md = 1e9
            for (x1, y1), (x2, y2) in edges:
                md = min(md, dist_seg(x + 0.5, y + 0.5, x1, y1, x2, y2))
            if md < lw:
                t = max(0.0, min(1.0, (lw - md) / (lw * 0.55)))
                r = int(r * (1 - t) + 232 * t)
                g = int(g * (1 - t) + 194 * t)
                b = int(b * (1 - t) + 114 * t)
            off = (y * n + x) * 4
            rgba[off:off + 4] = bytes((r, g, b, alpha))
    return rgba

if __name__ == "__main__":
    res = os.path.join(os.path.dirname(__file__), "..", "android", "app", "src", "main", "res")
    for folder, sz in SIZES.items():
        write_png(os.path.join(res, folder, "ic_launcher.png"), sz, sz, render_icon(sz))
    print("Generated clean-room ic_launcher.png for all densities.")
