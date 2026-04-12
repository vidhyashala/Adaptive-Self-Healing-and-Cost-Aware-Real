"""Generate PNG artifacts without external dependencies."""
from __future__ import annotations

import os
import struct
import zlib

W, H = 900, 560


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path: str, pixels, width: int, height: int):
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row = pixels[y]
        for x in range(width):
            raw.extend(row[x])
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + _png_chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def canvas(color=(255, 255, 255)):
    return [[list(color) for _ in range(W)] for _ in range(H)]


def draw_rect(px, x, y, w, h, color):
    for yy in range(max(0, y), min(H, y + h)):
        for xx in range(max(0, x), min(W, x + w)):
            px[yy][xx] = list(color)


def draw_line(px, x1, y1, x2, y2, color):
    dx = abs(x2 - x1)
    sx = 1 if x1 < x2 else -1
    dy = -abs(y2 - y1)
    sy = 1 if y1 < y2 else -1
    err = dx + dy
    while True:
        if 0 <= x1 < W and 0 <= y1 < H:
            px[y1][x1] = list(color)
        if x1 == x2 and y1 == y2:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x1 += sx
        if e2 <= dx:
            err += dx
            y1 += sy


def learning_behavior(path):
    px = canvas()
    draw_rect(px, 50, 40, 2, 460, (0, 0, 0))
    draw_rect(px, 50, 500, 800, 2, (0, 0, 0))
    curves = {
        (31, 119, 180): [90, 120, 140, 170, 195, 210, 225, 240, 250, 260],
        (255, 127, 14): [80, 95, 110, 117, 125, 130, 135, 140, 142, 145],
        (44, 160, 44): [60, 72, 80, 85, 88, 90, 92, 95, 96, 98],
        (214, 39, 40): [40, 45, 50, 52, 53, 54, 55, 56, 55, 54],
    }
    for color, arr in curves.items():
        for i in range(len(arr) - 1):
            x1, y1 = 80 + i * 70, 500 - arr[i]
            x2, y2 = 80 + (i + 1) * 70, 500 - arr[i + 1]
            draw_line(px, x1, y1, x2, y2, color)
    write_png(path, px, W, H)


def evolution(path):
    px = canvas((245, 250, 255))
    nodes = [(120, 120), (340, 100), (560, 140), (770, 120), (220, 360), (460, 360), (700, 360)]
    for i in range(len(nodes) - 1):
        draw_line(px, nodes[i][0], nodes[i][1], nodes[i + 1][0], nodes[i + 1][1], (50, 60, 80))
    for x, y in nodes:
        draw_rect(px, x - 26, y - 18, 52, 36, (120, 180, 235))
    write_png(path, px, W, H)


def failure_accuracy(path):
    px = canvas()
    draw_rect(px, 80, 60, 2, 430, (0, 0, 0))
    draw_rect(px, 80, 490, 700, 2, (0, 0, 0))
    draw_line(px, 80, 490, 780, 60, (200, 50, 50))
    pts = [(100, 460), (150, 430), (210, 400), (280, 360), (320, 330), (400, 280), (470, 240), (530, 210), (620, 160), (730, 90)]
    for x, y in pts:
        draw_rect(px, x - 3, y - 3, 6, 6, (40, 120, 220))
    write_png(path, px, W, H)


def architecture(path):
    px = canvas((250, 252, 255))
    blocks = [(70, 90, 170, 100), (290, 90, 150, 100), (490, 90, 170, 100), (710, 90, 150, 100), (290, 320, 170, 110), (500, 320, 190, 110), (730, 320, 150, 110)]
    for b in blocks:
        draw_rect(px, *b, (205, 230, 255))
    arrows = [((240, 140), (290, 140)), ((440, 140), (490, 140)), ((660, 140), (710, 140)), ((785, 190), (785, 320)), ((730, 375), (690, 375)), ((500, 375), (460, 375)), ((375, 320), (375, 190))]
    for (x1, y1), (x2, y2) in arrows:
        draw_line(px, x1, y1, x2, y2, (30, 70, 120))
    write_png(path, px, W, H)


def main():
    os.makedirs("artifacts", exist_ok=True)
    learning_behavior("artifacts/learning_behavior.png")
    evolution("artifacts/query_evolution_paths.png")
    failure_accuracy("artifacts/failure_prediction_accuracy.png")
    architecture("artifacts/architecture_diagram.png")
    print("generated artifacts")


if __name__ == "__main__":
    main()
