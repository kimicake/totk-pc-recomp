"""Render the four RT05 debug channels from a selected half-resolution sunlight frame."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from rt02_scene import path_in_build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('debug', type=Path, help='rt05-NN-debug.raw in the local capture')
    parser.add_argument('output', type=Path, help='new PNG under the worktree build directory')
    args = parser.parse_args()
    width, height = 800, 448
    if args.debug.stat().st_size != width * height * 4:
        parser.error('expected one 800x448 RGBA8 debug frame')
    channels = Image.frombytes('RGBA', (width, height), args.debug.read_bytes()).split()
    labels = ('Raw visibility', 'History weight', 'Rejected or unavailable history', 'Filtered visibility')
    atlas = Image.new('L', (2 * width, 2 * (height + 24)))
    draw = ImageDraw.Draw(atlas)
    for i, (channel, label) in enumerate(zip(channels, labels)):
        x, y = (i % 2) * width, (i // 2) * (height + 24)
        draw.text((x + 6, y + 4), label, fill=255)
        atlas.paste(channel, (x, y + 24))
    with path_in_build(args.output).open('xb') as out:
        atlas.save(out, format='PNG')


if __name__ == '__main__':
    main()
