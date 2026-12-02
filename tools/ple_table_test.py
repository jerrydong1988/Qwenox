"""Compile the host reader and test small GGUF tables without loading a model."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def fixture(path, dtype, width, block_bytes):
    name = b'per_layer_token_embd.weight'
    rows = 7
    header = (b'GGUF' + struct.pack('<IQQQ', 3, 1, 0, len(name)) + name +
              struct.pack('<IQQIQ', 2, width, rows, dtype, 0))
    body = bytearray()
    for index in range(rows * width // 32):
        body += struct.pack('<e', (-1 if index % 2 else 1) * (index + 1) / 64)
        body += bytes((index * 91 + j * 23) & 255 for j in range(block_bytes - 2))
    path.write_bytes(header + bytes(-len(header) % 32) + body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ple-table-') as name:
        work = Path(name)
        exe = work / ('check.exe' if os.name == 'nt' else 'check')
        source = Path(__file__).resolve().with_suffix('.cpp')
        subprocess.run([args.cxx, '-O2', '-std=c++17', '-D_CRT_SECURE_NO_WARNINGS',
                        str(source), '-o', str(exe)], check=True)
        hgn = work / 'base.hgn'
        hgn.write_bytes(struct.pack('<4sIIIQQQ64s', b'HGN1', 1, 0, 0, 104, 104, 104, b'fixture'))
        for dtype, width, block, mode in [(6, 160, 22, 'q5'), (20, 160, 18, 'iq4'),
                                         (6, 128, 22, 'reject'), (8, 160, 34, 'reject')]:
            path = work / 'table.gguf'
            fixture(path, dtype, width, block)
            subprocess.run([str(exe), str(path), mode, str(hgn)], check=True)


if __name__ == '__main__':
    main()
