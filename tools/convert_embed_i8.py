#!/usr/bin/env python3
"""Convierte `embed.bf16` de un artefacto Aquifer existente a `embed.i8` +
`embed.s8` (int8 simétrico con escala float32 por fila), sin necesitar el
safetensors original.

- Calidad: PPL indistinguible de bf16 (≤0,1%); coseno medio 0,99996.
- Tamaño: ~mitad de `embed.bf16` (ahorra 135 MB en 0.5B, 233 MB en 1.5B,
  311 MB en 3B).
- Los motores actuales prefieren `embed.i8`+`embed.s8` si existen y caen a
  `embed.bf16` para artefactos antiguos.

Uso:
  python3 tools/convert_embed_i8.py --artifact DIR [--keep-bf16]

Escribe tmp y renombra atómico; borra `embed.bf16` solo si no se pasa
`--keep-bf16` y ambos archivos nuevos quedaron con el tamaño esperado.
"""
import argparse
import json
import os
import sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact', required=True)
    ap.add_argument('--keep-bf16', action='store_true',
                    help='conservar embed.bf16 (transición)')
    args = ap.parse_args()
    art = args.artifact
    p_bf = os.path.join(art, 'embed.bf16')
    if not os.path.exists(p_bf):
        sys.exit(f'no existe {p_bf}')
    # H desde model.txt (clave H)
    H = None
    mt = os.path.join(art, 'model.txt')
    if os.path.exists(mt):
        for line in open(mt):
            f = line.split()
            if len(f) == 2 and f[0] == 'H':
                H = int(f[1])
    if not H:
        sys.exit('no se pudo leer H de model.txt')
    sz = os.path.getsize(p_bf)
    if sz % (2 * H):
        sys.exit(f'tamano embed.bf16={sz} no es multiplo de 2*H={2*H}')
    N = sz // (2 * H)
    p_i8 = os.path.join(art, 'embed.i8')
    p_s8 = os.path.join(art, 'embed.s8')
    t_i8, t_s8 = p_i8 + '.tmp', p_s8 + '.tmp'
    emb = np.memmap(p_bf, dtype=np.uint16, mode='r', shape=(N, H))
    raw_u8 = np.uint8
    # embed.bf16 bytes crudos: little-endian uint16
    step = max(1, (4 * 1024 * 1024) // max(1, H * 2))
    with open(t_i8, 'wb') as fq, open(t_s8, 'wb') as fs:
        for r0 in range(0, N, step):
            r1 = min(N, r0 + step)
            x = (np.asarray(emb[r0:r1]).astype(np.uint32) << 16).view(np.float32)
            s = np.maximum(np.abs(x).max(axis=1) / 127.0, 1e-12).astype(np.float32)
            q = np.clip(np.rint(x / s[:, None]), -127, 127).astype(np.int8)
            fq.write(q.tobytes())
            fs.write(s.tobytes())
    assert os.path.getsize(t_i8) == N * H
    assert os.path.getsize(t_s8) == N * 4
    os.replace(t_i8, p_i8)
    os.replace(t_s8, p_s8)
    del emb
    if not args.keep_bf16:
        os.remove(p_bf)
    man = os.path.join(art, 'manifest.json')
    if os.path.exists(man):
        try:
            m = json.load(open(man))
            m['embed_format'] = 'both' if args.keep_bf16 else 'i8'
            with open(man, 'w') as f:
                json.dump(m, f, indent=1)
        except Exception as e:
            print('aviso: no se pudo actualizar manifest.json:', e)
    print(f'{art}: embed.i8={N*H/1e6:.1f} MB  embed.s8={N*4/1e6:.2f} MB  '
          f'bf16={sz/1e6:.1f} MB -> ahorro {(sz - N*H - N*4)/1e6:.1f} MB'
          f'{" (bf16 conservado)" if args.keep_bf16 else ""}')


if __name__ == '__main__':
    main()
