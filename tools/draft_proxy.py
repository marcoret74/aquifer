#!/usr/bin/env python3
"""draft_proxy.py — Proxy de protocolo para decoding especulativo en Aquifer.

Expone ante `tools/chat.py` el mismo protocolo interactivo que
`generate_aquifer` (READY / RESET / PREWARM / CONFIG / PROMPT -> TOKEN... DONE
/ QUIT), pero por dentro lanza DOS procesos del motor:

  - target : modelo grande (ej. qwen7b_affine)
  - draft  : modelo chico (ej. qwen05_affine)

En greedy, cada turno usa el protocolo BEGIN/NEXT/DRAFT/VERIFY/COMMIT/SYNC:
el draft propone k tokens, el target los verifica en UNA pasada M=k y se
acepta el prefijo correcto. La salida greedy es idéntica a target solo.
Con temperatura > 0 o repetition_penalty > 1 se cae al PROMPT normal del
target (sin draft).

Uso (normalmente lo invoca chat.py con --draft qwen05):
  python3 tools/draft_proxy.py TARGET_ART --draft DRAFT_ART --bin BIN \
      --ctx 2048 --threads 0 --eos 151643,151645 --mem-policy auto \
      --prefill-batch 8 --k 4
"""
import argparse
import ctypes
import os
import select
import signal
import subprocess
import sys
import time

EOS_DEFAULT = "151643,151645"


def _die_with_parent():
    """Linux: los hijos mueren si el proxy muere (evita procesos huérfanos)."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass


class Engine:
    def __init__(self, binary, artifact, a):
        cmd = [binary, artifact, "--interactive",
               "--ctx", str(a.ctx), "--threads", str(a.threads),
               "--eos", a.eos, "--mem-policy", a.mem_policy,
               "--prefill-batch", str(a.prefill_batch),
               "--spec", "0",
               "--temperature", "0", "--repeat-penalty", "1.0",
               "--n", str(a.n)]
        self.p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
            preexec_fn=_die_with_parent)
        self.name = artifact
        # Esperar READY (el motor imprime banners antes)
        for line in self.p.stdout:
            if line.strip() == "READY":
                return
        raise RuntimeError("motor no llegó a READY: " + artifact)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().strip()

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=3)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass

    def kill(self):
        try:
            self.p.kill()
        except Exception:
            pass


def out(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--draft", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--eos", default=EOS_DEFAULT)
    ap.add_argument("--mem-policy", default="auto")
    ap.add_argument("--prefill-batch", type=int, default=8)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--k", type=int, default=4, help="tokens draft por ronda (máximo)")
    ap.add_argument("--no-adaptive", dest="adaptive", action="store_false", default=True,
                    help="desactivar k adaptativo (usar siempre --k)")
    a = ap.parse_args()
    eos = {int(x) for x in a.eos.split(",") if x.strip()}
    k = max(1, min(8, a.k))

    tgt = drf = None
    try:
        tgt = Engine(a.bin, a.target, a)
        drf = Engine(a.bin, a.draft, a)
    except Exception as e:
        print("draft_proxy:", e, file=sys.stderr)
        for e_ in (tgt, drf):
            if e_:
                e_.kill()
        return 1

    ngen = a.n
    greedy = True
    stats = [0, 0, 0]
    quitting = False
    draft_cooldown = 0   # turnos sin draft tras una aceptación mala

    def _term(signum, frame):
        raise SystemExit(0)
    try:
        signal.signal(signal.SIGTERM, _term)
        signal.signal(signal.SIGINT, _term)
    except Exception:
        pass

    def poll_control():
        """Lee comandos de control (STOP/QUIT) mientras se genera."""
        nonlocal quitting
        try:
            r, _, _ = select.select([sys.stdin], [], [], 0)
        except Exception:
            return False
        if not r:
            return False
        line = sys.stdin.readline()
        if not line:
            return True
        s = line.strip()
        if s in ("STOP", "QUIT", "EXIT"):
            if s in ("QUIT", "EXIT"):
                quitting = True
            return True
        return False

    def emit(tok):
        out(f"TOKEN {tok}")

    try:
        out("READY")
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            cmd = parts[0]
            if cmd in ("QUIT", "EXIT"):
                break
            if cmd == "RESET":
                tgt.send("RESET"); drf.send("RESET")
                out("RESET_OK")
                continue
            if cmd == "PREWARM":
                ids = parts[1] if len(parts) > 1 else ""
                if ids:
                    tgt.send("PREWARM " + ids)
                    drf.send("PREWARM " + ids)
                out("PREWARMED")
                continue
            if cmd == "CONFIG":
                # CONFIG n temp topk topp seed rp rln
                if len(parts) >= 8:
                    try:
                        ngen = max(1, int(parts[1]))
                        temp = float(parts[2])
                        rp = float(parts[6])
                        greedy = (temp <= 0.0 and rp <= 1.0)
                    except ValueError:
                        greedy = False
                r1 = tgt.send(line)
                drf.send(line)
                if r1 == "CONFIG_OK":
                    out("CONFIG_OK")
                else:
                    out("CONFIG_ERR")
                continue
            if cmd == "STATS":
                out("STATS %d %d %d" % tuple(stats))
                continue
            if cmd in ("SAVEKV", "LOADKV", "COMPACT"):
                # Solo el target; el draft se resincroniza por prefijo en BEGIN.
                out(tgt.send(line))
                continue
            if cmd == "PROMPT":
                ids_str = parts[1] if len(parts) > 1 else ""
                if not ids_str:
                    out("DONE")
                    continue
                ids = [int(x) for x in ids_str.split(",") if x]
                # Fallback no greedy: sin draft, PROMPT normal del target.
                if not greedy:
                    tgt.p.stdin.write(line + "\n")
                    tgt.p.stdin.flush()
                    for ln in tgt.p.stdout:
                        s = ln.strip()
                        if s == "DONE":
                            break
                        if s.startswith("TOKEN "):
                            out(s)
                        if poll_control():
                            break
                    out("DONE")
                    continue

                use_draft = (draft_cooldown == 0)
                r1 = tgt.send("BEGIN " + ids_str)
                if use_draft:
                    r2 = drf.send("BEGIN " + ids_str)
                    if r1 != "BEGIN_OK" or r2 != "BEGIN_OK":
                        out("DONE")
                        continue
                elif r1 != "BEGIN_OK":
                    out("DONE")
                    continue
                emitted = 0
                stop = False
                k_cur = k
                draft_off = not use_draft
                turn_bad = not use_draft
                draft_ever = use_draft
                recent_a = []   # accepted tokens per verify round (ventana corta)
                while emitted < ngen and not stop:
                    if poll_control():
                        break
                    nx = tgt.send("NEXT").split()
                    if len(nx) < 2 or nx[0] != "NEXT":
                        break
                    y = int(nx[1])

                    # k adaptativo: si la aceptación reciente es baja, bajar a k=2
                    # o desactivar el draft para el resto del turno (lossless).
                    if a.adaptive and len(recent_a) >= 2:
                        avg_a = sum(recent_a[-4:]) / len(recent_a[-4:])
                        if avg_a < 1.2:
                            draft_off = True
                            turn_bad = True
                        elif avg_a < 1.7:
                            k_cur = min(k, 2)
                        else:
                            k_cur = k

                    if draft_off:
                        emit(y); emitted += 1
                        if emitted >= ngen or y in eos:
                            tgt.send(f"COMMIT {y}")
                            break
                        tgt.send(f"COMMIT {y}")
                        continue

                    # No proponer más allá del contexto restante.
                    remain = a.ctx - len(ids) - emitted - 2
                    if remain <= 0:
                        emit(y); emitted += 1
                        if y in eos:
                            break
                        tgt.send(f"COMMIT {y}")
                        drf.send(f"COMMIT {y}")
                        break
                    kk = max(1, min(k_cur, remain))
                    dr = drf.send(f"DRAFT {kk}").split()
                    prop = [int(x) for x in dr[1].split(",")] if len(dr) > 1 and dr[1] else []
                    if not prop:
                        emit(y); emitted += 1
                        if emitted >= ngen or y in eos:
                            tgt.send(f"COMMIT {y}"); drf.send(f"COMMIT {y}")
                            break
                        tgt.send(f"COMMIT {y}"); drf.send(f"COMMIT {y}")
                        continue
                    acc_line = tgt.send("VERIFY " + ",".join(map(str, prop))).split()
                    a_ok = int(acc_line[1]) if len(acc_line) > 1 and acc_line[0] == "ACCEPT" else 0
                    stats[0] += 1
                    stats[1] += len(prop)
                    stats[2] += a_ok
                    recent_a.append(a_ok)
                    if a_ok == 0:
                        emit(y); emitted += 1
                        drf.send("SYNC 0")
                        tgt.send(f"COMMIT {y}"); drf.send(f"COMMIT {y}")
                        if emitted >= ngen or y in eos:
                            break
                    else:
                        drf.send(f"SYNC {a_ok}")
                        for tok in prop[:a_ok]:
                            emit(tok); emitted += 1
                            if tok in eos or emitted >= ngen:
                                stop = True
                                break
                if draft_ever and turn_bad:
                    draft_cooldown = 2
                elif draft_cooldown > 0:
                    draft_cooldown -= 1
                out("DONE")
                if quitting:
                    break
                continue
            # Comando desconocido: ignorar
        return 0
    finally:
        for e in (tgt, drf):
            if e is not None:
                e.close()


if __name__ == "__main__":
    sys.exit(main())
