#!/usr/bin/env python3
"""Reference receiver for quadrf-ntsc-demod --line_udp.

Counts what arrives, what is lost and how late, and can save one field as a
picture. Plain Python, no packages needed. The datagram layout is described at
LineSender in ntsc_demod.cpp; a viewer has to do what take() does here.

  ntsc_lines_rx.py [--port 5600] [--seconds 5] [--save field.yuv]

--save writes the first whole field whose every line had line sync, as 640x240
Y0 U Y1 V. To look at it:
  ffmpeg -f rawvideo -pixel_format yuyv422 -video_size 640x240 -i field.yuv \
         -vf scale=640:480 field.png
"""
import argparse
import socket
import struct
import sys
import time

HEADER = struct.Struct("<4sBBBBIIHHHH")   # magic, version, type, format, flags, seq, field, row, width, rows, age
MAGIC = b"QRFL"


def percentile(sorted_values, p):
    if not sorted_values:
        return 0.0
    return sorted_values[min(len(sorted_values) - 1, int(p * len(sorted_values)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--save", help="write the first whole field here (YUYV)")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    sock.bind((args.bind, args.port))
    sock.settimeout(0.5)

    got = other = lost = out_of_order = 0
    next_seq = None
    ages = []                      # ms, as the sender measured them
    gaps = []                      # ms between datagrams arriving here
    last_arrival = None
    flags_count = [0] * 8
    fields = {}                    # field number -> [rows seen, first arrival, last arrival, ended]
    field_rows = None
    width = None
    saving = {}                    # row -> pixels, for the field being saved
    saving_field = None
    saved = False

    t_end = None
    while True:
        try:
            data, _ = sock.recvfrom(2048)
        except socket.timeout:
            if t_end is not None and time.monotonic() >= t_end:
                break
            if t_end is None:
                print("waiting for datagrams on UDP %d ..." % args.port, file=sys.stderr)
            continue
        now = time.monotonic()
        if t_end is None:
            t_end = now + args.seconds
        if now >= t_end:
            break
        if len(data) < HEADER.size or data[:4] != MAGIC:
            other += 1
            continue
        _, version, kind, fmt, flags, seq, field, row, w, rows, age = HEADER.unpack_from(data)
        if version != 1 or fmt != 0:
            other += 1
            continue
        got += 1
        if last_arrival is not None:
            gaps.append((now - last_arrival) * 1e3)
        last_arrival = now

        # Losses, from the datagram counter. A step back or a long way forward
        # is a sender that started again, not a loss.
        if next_seq is not None and seq != next_seq:
            step = (seq - next_seq) & 0xFFFFFFFF
            if step < 100000:
                lost += step
            elif (next_seq - seq) & 0xFFFFFFFF < 1000:
                out_of_order += 1
        next_seq = (seq + 1) & 0xFFFFFFFF

        field_rows, width = rows, w
        if age != 65535:
            ages.append(age / 100.0)
        for bit in range(8):
            if flags & (1 << bit):
                flags_count[bit] += 1

        f = fields.setdefault(field, [0, now, now, False])
        f[2] = now
        if kind == 1:
            f[3] = True
        elif kind == 0 and len(data) == HEADER.size + w * 2 and row < rows:
            f[0] += 1
            if args.save and not saved:
                # A field can be taken once its number changes (or its end comes).
                if saving_field != field:
                    if saving_field is not None and len(saving) == rows:
                        saved = True
                    else:
                        saving, saving_field = {}, field
                if not saved and flags & 1:
                    saving[row] = data[HEADER.size:]
        if args.save and not saved and kind == 1 and saving_field == field and len(saving) == rows:
            saved = True
        if saved and saving is not None and args.save:
            with open(args.save, "wb") as out:
                for r in range(field_rows):
                    out.write(saving[r])
            print("saved field %d to %s (%dx%d)" % (saving_field, args.save, width, field_rows), file=sys.stderr)
            saving = None
            args.save = None

    if got == 0:
        print("nothing received on UDP %d" % args.port)
        return 1

    whole = [f for f in fields.values() if f[0] == field_rows]
    numbers = sorted(fields)
    inner = [fields[n] for n in numbers[1:-1]]          # the first and last are cut off by the clock
    spans = sorted((f[2] - f[1]) * 1e3 for f in inner)
    starts = [fields[n][1] for n in numbers]
    periods = sorted((b - a) * 1e3 for a, b in zip(starts, starts[1:]))
    ages.sort()
    gaps.sort()
    total = got + lost
    print("datagrams %d in %.1f s (%.0f/s, %.1f Mbit/s), lost %d (%.3f %%), out of order %d, not ours %d"
          % (got, args.seconds, got / args.seconds, got * (HEADER.size + (width or 0) * 2) * 8 / args.seconds / 1e6,
             lost, 100.0 * lost / total, out_of_order, other))
    print("fields %d, of which whole (%d rows) %d; inside the window: %d, rows min %d"
          % (len(fields), field_rows, len(whole), len(inner), min((f[0] for f in inner), default=0)))
    print("field period ms: median %.2f  min %.2f  max %.2f" % (percentile(periods, 0.5), periods[0] if periods else 0,
                                                              periods[-1] if periods else 0))
    print("time from a field's first to last datagram, ms: median %.2f  max %.2f"
          % (percentile(spans, 0.5), spans[-1] if spans else 0))
    print("age at sending, ms (sender's clock): median %.2f  99%% %.2f  max %.2f"
          % (percentile(ages, 0.5), percentile(ages, 0.99), ages[-1] if ages else 0))
    print("gap between datagrams here, ms: median %.3f  99%% %.2f  99.9%% %.2f  max %.2f"
          % (percentile(gaps, 0.5), percentile(gaps, 0.99), percentile(gaps, 0.999), gaps[-1] if gaps else 0))
    names = ["line sync", "vertical sync", "colour", "repeated line", "parity known", "lower field"]
    print("lines flagged: " + ", ".join("%s %.1f %%" % (names[b], 100.0 * flags_count[b] / got) for b in range(6)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
