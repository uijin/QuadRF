#!/usr/bin/env python3
"""ntsc_tone_test.py FILE.cs16 ... : what the receiver adds to an analog video signal, measured on the
signal itself. Needs numpy. The files are recordings made with quadrf-ntsc-iqrec.

During the broad pulses of the vertical sync a transmitter sends one steady frequency for 27 us: a
single-tone test, six times a field. Their spectra are averaged with the carrier moved to 0, and the level
is read where each of a receiver's faults would put something, in dB under the carrier:

  2nd harm   twice the carrier's offset from the tuned frequency: the baseband driven too hard
  image      the mirror of the carrier about the tuned frequency: I and Q not matched
  img of 2   the mirror of the 2nd harmonic
  DC/LO      the tuned frequency itself: an offset in I and Q
  3rd harm   three times the offset

An FM discriminator turns each of these into a ripple on the picture, at the distance of that component
from the carrier, so at a pitch that follows the brightness. To find the drive level that suits a unit,
record a second or two at several settings of `quadrf-jtag --rx agc=<dBFS>` and compare the lines printed.
Uses the first 0.7 s of each file.
"""
import sys
import numpy as np
fs = 28636360.0; SECONDS = 0.7
print("%-16s %8s %7s | %8s %8s %8s %8s %8s | %6s" % ("recording", "carrier", "pulses", "2nd harm", "image", "img of 2", "DC/LO", "3rd harm", "floor"))
for path in sys.argv[1:]:
    raw = np.fromfile(path, dtype='<i2', count=int(fs * SECONDS) * 2).astype(np.float32).reshape(-1, 2)
    x = (raw[:, 0] + 1j * raw[:, 1]).astype(np.complex64) / 32767.0; del raw
    f = np.angle(x[1:] * np.conj(x[:-1])) * fs / (2 * np.pi)
    fsm = np.convolve(f, np.ones(128) / 128, mode='same')
    sub = fsm[::97]; tip = np.percentile(sub, 3.0); thr = tip + 0.45 * (np.percentile(sub, 20) - tip)
    low = fsm < thr
    ed = np.diff(low.astype(np.int8)); st = np.where(ed == 1)[0] + 1; en = np.where(ed == -1)[0] + 1
    if len(st) == 0 or len(en) == 0: print("%-16s no pulses" % path.split('/')[-1][:16]); continue
    if en[0] < st[0]: en = en[1:]
    n = min(len(st), len(en)); st, en = st[:n], en[:n]; L = en - st
    sel = (L > 600) & (L < 1000)
    N = 512; win = np.blackman(N); acc = np.zeros(4096); fcs = []
    for s, l in zip(st[sel], L[sel]):
        a = s + (l - N) // 2; seg = x[a:a + N]
        if len(seg) < N: continue
        fc = float(np.mean(f[a:a + N])); fcs.append(fc)
        acc += np.abs(np.fft.fftshift(np.fft.fft(seg * np.exp(-2j * np.pi * fc / fs * np.arange(N)) * win, 4096))) ** 2
    if not fcs: print("%-16s no pulses" % path.split('/')[-1][:16]); continue
    fc0 = np.mean(fcs) / 1e6
    P = 10 * np.log10(acc / acc.max()); fr = np.fft.fftshift(np.fft.fftfreq(4096, 1 / fs)) / 1e6
    def at(v):
        j = int(np.argmin(np.abs(fr - v))); return P[max(0, j - 3):j + 4].max()
    floor = np.median(P[(np.abs(fr) > 1) & (np.abs(fr) < 12)])
    print("%-16s %+7.2fM %7d | %8.1f %8.1f %8.1f %8.1f %8.1f | %6.1f" % (path.split('/')[-1][:-5][:16], fc0, len(fcs), at(fc0), at(-2 * fc0), at(-3 * fc0), at(-fc0), at(2 * fc0), floor))
