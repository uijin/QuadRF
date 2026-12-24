#!/bin/bash
# Camera Decoder, line stream: receive an NTSC signal off the front-end and
# send every picture line as it is decoded, uncompressed, one UDP datagram a
# line (quadrf-ntsc-demod --line_udp; the layout is described at LineSender in
# ntsc_demod.cpp). Headless: no display and no encoder are used.
#
# For a viewer that takes the line stream, on a wired or otherwise roomy
# link: about 14,400 datagrams and 150 Mbit/s. A line leaves about as soon as
# its samples have arrived, where a picture sent whole (ntsc.sh, ntsc_udp.sh)
# waits for its last line: its top line is then a field (16.7 ms) old.
#
# Every argument is passed on to quadrf-ntsc-demod (for example: --ch F7).
#
#   QUADRF_NTSC_LINES_DEST   host[:port] of the viewer   default 127.0.0.1:5600
#   QUADRF_NTSC_AGC_DBFS     receiver drive level         default -20 (see below)
#   QUADRF_NTSC_LOW_IF       hi, lo or off                default hi (see below)
#
# The channel can be changed while running, as with the mpv launcher:
#   echo freq=5860 > /dev/shm/quadrf-ntsc-tune

DEST="${QUADRF_NTSC_LINES_DEST:-127.0.0.1:5600}"

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# Prefer a freshly built sibling binary for safe A/B testing. Set
# QUADRF_NTSC_DEMOD to override it, or fall back to the installed executable.
DEMOD_BIN="${QUADRF_NTSC_DEMOD:-quadrf-ntsc-demod}"
if [ -z "${QUADRF_NTSC_DEMOD:-}" ] && [ -x "$SCRIPT_DIR/quadrf-ntsc-demod" ]; then
  DEMOD_BIN="$SCRIPT_DIR/quadrf-ntsc-demod"
fi

demod_pid=""
cleanup() {
  trap - EXIT INT TERM
  if [ -n "$demod_pid" ]; then
    kill "$demod_pid" 2>/dev/null || true
    wait "$demod_pid" 2>/dev/null || true
  fi
  rm -f /dev/shm/quadrf-ntsc-status* /tmp/quadrf-ntsc-status* \
    /dev/shm/quadrf-ntsc-ctrl* /tmp/quadrf-ntsc-ctrl* \
    /dev/shm/quadrf-ntsc-tune* /tmp/quadrf-ntsc-tune* 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Remove a stale request before the decoder starts. The decoder itself owns
# initial and live frequency changes through its one SoapySDR device handle.
rm -f /dev/shm/quadrf-ntsc-tune* /tmp/quadrf-ntsc-tune* 2>/dev/null || true
# How hard the receiver is driven: the level the decoder holds the signal at,
# dBFS (--auto_gain).
# The stock -14 is too much for FM video. The receiver's baseband then adds a
# second harmonic of the carrier, 27 dB under it; an FM discriminator turns
# that into a ripple whose pitch is the carrier's offset from the tuned
# frequency, that is, the picture's brightness: a herringbone over flat areas
# that shifts as the camera or an antenna moves. Measured on the vertical
# sync's broad pulses (ntsc_tone_test.py), second harmonic against level:
#   -8 dBFS -21 dBc    -14 dBFS -27 dBc    -20 dBFS -36..-38 dBc
#   -27 dBFS -26 dBc (too few bits left)   -35 dBFS -16 dBc
#
# The decoder sets the gain itself, starting from the value given here. The
# FPGA's own AGC (agc=) is left off: it lowers the gain when the signal grows
# and does not raise it again, so one strong moment (an antenna turned, the
# transmitter carried past) left the level 8 to 10 dB under its target for as
# long as the stream ran.
AGC_DBFS="${QUADRF_NTSC_AGC_DBFS:--20.0}"

# Where the receiver is tuned. On the channel (off), this receiver's own offset,
# image and harmonics land inside the FM signal and show as a herringbone over
# flat parts of the picture, whatever the drive level. Tuned 7.16 MHz above
# (hi) or below (lo) the channel they fall outside it, and the decoder brings
# the signal back (--low_if); the receiver's filters are opened to 26.7 MHz for
# that. Measured on one scene: hi keeps the picture as sharp as off and its
# sync cleaner; lo has less noise in bright areas and is softer.
LOW_IF="${QUADRF_NTSC_LOW_IF:-hi}"
case "$LOW_IF" in
  hi|lo) RX_BW=26.7; LOW_IF_ARGS=(--low_if "$LOW_IF") ;;
  *)     RX_BW=12.0; LOW_IF_ARGS=() ;;
esac
quadrf-jtag --rx autosteer=1,antennas=15,interleave=0,tone_en=0,bw="$RX_BW",gain=24

# In the background, so that a signal to this script is acted on at once: the
# decoder may be waiting in SoapySDR::readStream.
"$DEMOD_BIN" --bypass_iir true --disc atan2 --no_deemph --read_samps 65536 \
  --args "numBuffers=2,bufferLength=65536" \
  --diag_hz 2 --sat 1.0 --auto_gain "$AGC_DBFS" "${LOW_IF_ARGS[@]}" --no_stdout --line_udp "$DEST" "$@" &
demod_pid=$!

wait "$demod_pid"
status=$?
demod_pid=""
exit "$status"
