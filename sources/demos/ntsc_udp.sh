#!/bin/bash
# Camera Decoder, network output: receive an NTSC signal off the front-end,
# compress it and send it as RTP over UDP (QGroundControl's "UDP h.265 /
# h.264 Video Stream", port 5600 by default). Headless: no display is used.
#
# Settings come from the environment; every argument is passed on to
# quadrf-ntsc-demod (for example: --ch R5, --freq 5806e6, --no_color).
#
#   QUADRF_NTSC_UDP_DEST   host[:port][,host[:port]...]   default 127.0.0.1:5600
#   QUADRF_NTSC_UDP_CODEC  h264 | h265                    default h264
#   QUADRF_NTSC_UDP_KBPS   video bitrate, kbit/s          default 4000 (h265: 2000)
#   QUADRF_NTSC_UDP_HALF   1 = send each field as 640x240 (pixel aspect 1:2)
#                          instead of line-doubled 640x480. About half the
#                          encoder load; the viewer must honour the aspect.
#   QUADRF_NTSC_UDP_GOP    frames between key frames      default 60 (1 s)
#   QUADRF_NTSC_AGC_DBFS   receiver drive level, dBFS     default -20 (see below)
#   QUADRF_NTSC_LOW_IF     hi, lo or off                  default hi (see below)
#
# The Raspberry Pi 5 has no hardware video encoder, so this is software
# encoding, next to a decoder that itself takes about one core. Measured on a
# Pi 5 with three usable cores (isolcpus=3), receiving static (the hardest
# picture to compress), 59.94 pictures a second offered:
#   h264 640x480   encoder 0.3 core    every picture sent, nothing queued
#   h265 640x240   encoder 1.4 cores   29 % of pictures dropped, queue full
#   h265 640x480   encoder 1.6 cores   50 % dropped, queue full, decoder starved
# So h264 is the default. Set the viewer to match (QGroundControl: Video
# Source "UDP h.264 Video Stream"). When the encoder cannot keep up, the
# decoder's log shows it: "dropped" rises and display_q stays at 3/4 or 4/4.
#
# The channel can be changed while running, as with the mpv launcher:
#   echo freq=5806 > /dev/shm/quadrf-ntsc-tune

DEST_LIST="${QUADRF_NTSC_UDP_DEST:-127.0.0.1:5600}"
CODEC="${QUADRF_NTSC_UDP_CODEC:-h264}"
case "$CODEC" in h265|hevc) default_kbps=2000 ;; *) default_kbps=4000 ;; esac
KBPS="${QUADRF_NTSC_UDP_KBPS:-$default_kbps}"
HALF="${QUADRF_NTSC_UDP_HALF:-0}"
GOP="${QUADRF_NTSC_UDP_GOP:-60}"

case "$KBPS$GOP" in
  *[!0-9]*|"") echo "ntsc_udp: QUADRF_NTSC_UDP_KBPS and QUADRF_NTSC_UDP_GOP must be whole numbers" >&2; exit 2 ;;
esac
VBV_KBIT=$((KBPS / 2))   # half a second of video: short bursts, steady packets

# Parameter sets travel in the stream (with every key frame), so a viewer that
# starts later can still decode. No B-frames and no lookahead: a picture is
# sent as soon as it is encoded.
case "$CODEC" in
  h265|hevc)
    ENC_ARGS=(-c:v libx265 -preset ultrafast -tune zerolatency -b:v "${KBPS}k"
      -x265-params "keyint=${GOP}:min-keyint=${GOP}:repeat-headers=1:vbv-maxrate=${KBPS}:vbv-bufsize=${VBV_KBIT}:log-level=warning")
    ;;
  h264|avc)
    ENC_ARGS=(-c:v libx264 -preset ultrafast -tune zerolatency -b:v "${KBPS}k"
      -maxrate "${KBPS}k" -bufsize "${VBV_KBIT}k" -g "$GOP" -keyint_min "$GOP")
    ;;
  *) echo "ntsc_udp: QUADRF_NTSC_UDP_CODEC must be h265 or h264" >&2; exit 2 ;;
esac

# quadrf-ntsc-demod writes each field line-doubled (every row twice). Sending
# one row of each pair loses nothing and halves the encoder's work.
if [ "$HALF" = "1" ]; then
  VF="scale=640:240:flags=neighbor,setsar=1/2"
else
  VF="setsar=1"
fi

# One RTP output per destination. With several, one that cannot be reached is
# dropped (until the next start) and the others carry on.
OUT_ARGS=()
LOGLEVEL=warning
IFS=',' read -r -a dests <<< "$DEST_LIST"
if [ "${#dests[@]}" -eq 0 ]; then
  echo "ntsc_udp: QUADRF_NTSC_UDP_DEST is empty" >&2; exit 2
fi
tee_spec=""
for d in "${dests[@]}"; do
  case "$d" in
    *:*) url="rtp://${d}?pkt_size=1200" ;;
    *)   url="rtp://${d}:5600?pkt_size=1200" ;;
  esac
  tee_spec="${tee_spec:+$tee_spec|}[f=rtp:onfail=ignore]${url}"
  single_url="$url"
done
if [ "${#dests[@]}" -eq 1 ]; then
  OUT_ARGS=(-flush_packets 1 -f rtp "$single_url")
else
  OUT_ARGS=(-flush_packets 1 -f tee -map 0:v "$tee_spec")
  # Arrival times are rounded to the frame period, so two pictures that come
  # in a burst can share a timestamp. RTP allows that; the tee muxer nudges the
  # second by one tick and warns for each. Harmless, so keep the log readable.
  LOGLEVEL=error
fi

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# Prefer a freshly built sibling binary for safe A/B testing. Set
# QUADRF_NTSC_DEMOD to override it, or fall back to the installed executable.
DEMOD_BIN="${QUADRF_NTSC_DEMOD:-quadrf-ntsc-demod}"
if [ -z "${QUADRF_NTSC_DEMOD:-}" ] && [ -x "$SCRIPT_DIR/quadrf-ntsc-demod" ]; then
  DEMOD_BIN="$SCRIPT_DIR/quadrf-ntsc-demod"
fi

if [ -d /dev/shm ]; then fifo_dir=/dev/shm; else fifo_dir="${TMPDIR:-/tmp}"; fi
FIFO="$fifo_dir/quadrf-ntsc-udp.$$"

demod_pid=""
enc_pid=""
cleanup() {
  trap - EXIT INT TERM
  for pid in "$enc_pid" "$demod_pid"; do
    if [ -n "$pid" ]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  rm -f "$FIFO" /dev/shm/quadrf-ntsc-status* /tmp/quadrf-ntsc-status* \
    /dev/shm/quadrf-ntsc-ctrl* /tmp/quadrf-ntsc-ctrl* \
    /dev/shm/quadrf-ntsc-tune* /tmp/quadrf-ntsc-tune* 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

rm -f "$FIFO"
mkfifo "$FIFO" || exit 1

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

# The decoder and the encoder are both children of this script, joined by a
# FIFO, so whichever ends first (or a signal to this script) stops the other:
# SIGPIPE alone does not reach a decoder blocked in SoapySDR::readStream.
"$DEMOD_BIN" --bypass_iir true --disc atan2 --no_deemph --read_samps 65536 \
  --args "numBuffers=2,bufferLength=65536" \
  --flush_frames 1 --diag_hz 2 --sat 1.0 --auto_gain "$AGC_DBFS" "${LOW_IF_ARGS[@]}" "$@" > "$FIFO" &
demod_pid=$!

# Raw-video timestamps are synthetic, and during RF acquisition frames arrive
# sparsely. Stamp each picture with the time it arrives and never repeat or
# drop one to fill a nominal frame rate.
ffmpeg -hide_banner -loglevel "$LOGLEVEL" -nostdin \
  -fflags nobuffer -flags low_delay -probesize 32 -analyzeduration 0 \
  -use_wallclock_as_timestamps 1 \
  -f rawvideo -pixel_format yuyv422 -video_size 640x480 -framerate 60000/1001 -i "$FIFO" \
  -an -vf "$VF" -pix_fmt yuv420p \
  -color_range tv -colorspace smpte170m -color_primaries smpte170m -color_trc smpte170m \
  -fps_mode passthrough -enc_time_base 1:90000 \
  "${ENC_ARGS[@]}" "${OUT_ARGS[@]}" > /dev/null &
enc_pid=$!

wait "$enc_pid"
status=$?
enc_pid=""
exit "$status"
