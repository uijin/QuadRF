// ntsc_demod.cpp
// apt-get install ffmpeg
// Build: g++ -O3 -march=native -mtune=native -ffast-math -flto -DNDEBUG
//        -std=c++17 -pthread ntsc_demod.cpp -o quadrf-ntsc-demod -lSoapySDR
// Efficient NTSC (composite) over FM demodulator using SoapySDR IQ input.
// Focus: simple, robust steady-state decode on Raspberry Pi 5 (ARMv8 + NEON).
//
// Off-line work: --iq_file replays a recording made with quadrf-ntsc-iqrec
// instead of opening the radio. To build on a machine without SoapySDR (file
// input only), add -DNTSC_NO_SOAPY and leave out -lSoapySDR.

#ifndef NTSC_NO_SOAPY
#include <SoapySDR/Device.hpp>
#include <SoapySDR/Formats.hpp>
#else
#define SOAPY_SDR_TIMEOUT (-1)
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <csignal>
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

// --------------------------
// Simple CLI parsing helpers
// --------------------------
static bool has_arg(int argc, char** argv, const char* key) {
    for (int i = 1; i < argc; i++) if (std::string(argv[i]) == key) return true;
    return false;
}

static std::string get_str(int argc, char** argv, const char* key, const std::string& def) {
    for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == key) return argv[i + 1];
    return def;
}

static double get_dbl(int argc, char** argv, const char* key, double def) {
    for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == key) return std::stod(argv[i + 1]);
    return def;
}

static long long get_i64(int argc, char** argv, const char* key, long long def) {
    for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == key) return std::stoll(argv[i + 1]);
    return def;
}

struct FpvCh {
    const char* name;
    double mhz;
};
static const FpvCh kFpvChannels[] = {
    // Raceband (R1..R8)
    {"R1", 5658}, {"R2", 5695}, {"R3", 5732}, {"R4", 5769},
    {"R5", 5806}, {"R6", 5843}, {"R7", 5880}, {"R8", 5917},
    // Band A (Boscam A)
    {"A1", 5865}, {"A2", 5845}, {"A3", 5825}, {"A4", 5805},
    {"A5", 5785}, {"A6", 5765}, {"A7", 5745}, {"A8", 5725},
    // Band B (Boscam B)
    {"B1", 5733}, {"B2", 5752}, {"B3", 5771}, {"B4", 5790},
    {"B5", 5809}, {"B6", 5828}, {"B7", 5847}, {"B8", 5866},
    // Band E (DJI / Foxeer)
    {"E1", 5705}, {"E2", 5685}, {"E3", 5665}, {"E4", 5645},
    {"E5", 5885}, {"E6", 5905}, {"E7", 5925}, {"E8", 5945},
    // Band F (FatShark / ImmersionRC)
    {"F1", 5740}, {"F2", 5760}, {"F3", 5780}, {"F4", 5800},
    {"F5", 5820}, {"F6", 5840}, {"F7", 5860}, {"F8", 5880},
};

static double fpv_channel_hz(const std::string& s) {
    for (const auto& c : kFpvChannels) {
        if (strcasecmp(s.c_str(), c.name) == 0) return c.mhz * 1e6;
    }
    return 0.0;
}

static void usage() {
    std::cerr
        << "Usage: ntsc_demod [options] > out.yuv\n"
        << "Options:\n"
        << "  --driver <string>        Soapy driver key\n"
        << "  --chan <n>               RX channel (default: 0)\n"
        << "  --ch <R1..R8|A/B/E/F1..8> Standard 5.8 GHz FPV channel name\n"
        << "  --freq <Hz>              Tune frequency (overrides --ch)\n"
        << "  --rate <sps>             IQ sample rate (default: 28.63636e6 = 8*fSC)\n"
        << "  --gain <dB>              RX gain\n"
        << "  --auto_gain <dBFS>       Keep the signal near this level by setting the gain from here\n"
        << "                           (the FPGA's own AGC lowers the gain and does not raise it again)\n"
        << "  --disc <ratio|atan2>     FM discriminator (default: atan2)\n"
        << "  --no_deemph              Disable CCIR-405 de-emphasis\n"
        << "  --no_dpll                Disable line DPLL (assume exact line timing)\n"
        << "  --no_color               Force grayscale\n"
        << "  --swap_fields            The two fields the other way up (a camera that sends them so)\n"
        << "  --hold_ms <ms>           A line that is plainly noise is not shown; the same line of the\n"
        << "                           picture before stays, for this long at most (default 100; 0: off,\n"
        << "                           every line is shown as received)\n"
        << "  --no_flywheel            Start a field at every vertical sync found, as before; the default\n"
        << "                           keeps the 262.5-line count through fades and stray syncs\n"
        << "  --no_edge_colour         Keep the colour fringes beside sharp edges (on-screen text)\n"
        << "  --white <IRE>            White level, fixed (100 is the standard's; lower is brighter).\n"
        << "                           Default: measured from each field's highlights, 100 at least\n"
        << "  --line_double            Every field line on two rows, as before, instead of each field on its own rows\n"
        << "  --stdout                 Force writing raw YUV to stdout (auto-disabled if stdout is a TTY)\n"
        << "  --no_stdout              Disable writing raw YUV to stdout\n"
        << "  --dump_ppm <dir>         Write decoded frames as PPM stills\n"
        << "  --dump_count <n>         Stop after N dumped frames (with --dump_ppm)\n"
        << "  --dump_after <n>         Skip this many frames before dumping (default: 8)\n"
        << "  --dump_fm <path>         Write float32 FM after 2:1 decim (rad / IQ sample)\n"
        << "  --dump_fm_samps <n>      FM samples to write (default: 2000000)\n"
        << "  --dump_iq <path>         Write CF32 IQ (interleaved I,Q float32)\n"
        << "  --dump_iq_samps <n>      IQ samples to write (default: 262144)\n"
        << "  --dump_lines <path>      Write locked composite lines (float32)\n"
        << "  --dump_nlines <n>        Lines to write after lock (default: 32)\n"
        << "  --dump_stop              Exit when dump quotas are filled\n"
        << "  --duration <s>           Stop after this many seconds\n"
        << "  --line_udp <host[:port]> Send every picture line as it is decoded, uncompressed, one\n"
        << "                           UDP datagram a line (default port 5600; see LineSender)\n"
        << "  --low_if <lo|hi>         Tune the receiver a quarter of the sample rate below (lo) or\n"
        << "                           above (hi) the channel and bring the signal back here, so\n"
        << "                           that the receiver's offset, image and harmonics fall outside\n"
        << "                           it. The receiver's filters must be open to 26.7 MHz (bw=26.7).\n"
        << "                           With --iq_file: how the recording was made.\n"
        << "  --no_click_repair        Leave the discriminator's clicks in (the sparkles of a weak signal)\n"
        << "  --click_area <rad>       ... a click being five samples that add up to this much more than\n"
        << "                           those either side (default 4.2; a whole turn of phase is 6.3)\n"
        << "  --channel <auto|wide|middle|narrow>  With --low_if: the width of the channel filter.\n"
        << "                           auto (default) narrows it when clicks come (over 600 a second,\n"
        << "                           then over 2000) and widens it after a second without: less\n"
        << "                           noise at the price of weaker colour\n"
        << "  --iq_file <path>         Decode a quadrf-ntsc-iqrec recording (int16 I,Q at --rate)\n"
        << "                           instead of the radio. Every sample and picture is kept,\n"
        << "                           as fast as the machine allows.\n"
        << "  --iq_pace                With --iq_file: play it at its real speed, and drop when\n"
        << "                           behind as with the radio (for timing measurements)\n"
        << "  --help                   Show this\n"
        << "\n"
        << "PPM stills: --dump_ppm DIR --dump_after 8 --dump_count N --duration S\n"
        << "IQ/FM/line dumps for ntsc_analyze.py: --dump_iq|--dump_fm|--dump_lines PATH --dump_stop\n";
}

// --------------------------
// Lock-Free SPSC Queue
// --------------------------
template <typename T>
class SpscQueue {
private:
    std::vector<T> buffer;
    const size_t capacity;
    const size_t mask;

    alignas(64) std::atomic<size_t> head{0}; 
    alignas(64) std::atomic<size_t> tail{0}; 

public:
    SpscQueue(size_t cap_power_of_two) 
        : buffer(cap_power_of_two), capacity(cap_power_of_two), mask(cap_power_of_two - 1) {}

    size_t write_available() const {
        // Producer owns head; acquire the consumer-owned tail before reusing slots.
        return capacity - (head.load(std::memory_order_relaxed) - tail.load(std::memory_order_acquire));
    }

    size_t read_available() const {
        // Consumer owns tail; acquire the producer-owned head before reading data.
        return head.load(std::memory_order_acquire) - tail.load(std::memory_order_relaxed);
    }

    bool empty_for_producer() const {
        // Producer owns head; acquire the consumer-owned tail when waiting for
        // old samples to drain during a stopped-stream retune.
        return head.load(std::memory_order_relaxed) ==
               tail.load(std::memory_order_acquire);
    }

    void push(const T* data, size_t count) {
        size_t current_head = head.load(std::memory_order_relaxed);
        size_t idx = current_head & mask;
        size_t first = std::min(count, capacity - idx);
        std::memcpy(&buffer[idx], data, first * sizeof(T));
        if (count > first) {
            std::memcpy(&buffer[0], data + first, (count - first) * sizeof(T));
        }
        head.store(current_head + count, std::memory_order_release);
    }

    void pop(T* data, size_t count) {
        size_t current_tail = tail.load(std::memory_order_relaxed);
        size_t idx = current_tail & mask;
        size_t first = std::min(count, capacity - idx);
        std::memcpy(data, &buffer[idx], first * sizeof(T));
        if (count > first) {
            std::memcpy(data + first, &buffer[0], (count - first) * sizeof(T));
        }
        tail.store(current_tail + count, std::memory_order_release);
    }
};

// --------------------------
// Math Helpers & Filters
// --------------------------
static inline float fast_atan2f(float y, float x) {
    constexpr float PI_2 = 1.57079632679489661923f;
    if (x == 0.0f) {
        if (y > 0.0f) return PI_2;
        if (y < 0.0f) return -PI_2;
        return 0.0f;
    }
    float abs_y = std::fabs(y) + 1e-20f;
    float r, angle;
    if (x > 0.0f) {
        r = (x - abs_y) / (x + abs_y);
        angle = 0.78539816339f; 
    } else {
        r = (x + abs_y) / (abs_y - x);
        angle = 2.35619449019f; 
    }
    angle += (0.1963f * r * r - 0.9817f) * r;
    return (y < 0.0f) ? -angle : angle;
}

static inline float wrap_pm_pi(float x) {
    while (x <= -(float)M_PI) x += 2.0f * (float)M_PI;
    while (x >  (float)M_PI) x -= 2.0f * (float)M_PI;
    return x;
}

// --------------------------
// 3-Tap Median Filter
// Removes 1-sample impulsive phase wrap spikes
// --------------------------
struct MedianFilter3 {
    float z1 = 0.0f;
    float z2 = 0.0f;

    inline void process_block(float* data, int n) {
        float l_z1 = z1;
        float l_z2 = z2;
        for (int i = 0; i < n; i++) {
            float x = data[i];
            
            // Fast median of 3 values: x, l_z1, l_z2
            // median = max(min(a,b), min(max(a,b),c))
            float min_ab = (x < l_z1) ? x : l_z1;
            float max_ab = (x > l_z1) ? x : l_z1;
            float min_max_c = (max_ab < l_z2) ? max_ab : l_z2;
            float m = (min_ab > min_max_c) ? min_ab : min_max_c;

            l_z2 = l_z1;
            l_z1 = x;
            data[i] = m;
        }
        z1 = l_z1;
        z2 = l_z2;
    }
};

struct IIR1 {
    float y = 0.0f, a = 0.01f, b = 0.99f;
    inline void set_a(float alpha) { a = alpha; b = 1.0f - alpha; }
    inline float step(float x) { y = a * x + b * y; return y; }
};

struct ScalarFir7 {
    float c[4];
    float hist[6];
    ScalarFir7(float h0, float h1, float h2, float h3) {
        c[0]=h0; c[1]=h1; c[2]=h2; c[3]=h3;
        std::memset(hist, 0, sizeof(hist));
    }
    inline float step(float x) {
        float y = (x + hist[5]) * c[0] + (hist[0] + hist[4]) * c[1] + (hist[1] + hist[3]) * c[2] + hist[2] * c[3];
        for(int i=5; i>0; i--) hist[i] = hist[i-1];
        hist[0] = x;
        return y;
    }
};

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
struct NeonFir7 {
    float32x4_t c0, c1, c2, c3;
    float32x4_t prev1, prev2;

    NeonFir7(float h0, float h1, float h2, float h3) {
        c0 = vdupq_n_f32(h0); c1 = vdupq_n_f32(h1);
        c2 = vdupq_n_f32(h2); c3 = vdupq_n_f32(h3);
        prev1 = vdupq_n_f32(0.0f); prev2 = vdupq_n_f32(0.0f);
    }

    inline float32x4_t step(float32x4_t v_in) {
        float32x4_t x_0 = v_in;
        float32x4_t x_1 = vextq_f32(prev1, v_in, 3);
        float32x4_t x_2 = vextq_f32(prev1, v_in, 2);
        float32x4_t x_3 = vextq_f32(prev1, v_in, 1);
        float32x4_t x_4 = prev1;
        float32x4_t x_5 = vextq_f32(prev2, prev1, 3);
        float32x4_t x_6 = vextq_f32(prev2, prev1, 2);

        float32x4_t sum06 = vaddq_f32(x_0, x_6);
        float32x4_t sum15 = vaddq_f32(x_1, x_5);
        float32x4_t sum24 = vaddq_f32(x_2, x_4);

        float32x4_t y = vmulq_f32(sum06, c0);
        y = vmlaq_f32(y, sum15, c1);
        y = vmlaq_f32(y, sum24, c2);
        y = vmlaq_f32(y, x_3, c3);

        prev2 = prev1; prev1 = v_in;
        return y;
    }
};
#endif

static inline uint8_t u8_sat(int v) { return (uint8_t)std::clamp(v, 0, 255); }

static inline uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// When a block of samples was handed to this program, for the age of a picture.
// end: count of composite-video samples queued up to and including this block.
struct BlockStamp {
    uint64_t end;
    uint64_t t_ns;
};

// --------------------------
// NTSC constants
// --------------------------
static constexpr double FSC = 3579545.0;
static constexpr double FS_IQ_DEFAULT = 8.0 * FSC;   
static constexpr double FS_VID_DEFAULT = 4.0 * FSC;  

static constexpr int OUT_W = 640;
static constexpr int OUT_H = 480;

// Timing depends on fs_vid. We size all internal line buffers to a safe maximum
// to avoid dynamic allocation in the hot path.
static constexpr int MAX_LINE_SAMPS = 2048;

struct VideoTiming {
    int samp_per_line = 0;
    int sync_samp = 0;
    int bp_samp = 0;
    int active_samp = 0;
    int active_start = 0;
    int burst_start = 0;
    int burst_len = 0;

    explicit VideoTiming(double fs_vid) {
        samp_per_line = (int)std::llround(fs_vid * 63.555e-6);
        sync_samp     = (int)std::llround(fs_vid * 4.7e-6);
        bp_samp       = (int)std::llround(fs_vid * 4.7e-6);
        active_samp   = (int)std::llround(fs_vid * 52.6e-6);
        active_start  = sync_samp + bp_samp;
        burst_start   = sync_samp + (int)std::llround(fs_vid * 0.7e-6);
        burst_len     = (int)std::llround(fs_vid * 2.5e-6);

        // Clamp to our fixed buffer budget.
        samp_per_line = std::clamp(samp_per_line, 1, MAX_LINE_SAMPS);
        sync_samp     = std::clamp(sync_samp, 0, samp_per_line);
        bp_samp       = std::clamp(bp_samp, 0, samp_per_line);
        active_samp   = std::clamp(active_samp, 0, samp_per_line);
        active_start  = std::clamp(active_start, 0, samp_per_line);
        burst_start   = std::clamp(burst_start, 0, samp_per_line);
        burst_len     = std::clamp(burst_len, 0, samp_per_line - burst_start);
    }
};

// --------------------------
// Diagnostics
// --------------------------
struct Diag {
    std::atomic<uint64_t> read_calls{0}, read_samps{0}, read_timeouts{0}, read_errors{0};
    std::atomic<uint64_t> overflow_flags{0}, underflow_flags{0};
    std::atomic<uint64_t> lines_out{0}, hsync_ok{0}, hsync_bad{0}, vsync_like{0}, frames_out{0};
    std::atomic<uint64_t> lock_drops{0}, phase_snaps{0}, level_rejects{0};
    std::atomic<uint64_t> forced_frames{0}, short_fields{0}, color_killed_lines{0};
    std::atomic<uint64_t> held_lines{0};                 // lines not shown: the line of the picture before kept
    std::atomic<uint64_t> fw_coasts{0}, fw_ignored{0};   // field flywheel: fields ended without a sync; syncs not believed
    std::atomic<int> fw_lock{0};
    
    // Thread Health
    std::atomic<uint64_t> queue_full_stalls{0}, queue_empty_stalls{0};

    float burst_amp = 0.0f, avg_burst_amp = 0.0f;
    float sync_mag = 0.0f, blank_level = 0.0f, sync_level = -0.5f;
    float white_lvl = 0.0f, y_scale = 0.0f;
    
    float dpll_n_est = 0.0f, dpll_err = 0.0f, sync_thr = 0.0f;
    float dpll_tip = 0.0f, dpll_peak = 0.0f; 
    int   hsync_w = 0, lock = 0, color_locked = 0;
    int   sync_locked = 0, vertical_trusted = 0, is_mono = 0;
    float curr_sat = 1.0f, curr_hue = 0.0f;

    float iq_mag_min = 1e9f;
    float iq_mag_acc = 0.0f;
    float fm_acc = 0.0f;
    uint64_t fm_count = 0;

    uint32_t current_dropout_len = 0;
    uint32_t max_dropout_len = 0;
    std::mutex rf_metrics_mutex;
    
    std::atomic<size_t> current_q_level{0};
    std::atomic<uint64_t> dropped_frames{0};
    std::atomic<uint32_t> display_q_level{0}, display_q_high_water{0};
    std::atomic<uint64_t> retune_count{0}, retune_failures{0}, last_retune_ns{0};
    std::atomic<uint64_t> line_tx{0}, line_tx_fail{0};   // --line_udp datagrams sent / refused
    std::atomic<int> rx_gain{-1};                        // --auto_gain: the gain in force, dB (-1: not ours)
    std::atomic<int> rx_level_cdb{0};                    // ... and the level last measured, 0.01 dBFS
    std::atomic<uint64_t> clicks{0};                     // discriminator spikes repaired
    std::atomic<int> click_rate{0};                      // ... a second, over the last tenth of a second
    std::atomic<int> chan_set{-1};                       // --low_if: the channel width in use (0 widest; -1: none)
    std::atomic<uint64_t> chan_time[3] = {{0}, {0}, {0}};   // tenths of a second spent in each width

    // Signal Quality Metrics
    float subcarrier_err_hz = 0.0f, noise_floor = 0.0f;
    float hsync_quality = 0.0f;
    float snr_db = 0.0f, fm_peak = 0.0f, chroma_jitter = 0.0f;

    std::atomic<uint64_t> t_rx_ns{0}, t_fm_ns{0}, t_decim_ns{0}, t_pre_ns{0}, t_ntsc_ns{0};

    // Age of each picture when it left this program: from the moment the
    // samples of its first and of its last line were handed to this program
    // (the return of the read that brought them) until the picture was written
    // out. Not counted: the time samples spent in the driver before that read,
    // and everything after the write (encoder, network, display).
    std::atomic<uint64_t> age_first_sum_ns{0}, age_last_sum_ns{0};
    std::atomic<uint64_t> age_first_max_ns{0}, age_last_max_ns{0}, age_frames{0};

    void note_age(uint64_t first_ns, uint64_t last_ns) {
        age_first_sum_ns.fetch_add(first_ns, std::memory_order_relaxed);
        age_last_sum_ns.fetch_add(last_ns, std::memory_order_relaxed);
        uint64_t m = age_first_max_ns.load(std::memory_order_relaxed);
        while (m < first_ns && !age_first_max_ns.compare_exchange_weak(m, first_ns, std::memory_order_relaxed)) {}
        m = age_last_max_ns.load(std::memory_order_relaxed);
        while (m < last_ns && !age_last_max_ns.compare_exchange_weak(m, last_ns, std::memory_order_relaxed)) {}
        age_frames.fetch_add(1, std::memory_order_relaxed);
    }

    void print(double fs_iq, double wall_s, double interval_s,
               double proc_samps_per_s) {
        float snap_fm_peak = 0.0f;
        float snap_iq_mag_min = 1e9f;
        float snap_iq_mag_acc = 0.0f;
        float snap_fm_acc = 0.0f;
        uint64_t snap_fm_count = 0;
        uint32_t snap_max_dropout_len = 0;
        {
            std::lock_guard<std::mutex> metrics_guard(rf_metrics_mutex);
            snap_fm_peak = fm_peak;
            snap_iq_mag_min = iq_mag_min;
            snap_iq_mag_acc = iq_mag_acc;
            snap_fm_acc = fm_acc;
            snap_fm_count = fm_count;
            snap_max_dropout_len = max_dropout_len;
            fm_peak = 0.0f;
            iq_mag_min = 1e9f;
            iq_mag_acc = 0.0f;
            fm_acc = 0.0f;
            fm_count = 0;
            max_dropout_len = 0;
        }
        float mean_fm = (snap_fm_count > 0) ?
            (snap_fm_acc / (float)snap_fm_count) : 0.0f;
        float mean_mag = (snap_fm_count > 0) ?
            (snap_iq_mag_acc / (float)snap_fm_count) : 0.0f;
        double freq_offset_hz = (double)mean_fm *
            (fs_iq / (2.0 * M_PI));
        const double ns_to_pct = (interval_s > 0.0) ? (100.0e-9 / interval_s) : 0.0;
        const double rx_pct = (double)t_rx_ns.exchange(0, std::memory_order_relaxed) * ns_to_pct;
        const double fm_pct = (double)t_fm_ns.exchange(0, std::memory_order_relaxed) * ns_to_pct;
        const double decim_pct = (double)t_decim_ns.exchange(0, std::memory_order_relaxed) * ns_to_pct;
        const double pre_pct = (double)t_pre_ns.exchange(0, std::memory_order_relaxed) * ns_to_pct;
        const double ntsc_pct = (double)t_ntsc_ns.exchange(0, std::memory_order_relaxed) * ns_to_pct;
        const uint32_t display_level = display_q_level.load(std::memory_order_relaxed);
        const uint32_t display_high = display_q_high_water.exchange(display_level, std::memory_order_relaxed);
        const uint64_t retunes = retune_count.exchange(0, std::memory_order_relaxed);
        const uint64_t retune_errors = retune_failures.exchange(0, std::memory_order_relaxed);
        const double retune_ms = (double)last_retune_ns.load(std::memory_order_relaxed) * 1.0e-6;
        const uint64_t age_n = age_frames.exchange(0, std::memory_order_relaxed);
        const double age_div = age_n ? 1.0e-6 / (double)age_n : 0.0;
        const double age_first_ms = (double)age_first_sum_ns.exchange(0, std::memory_order_relaxed) * age_div;
        const double age_last_ms = (double)age_last_sum_ns.exchange(0, std::memory_order_relaxed) * age_div;
        const double age_first_max_ms = (double)age_first_max_ns.exchange(0, std::memory_order_relaxed) * 1.0e-6;
        const double age_last_max_ms = (double)age_last_max_ns.exchange(0, std::memory_order_relaxed) * 1.0e-6;

        std::cerr
            << "[diag] wall=" << wall_s << "s  proc=" << proc_samps_per_s / 1e6 << " Msps  "
            << "vid_full=" << queue_full_stalls.exchange(0)
            << "  q_empty=" << queue_empty_stalls.exchange(0)
            << "  video_q=" << current_q_level.load(std::memory_order_relaxed) << "\n"
            << "       load: producer=" << (fm_pct + decim_pct) << "% (fm=" << fm_pct
            << " decim=" << decim_pct << ")  consumer=" << (pre_pct + ntsc_pct)
            << "% (pre=" << pre_pct << " ntsc=" << ntsc_pct << ")  read=" << rx_pct << "%\n"
            << "       lines=" << lines_out.load() << "  frames=" << frames_out.load() 
            << " (" << forced_frames.load() << " forced, " << short_fields.load()
            << " short rejected, " << dropped_frames.load() << " dropped)"
            << "  display_q=" << display_level << "/" << display_high << "  v_sync=" << vsync_like.load() << "\n"
            << "       flywheel=" << fw_lock.load() << "  coasted=" << fw_coasts.load()
            << "  ignored=" << fw_ignored.load() << "\n"
            << "       age: first line " << age_first_ms << " ms (max " << age_first_max_ms
            << ")  last line " << age_last_ms << " ms (max " << age_last_max_ms << ")  pictures=" << age_n << "\n"
            << "       gain=" << rx_gain.load(std::memory_order_relaxed) << " dB  level="
            << (double)rx_level_cdb.load(std::memory_order_relaxed) * 0.01 << " dBFS (--auto_gain)\n"
            << "       clicks/s=" << click_rate.load(std::memory_order_relaxed) << "  channel="
            << (chan_set.load() < 0 ? "-" : chan_set.load() == 0 ? "wide" : chan_set.load() == 1 ? "middle" : "narrow")
            << "  (tenths of a second wide/middle/narrow: " << chan_time[0].load() << "/" << chan_time[1].load()
            << "/" << chan_time[2].load() << ")  clicks repaired=" << clicks.load() << "\n"
            << "       line_udp: sent+=" << line_tx.exchange(0, std::memory_order_relaxed)
            << "  refused+=" << line_tx_fail.exchange(0, std::memory_order_relaxed) << "\n"
            << "       retune+=" << retunes << "  retune_err+=" << retune_errors
            << "  last_retune=" << retune_ms << " ms\n"
            << "       h_ok=" << hsync_ok.load() << "  h_bad=" << hsync_bad.load()
            << "  h_q=" << hsync_quality << "  v_trust=" << vertical_trusted
            << "  drops=" << lock_drops.load() << "  snaps=" << phase_snaps.load()
            << "  dpllE=" << dpll_err << "  level_rej=" << level_rejects.load()
            << "  conceal=" << color_killed_lines.load() << "  held=" << held_lines.load() << "\n"
            << "       FM_peak=" << snap_fm_peak << "  FM_DC=" << mean_fm << " (" << freq_offset_hz / 1e6 << " MHz)\n"
            << "       IQ_mag_min=" << snap_iq_mag_min << "  IQ_mag_avg=" << mean_mag
            << "  max_drop_samps=" << snap_max_dropout_len << "\n"
            << "       SNR=" << snr_db << " dB  white=" << white_lvl << "  sync=" << sync_level << "\n"
            << "       c_lock=" << color_locked << "  fsc_err=" << subcarrier_err_hz << " Hz  c_jitter=" << chroma_jitter << "\n";
        
        // Export telemetry to status file for mpv Diagnostic HUD
        FILE* sf = std::fopen("/dev/shm/quadrf-ntsc-status.tmp", "w");
        const char* final_path = "/dev/shm/quadrf-ntsc-status";
        if (!sf) {
            sf = std::fopen("/tmp/quadrf-ntsc-status.tmp", "w");
            final_path = "/tmp/quadrf-ntsc-status";
        }
        if (sf) {
            float clean_snr = (sync_locked && snr_db > 2.0f && snr_db < 55.0f) ? snr_db : 0.0f;
            std::fprintf(sf,
                "sync_locked=%d\n"
                "vertical_trusted=%d\n"
                "color_locked=%d\n"
                "snr=%.1f\n"
                "freq_offset=%.3f\n"
                "h_ok=%lu\n"
                "h_bad=%lu\n"
                "h_quality=%.3f\n"
                "dpll_err=%.2f\n"
                "fsc_err=%.1f\n"
                "c_jitter=%.3f\n"
                "drops=%lu\n"
                "phase_snaps=%lu\n"
                "level_rejects=%lu\n"
                "concealed_lines=%lu\n"
                "short_fields=%lu\n"
                "lines=%lu\n"
                "frames=%lu\n"
                "sat=%.2f\n"
                "hue=%.1f\n"
                "mono=%d\n"
                "wall=%.1f\n",
                sync_locked,
                vertical_trusted,
                color_locked,
                clean_snr,
                freq_offset_hz / 1e6f,
                (unsigned long)hsync_ok.load(),
                (unsigned long)hsync_bad.load(),
                hsync_quality,
                dpll_err,
                subcarrier_err_hz,
                chroma_jitter,
                (unsigned long)lock_drops.load(),
                (unsigned long)phase_snaps.load(),
                (unsigned long)level_rejects.load(),
                (unsigned long)color_killed_lines.load(),
                (unsigned long)short_fields.load(),
                (unsigned long)lines_out.load(),
                (unsigned long)frames_out.load(),
                curr_sat,
                curr_hue,
                is_mono,
                wall_s
            );
            std::fprintf(sf,
                "age_first_ms=%.2f\n"
                "age_last_ms=%.2f\n"
                "age_first_max_ms=%.2f\n"
                "age_last_max_ms=%.2f\n"
                "rx_gain=%d\n"
                "rx_level_dbfs=%.1f\n",
                age_first_ms, age_last_ms, age_first_max_ms, age_last_max_ms,
                rx_gain.load(std::memory_order_relaxed),
                (double)rx_level_cdb.load(std::memory_order_relaxed) * 0.01);
            std::fclose(sf);
            if (std::strcmp(final_path, "/dev/shm/quadrf-ntsc-status") == 0) {
                std::rename("/dev/shm/quadrf-ntsc-status.tmp", "/dev/shm/quadrf-ntsc-status");
            } else {
                std::rename("/tmp/quadrf-ntsc-status.tmp", "/tmp/quadrf-ntsc-status");
            }
        }
    }
};

// --------------------------
// FM discriminator 
// --------------------------
enum class DiscMode { Ratio, Atan2 };

static inline float fm_disc_ratio_scalar(float I, float Q, float& pI, float& pQ) {
    float cross = pI * Q - pQ * I;
    float dot   = pI * I + pQ * Q;
    pI = I; pQ = Q;
    constexpr float DOT_MIN = 1e-3f;
    if (dot > -DOT_MIN && dot < DOT_MIN) dot = (dot >= 0.0f) ? DOT_MIN : -DOT_MIN;
    float y = cross / dot;
    constexpr float DCLAMP = 5.0f;
    if (y >  DCLAMP) y =  DCLAMP;
    if (y < -DCLAMP) y = -DCLAMP;
    return y;
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static inline float32x4_t vrcp_refine(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    return r;
}

static inline float32x4_t fast_atan2q_f32(float32x4_t y, float32x4_t x) {
    float32x4_t abs_y = vaddq_f32(vabsq_f32(y), vdupq_n_f32(1e-20f));
    uint32x4_t x_gt_0 = vcgtq_f32(x, vdupq_n_f32(0.0f));

    // x > 0: r1 = (x - abs_y) / (x + abs_y), angle1 = pi/4
    float32x4_t num1 = vsubq_f32(x, abs_y);
    float32x4_t den1 = vaddq_f32(x, abs_y);
    float32x4_t angle1 = vdupq_n_f32(0.78539816339f);

    // x <= 0: r2 = (x + abs_y) / (abs_y - x), angle2 = 3pi/4
    float32x4_t num2 = vaddq_f32(x, abs_y);
    float32x4_t den2 = vsubq_f32(abs_y, x);
    float32x4_t angle2 = vdupq_n_f32(2.35619449019f);

    // Branchless selection based on x > 0
    float32x4_t num = vbslq_f32(x_gt_0, num1, num2);
    float32x4_t den = vbslq_f32(x_gt_0, den1, den2);
    float32x4_t base_angle = vbslq_f32(x_gt_0, angle1, angle2);

    // r = num / den (using Newton-Raphson refinement)
    float32x4_t inv_den = vrecpeq_f32(den);
    inv_den = vmulq_f32(inv_den, vrecpsq_f32(den, inv_den));
    inv_den = vmulq_f32(inv_den, vrecpsq_f32(den, inv_den));
    float32x4_t r = vmulq_f32(num, inv_den);

    // angle += (0.1963f * r * r - 0.9817f) * r
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t poly = vmlaq_f32(vdupq_n_f32(-0.9817f), vdupq_n_f32(0.1963f), r2);
    float32x4_t offset = vmulq_f32(poly, r);
    float32x4_t angle = vaddq_f32(base_angle, offset);

    // if y < 0, return -angle
    uint32x4_t y_lt_0 = vcltq_f32(y, vdupq_n_f32(0.0f));
    return vbslq_f32(y_lt_0, vnegq_f32(angle), angle);
}

static inline void fm_disc_atan2_block_neon(std::complex<float>& prev, const std::complex<float>* in, int n, float* out) {
    const float* p = reinterpret_cast<const float*>(in);
    float pI = prev.real(), pQ = prev.imag();
    int i = 0;
    
    float32x4_t prev_I_vec = vdupq_n_f32(pI);
    float32x4_t prev_Q_vec = vdupq_n_f32(pQ);

    for (; i + 4 <= n; i += 4) {
        float32x4x2_t iq = vld2q_f32(p + 2*i);
        float32x4_t I = iq.val[0], Q = iq.val[1];
        float32x4_t Iprev = vextq_f32(prev_I_vec, I, 3);
        float32x4_t Qprev = vextq_f32(prev_Q_vec, Q, 3);
        
        float32x4_t cross = vmlsq_f32(vmulq_f32(Iprev, Q), Qprev, I);
        float32x4_t dot   = vmlaq_f32(vmulq_f32(Iprev, I), Qprev, Q);
        
        float32x4_t y = fast_atan2q_f32(cross, dot);
        vst1q_f32(out + i, y);
        
        prev_I_vec = I;
        prev_Q_vec = Q;
    }
    if (i > 0) {
        pI = vgetq_lane_f32(prev_I_vec, 3);
        pQ = vgetq_lane_f32(prev_Q_vec, 3);
    }
    for (; i < n; i++) {
        float I = in[i].real(), Q = in[i].imag();
        float cross = pI * Q - pQ * I, dot   = pI * I + pQ * Q;
        out[i] = fast_atan2f(cross, dot);
        pI = I; pQ = Q;
    }
    prev = {pI, pQ};
}

static inline void fm_disc_ratio_block_neon(std::complex<float>& prev, const std::complex<float>* in, int n, float* out) {
    const float* p = reinterpret_cast<const float*>(in);
    float pI = prev.real(), pQ = prev.imag();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4x2_t iq = vld2q_f32(p + 2*i);
        float32x4_t I = iq.val[0], Q = iq.val[1];
        float32x4_t Iprev = vextq_f32(vdupq_n_f32(pI), I, 3);
        float32x4_t Qprev = vextq_f32(vdupq_n_f32(pQ), Q, 3);
        float32x4_t cross = vmlsq_f32(vmulq_f32(Iprev, Q), Qprev, I);
        float32x4_t dot   = vmlaq_f32(vmulq_f32(Iprev, I), Qprev, Q);
        constexpr float DOT_MIN = 1e-3f;
        float32x4_t absdot = vabsq_f32(dot);
        absdot = vmaxq_f32(absdot, vdupq_n_f32(DOT_MIN));
        uint32x4_t negmask = vcltq_f32(dot, vdupq_n_f32(0.0f));
        dot = vbslq_f32(negmask, vnegq_f32(absdot), absdot);
        float32x4_t inv = vrcp_refine(dot);
        float32x4_t y = vmulq_f32(cross, inv);
        constexpr float DCLAMP = 5.0f;
        y = vminq_f32(vmaxq_f32(y, vdupq_n_f32(-DCLAMP)), vdupq_n_f32(DCLAMP));
        vst1q_f32(out + i, y);
        pI = vgetq_lane_f32(I, 3);
        pQ = vgetq_lane_f32(Q, 3);
    }
    for (; i < n; i++) {
        float I = in[i].real(), Q = in[i].imag();
        out[i] = fm_disc_ratio_scalar(I, Q, pI, pQ);
    }
    prev = {pI, pQ};
}
#endif

// --low_if: the receiver tuned a quarter of the sample rate beside the channel.
//
// A direct-conversion receiver adds things at fixed places about its tuned
// frequency: an offset at that frequency itself, a mirror image of every
// signal on its other side, and a second harmonic at twice the signal's
// distance. Tuned on the channel, all of them land inside an FM video signal,
// and the discriminator turns each into a ripple whose pitch follows the
// brightness: a herringbone over the flat parts of the picture. They were
// measured 28 to 37 dB under the carrier (ntsc_tone_test.py), and no drive
// level removes them all. Tuned 7.16 MHz beside the channel they fall outside
// the signal, as in a receiver with an intermediate frequency.
//
// Here the signal is brought back onto the channel. What sits at the tuned
// frequency is taken out as the mean of each block, the spectrum is turned by
// a quarter of the sample rate (a multiplication by 1, -j, -1, j, so no
// arithmetic), and a low-pass filter keeps the channel alone.
struct LowIf {
    static constexpr int TAPS = 31;
    static constexpr int CHUNK = 2048;  // samples worked on at a time, so that they stay in the first cache
    int side = 0;                       // +1: the signal sits above the tuned frequency, -1: below, 0: off
    // Three widths of the channel, 0 the widest. A narrower one lets less
    // noise through, which below about 12 dB of carrier to noise decides
    // whether there is a picture at all; it also cuts the outer sidebands of
    // the colour subcarrier (colour 13 % weaker with the narrowest, lettering
    // as sharp), so the widest is used whenever the signal allows.
    static constexpr int SETS = 3;
    float hs[SETS][TAPS];
    float h4s[SETS][TAPS][4];           // each tap four times, for the NEON loop
    double noise_bw[SETS] = {1.0, 1.0, 1.0};   // pass + stop: what noise each lets through, Hz
    int cur = 0;                        // the width in use
    std::vector<float> w;               // I,Q pairs: TAPS-1 kept from the block before, then this block
    unsigned turn = 0;                  // where the turn of four samples stands
    float dc_i = 0.0f, dc_q = 0.0f;
    bool dc_known = false;

    static double bessel_i0(double x) {
        double sum = 1.0, term = 1.0;
        for (int k = 1; k < 40; k++) {
            term *= (x / (2.0 * k)) * (x / (2.0 * k));
            sum += term;
            if (term < 1e-12 * sum) break;
        }
        return sum;
    }

    // A Kaiser-windowed low-pass: flat to pass_hz, down by stop_hz.
    void setup(int side_, double rate, const double* pass, const double* stop) {
        side = side_;
        for (int k = 0; k < SETS; k++) design(k, rate, pass[k], stop[k]);
        std::cerr << "  low_if    = receiver tuned " << rate * 0.25e-6 << " MHz " << (side > 0 ? "below" : "above")
                  << " the channel, " << TAPS << " taps; kept to / gone by:";
        for (int k = 0; k < SETS; k++) std::cerr << "  " << pass[k] * 1e-6 << " / " << stop[k] * 1e-6 << " MHz";
        std::cerr << "\n";
    }

    void design(int set, double rate, double pass_hz, double stop_hz) {
        float* h = hs[set];
        float (*h4)[4] = h4s[set];
        noise_bw[set] = pass_hz + stop_hz;
        const double fc = 0.5 * (pass_hz + stop_hz) / rate;                // half amplitude, cycles a sample
        const double dw = 2.0 * M_PI * (stop_hz - pass_hz) / rate;
        const double att = 7.95 + 2.285 * dw * (TAPS - 1);                 // what this length reaches, dB
        const double beta = att > 50.0 ? 0.1102 * (att - 8.7)
                          : att > 21.0 ? 0.5842 * std::pow(att - 21.0, 0.4) + 0.07886 * (att - 21.0) : 0.0;
        const double mid = 0.5 * (TAPS - 1);
        double sum = 0.0, t[TAPS];
        for (int k = 0; k < TAPS; k++) {
            const double x = k - mid;
            const double sinc = (x == 0.0) ? 2.0 * fc : std::sin(2.0 * M_PI * fc * x) / (M_PI * x);
            const double r = x / mid;
            t[k] = sinc * bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / bessel_i0(beta);
            sum += t[k];
        }
        for (int k = 0; k < TAPS; k++) {
            h[k] = (float)(t[k] / sum);
            h4[k][0] = h4[k][1] = h4[k][2] = h4[k][3] = h[k];
        }
    }

    // In place: n samples as received become n samples on the channel,
    // (TAPS-1)/2 samples late.
    void run(std::complex<float>* x, int n) {
        if (n <= 0) return;
        const float* h = hs[cur];
        const float (*h4)[4] = h4s[cur];
        const size_t keep = (size_t)(TAPS - 1) * 2;
        if (w.empty()) w.assign(keep + (size_t)CHUNK * 2 + 8, 0.0f);
        float* all = reinterpret_cast<float*>(x);

        float si = 0.0f, sq = 0.0f;
        for (int i = 0; i < n; i++) { si += all[2 * i]; sq += all[2 * i + 1]; }
        si /= (float)n; sq /= (float)n;
        if (!dc_known) { dc_i = si; dc_q = sq; dc_known = true; }
        else { dc_i += 0.25f * (si - dc_i); dc_q += 0.25f * (sq - dc_q); }
        const float s = (side > 0) ? 1.0f : -1.0f;
        const float oi = dc_i, oq = dc_q;
        float* d = w.data() + keep;
        const float* p = w.data();

        for (int done = 0; done < n; done += CHUNK) {
            float* in = all + 2 * done;
            const int m = std::min(CHUNK, n - done);

            // Times (-j)^n when the signal sits above, (+j)^n when below.
            auto one = [&](int i) {
                const float I = in[2 * i] - oi, Q = in[2 * i + 1] - oq;
                switch ((turn + (unsigned)i) & 3u) {
                    case 0:  d[2 * i] = I;       d[2 * i + 1] = Q;       break;
                    case 1:  d[2 * i] = s * Q;   d[2 * i + 1] = -s * I;  break;
                    case 2:  d[2 * i] = -I;      d[2 * i + 1] = -Q;      break;
                    default: d[2 * i] = -s * Q;  d[2 * i + 1] = s * I;   break;
                }
            };
            int i = 0;
            while (i < m && ((turn + (unsigned)i) & 3u)) { one(i); i++; }
            for (; i + 4 <= m; i += 4) {
                const float* a = in + 2 * i;
                float* b = d + 2 * i;
                b[0] = a[0] - oi;           b[1] = a[1] - oq;
                b[2] = s * (a[3] - oq);     b[3] = -s * (a[2] - oi);
                b[4] = -(a[4] - oi);        b[5] = -(a[5] - oq);
                b[6] = -s * (a[7] - oq);    b[7] = s * (a[6] - oi);
            }
            while (i < m) { one(i); i++; }
            turn = (turn + (unsigned)m) & 3u;

            i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            // Four samples at a time, the taps spread over four sums each so
            // that the additions do not wait on one another.
            for (; i + 4 <= m; i += 4) {
                const float* q = p + 2 * i;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
                int k = 0;
                for (; k + 4 <= TAPS; k += 4) {
                    const float32x4_t c0 = vld1q_f32(h4[k]), c1 = vld1q_f32(h4[k + 1]);
                    const float32x4_t c2 = vld1q_f32(h4[k + 2]), c3 = vld1q_f32(h4[k + 3]);
                    const float* r = q + 2 * k;
                    const float32x4_t r4 = vld1q_f32(r + 4), r6 = vld1q_f32(r + 6);
                    a0 = vfmaq_f32(a0, c0, vld1q_f32(r));       b0 = vfmaq_f32(b0, c0, r4);
                    a1 = vfmaq_f32(a1, c1, vld1q_f32(r + 2));   b1 = vfmaq_f32(b1, c1, r6);
                    a2 = vfmaq_f32(a2, c2, r4);                 b2 = vfmaq_f32(b2, c2, vld1q_f32(r + 8));
                    a3 = vfmaq_f32(a3, c3, r6);                 b3 = vfmaq_f32(b3, c3, vld1q_f32(r + 10));
                }
                for (; k < TAPS; k++) {
                    const float32x4_t c = vld1q_f32(h4[k]);
                    a0 = vfmaq_f32(a0, c, vld1q_f32(q + 2 * k));
                    b0 = vfmaq_f32(b0, c, vld1q_f32(q + 2 * k + 4));
                }
                vst1q_f32(in + 2 * i, vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                vst1q_f32(in + 2 * i + 4, vaddq_f32(vaddq_f32(b0, b1), vaddq_f32(b2, b3)));
            }
#endif
            for (; i < m; i++) {
                const float* q = p + 2 * i;
                float ai = 0.0f, aq = 0.0f;
                for (int k = 0; k < TAPS; k++) { ai += h[k] * q[2 * k]; aq += h[k] * q[2 * k + 1]; }
                in[2 * i] = ai; in[2 * i + 1] = aq;
            }
            std::memmove(w.data(), w.data() + (size_t)m * 2, keep * sizeof(float));
        }
    }
};

// Click repair, on the discriminator's output before anything filters it.
//
// When noise momentarily outweighs the carrier, the phase can slip a whole
// turn: the discriminator puts out a spike a few samples long whose area is
// 2 pi, and on the picture that is a short black or white dash, the sparkle of
// a weak FM signal. Ordinary noise makes spikes just as tall, but those come
// in pairs, up then down, with no area, and the filters after this average
// them away; taking one half of such a pair out would leave the other as a
// dash of its own (tried: the picture got worse). So a click is told by its
// area: the sum of WIN samples against the average of the WIN before and the
// WIN after. A step in brightness gives at most 2.6 there, a click 6.3. The
// samples of a click are replaced by a straight line between its neighbours.
struct ClickRepair {
    float area = 4.2f;                  // rad: more than this over WIN samples, against both sides, is a click
    static constexpr int WIN = 5;
    static constexpr int GUARD = 1;     // samples either side replaced with it
    static constexpr float TALL = 1.0f; // rad: a click has at least one sample this tall; only those are looked at
    uint64_t repaired = 0;

    static inline float sum(const float* d, int a) {
        float s = 0.0f;
        for (int k = 0; k < WIN; k++) s += d[a + k];
        return s;
    }

    // Returns the number of clicks repaired. Clicks within three windows of
    // either end of the block are left (a block is 65536 samples).
    int run(float* d, int n) {
        int fixed = 0;
        const int lo = 3 * WIN, hi = n - 3 * WIN;
        int i = lo;
        while (i < hi) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            // Sixteen at a time while nothing is tall: nearly always.
            const float32x4_t vt = vdupq_n_f32(TALL);
            while (i + 16 <= hi) {
                const uint32x4_t m = vorrq_u32(
                    vorrq_u32(vcagtq_f32(vld1q_f32(d + i), vt), vcagtq_f32(vld1q_f32(d + i + 4), vt)),
                    vorrq_u32(vcagtq_f32(vld1q_f32(d + i + 8), vt), vcagtq_f32(vld1q_f32(d + i + 12), vt)));
                if (vmaxvq_u32(m)) break;
                i += 16;
            }
            if (i >= hi) break;
#endif
            if (std::fabs(d[i]) <= TALL) { i++; continue; }
            // The window holding this sample that stands out most from its sides.
            int best = -1;
            float best_e = 0.0f;
            for (int a = i - WIN + 1; a <= i; a++) {
                const float e = sum(d, a) - 0.5f * (sum(d, a - WIN) + sum(d, a + WIN));
                if (std::fabs(e) > std::fabs(best_e)) { best_e = e; best = a; }
            }
            if (best >= 0 && std::fabs(best_e) > area) {
                const int a = best - GUARD, b = best + WIN - 1 + GUARD;
                const float left = 0.5f * (d[a - 1] + d[a - 2]);
                const float right = 0.5f * (d[b + 1] + d[b + 2]);
                const float step = (right - left) / (float)(b - a + 2);
                for (int j = a; j <= b; j++) d[j] = left + step * (float)(j - a + 1);
                fixed++;
                i = b + 1;
            } else {
                i++;
            }
        }
        repaired += (uint64_t)fixed;
        return fixed;
    }
};

static inline void fm_disc_block(std::complex<float>& prev, const std::complex<float>* in, int n, float* out, DiscMode mode) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (mode == DiscMode::Atan2) fm_disc_atan2_block_neon(prev, in, n, out);
    else fm_disc_ratio_block_neon(prev, in, n, out);
#else
    float pI = prev.real(), pQ = prev.imag();
    if (mode == DiscMode::Atan2) {
        for (int i = 0; i < n; i++) {
            float I = in[i].real(), Q = in[i].imag();
            out[i] = fast_atan2f(pI * Q - pQ * I, pI * I + pQ * Q);
            pI = I; pQ = Q;
        }
    } else {
        for (int i = 0; i < n; i++) out[i] = fm_disc_ratio_scalar(in[i].real(), in[i].imag(), pI, pQ);
    }
    prev = {pI, pQ};
#endif
}

// --------------------------
// Decimator & De-emphasis
// --------------------------
struct FastDecim2 {
    static constexpr int HIST = 10; 
    std::vector<float> buf;
    float hist[HIST];

    FastDecim2() { std::memset(hist, 0, sizeof(hist)); buf.reserve(131072); }

    void reset() { std::memset(hist, 0, sizeof(hist)); }

    int process_block(const float* in, int n, float* out) {
        if (n == 0) return 0;
        buf.resize(n + HIST + 32);
        std::memcpy(buf.data(), hist, HIST * sizeof(float));
        std::memcpy(buf.data() + HIST, in, n * sizeof(float));
        std::memset(buf.data() + HIST + n, 0, 32 * sizeof(float));

        int pairs = n / 2;
        const float* p = buf.data();
        int i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        const float32x4_t c5 = vdupq_n_f32(0.5f);
        const float32x4_t c4 = vdupq_n_f32(0.302f);
        const float32x4_t c2 = vdupq_n_f32(-0.076f);
        const float32x4_t c0 = vdupq_n_f32(0.024f);
        for (; i + 4 <= pairs; i += 4) {
            float32x4x2_t v0 = vld2q_f32(p);
            float32x4x2_t v1 = vld2q_f32(p + 8);
            float32x4_t e2 = vld1q_f32(p + 16);

            float32x4_t e0 = v0.val[0];
            float32x4_t e1 = v1.val[0];
            float32x4_t o0 = v0.val[1];
            float32x4_t o1 = v1.val[1];

            float32x4_t t0  = e0;
            float32x4_t t2  = vextq_f32(e0, e1, 1);
            float32x4_t t4  = vextq_f32(e0, e1, 2);
            float32x4_t t6  = vextq_f32(e0, e1, 3);
            float32x4_t t8  = e1;
            float32x4_t t10 = vextq_f32(e1, e2, 1);
            float32x4_t t5  = vextq_f32(o0, o1, 2);

            float32x4_t y = vmulq_f32(t5, c5);
            y = vmlaq_f32(y, vaddq_f32(t4, t6), c4);
            y = vmlaq_f32(y, vaddq_f32(t2, t8), c2);
            y = vmlaq_f32(y, vaddq_f32(t0, t10), c0);
            vst1q_f32(out + i, y);
            p += 8;
        }
#endif
        for (; i < pairs; i++) {
            out[i] = 0.5f * p[5] + 0.302f * (p[4] + p[6]) - 0.076f * (p[2] + p[8]) + 0.024f * (p[0] + p[10]);
            p += 2;
        }
        std::memcpy(hist, in + n - HIST, HIST * sizeof(float));
        return pairs;
    }
};

struct DeemphasisCCIR405 {
    float b0 = 1.0f, b1 = 0.0f, a1 = 0.0f;
    float x1 = 0.0f, y1 = 0.0f;

    DeemphasisCCIR405(double fs) {
        constexpr double tau_z = 0.85084e-6; 
        constexpr double tau_p = 0.18188e-6; 
        double alpha_z = 2.0 * tau_p * fs; 
        double alpha_p = 2.0 * tau_z * fs;
        b0 = (float)((1.0 + alpha_z) / (1.0 + alpha_p));
        b1 = (float)((1.0 - alpha_z) / (1.0 + alpha_p));
        a1 = (float)((1.0 - alpha_p) / (1.0 + alpha_p));
    }
    inline float step(float x) {
        float y = b0 * x + b1 * x1 - a1 * y1;
        x1 = x; y1 = y;
        return y;
    }
};

// --------------------------
// DPLL
// --------------------------
// --------------------------
// DPLL
struct LineDpll {
    Diag* diag = nullptr;
    VideoTiming t;

    int hsync_min = 20;
    int hsync_max = 100;
    float falling_phi = 0.0f;

    // The known-good fast decoder's conservative loop gains. Large phase
    // discontinuities are handled by the qualified reacquisition path below,
    // so the ordinary flywheel need not chase them (or active-video edges).
    float Kp = 0.005f;
    float Ki = 0.00001f;

    float N_est;
    float N_min;
    float N_max;

    float phi = 0.0f;
    float phase_inc = 0.0f;
    IIR1 lp_signal;
    float boxcar[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float boxcar_sum = 0.0f;
    uint32_t boxcar_rebase = 0;
    int box_idx = 0;

    float sync_tip = -0.5f;
    float blank_level = 0.0f;
    float white_peak = 0.7f;
    float slice_thr = -0.25f;
    float slice_hyst = 0.05f;
    float min_pulse_s = 0.0f;
    bool initial_dc_set = false;
    int back_porch_samps = 0;
    float back_porch_acc = 0.0f;
    bool back_porch_active = false;

    uint64_t total_samples = 0;
    uint64_t last_hsync_candidate_sample = 0;
    int hsync_period_run = 0;

    bool in_sync = false;
    int sync_width = 0, last_sync_width = 0;
    int samples_in_line = 0, bad_syncs_in_a_row = 0, vsync_integrator = 0;
    
    int missed_syncs = 0;
    bool sync_seen_this_line = false;
    int hsync_events_this_line = 0;
    bool is_locked = false;
    int lines_locked = 0;
    float hsync_quality = 0.0f;
    bool precise_hsync_this_line = false;
    bool last_line_phase_good = false;
    int phase_recovery_lines = 0;

    int cur_frame_h_ok = 0;
    int cur_frame_h_bad = 0;
    int cur_frame_missed = 0;
    int cur_frame_v_half = 0;

    // The start of a signal, kept until its levels have been measured: looked
    // at every 8 lines, given up on (and guessed) after 32.
    static constexpr int ACQ_STEP = 8 * 910, ACQ_MAX = 4 * ACQ_STEP;
    float acq[ACQ_MAX];
    int acq_n = 0;

    static constexpr int BUF_CAP  = 4096;
    static constexpr int BUF_MASK = BUF_CAP - 1;
    alignas(64) float buf[BUF_CAP];
    int head = 0, write_idx = 0;

    LineDpll(Diag* d, const VideoTiming& timing, float fs_vid_hz)
        : diag(d), t(timing) {
        N_min = (float)t.samp_per_line * 0.95f;
        N_max = (float)t.samp_per_line * 1.05f;

        const float fs = (fs_vid_hz > 1.0f) ? fs_vid_hz : (float)FS_VID_DEFAULT;
        lp_signal.set_a(1.0f - std::exp(-2.0f * (float)M_PI * 500.0e3f / fs));
        reset_signal();
    }

    inline void set_gains(float kp, float ki) { Kp = kp; Ki = ki; }

    // The sync tip and blanking levels of a signal not yet locked to, from the
    // acq_n samples gathered. The sync tip is the lowest level there is. A
    // threshold a little above it, an eighth of the way to the brightest level,
    // is inside every sync pulse whatever the picture; the runs under it that
    // are as long as a line sync are line syncs, and what follows each of them
    // is the back porch, which is at blanking. With too few such pulses (a
    // vertical interval, or no signal) nothing is set, unless `anyway`: then
    // blanking is taken as 2/7 of the way from the tip to the brightest level.
    bool measure_first_levels(bool anyway) {
        const int n = acq_n;
        if (n < 2 * t.samp_per_line) return false;
        std::vector<float> sorted(acq, acq + n);
        const size_t lo_at = (size_t)(0.01 * n), hi_at = (size_t)(0.995 * n);
        std::nth_element(sorted.begin(), sorted.begin() + lo_at, sorted.end());
        const float lowest = sorted[lo_at];
        std::nth_element(sorted.begin(), sorted.begin() + hi_at, sorted.end());
        const float highest = sorted[hi_at];
        const float span = highest - lowest;
        if (span >= 0.15f) {
            const float thr = lowest + 0.125f * span;
            const int w_min = (int)(0.6f * (float)t.sync_samp), w_max = (int)(1.5f * (float)t.sync_samp);
            std::vector<float> tips, porches;
            for (int i = 0; i < n;) {
                if (acq[i] >= thr) { i++; continue; }
                int j = i;
                while (j < n && acq[j] < thr) j++;
                const int w = j - i;
                if (w >= w_min && w <= w_max && j + 30 < n) {
                    float tip = 0.0f, porch = 0.0f;
                    for (int k = i + w / 4; k < i + w - w / 4; k++) tip += acq[k];
                    for (int k = j + 10; k < j + 30; k++) porch += acq[k];
                    tips.push_back(tip / (float)(w - w / 4 - w / 4));
                    porches.push_back(porch / 20.0f);
                }
                i = j;
            }
            if (tips.size() >= 3) {
                std::nth_element(tips.begin(), tips.begin() + tips.size() / 2, tips.end());
                std::nth_element(porches.begin(), porches.begin() + porches.size() / 2, porches.end());
                const float tip = tips[tips.size() / 2], porch = porches[porches.size() / 2];
                if (porch - tip >= 0.08f) {
                    sync_tip = std::clamp(tip, -1.40f, 0.10f);
                    blank_level = std::clamp(porch, sync_tip + 0.08f, 0.50f);
                    white_peak = std::clamp(std::max(highest, blank_level + 2.0f * (porch - tip)), 0.20f, 2.00f);
                    return true;
                }
            }
        }
        if (!anyway) return false;
        sync_tip = std::clamp(lowest, -1.40f, 0.00f);
        blank_level = std::clamp(lowest + span * (2.0f / 7.0f), sync_tip + 0.08f, 0.50f);
        white_peak = std::clamp(highest, 0.40f, 1.80f);
        return true;
    }

    inline void update_slice_levels() {
        float sync_depth = std::clamp(blank_level - sync_tip, 0.20f, 0.70f);
        slice_thr = sync_tip + sync_depth * 0.50f;
        slice_hyst = sync_depth * 0.12f;
    }

    void reset_signal() {
        falling_phi = 0.0f;
        next_start_frac = 0.0f;
        acq_n = 0;
        N_est = (float)t.samp_per_line;
        phase_inc = 1.0f / N_est;
        phi = 0.0f;
        lp_signal.y = 0.0f;
        std::memset(boxcar, 0, sizeof(boxcar));
        boxcar_sum = 0.0f;
        boxcar_rebase = 0;
        box_idx = 0;

        sync_tip = -0.5f;
        blank_level = 0.0f;
        white_peak = 0.7f;
        min_pulse_s = 0.0f;
        initial_dc_set = false;
        back_porch_samps = 0;
        back_porch_acc = 0.0f;
        back_porch_active = false;
        update_slice_levels();

        total_samples = 0;
        last_hsync_candidate_sample = 0;
        hsync_period_run = 0;
        in_sync = false;
        sync_width = 0;
        last_sync_width = 0;
        samples_in_line = 0;
        bad_syncs_in_a_row = 0;
        vsync_integrator = 0;
        missed_syncs = 0;
        sync_seen_this_line = false;
        hsync_events_this_line = 0;
        is_locked = false;
        lines_locked = 0;
        hsync_quality = 0.0f;
        precise_hsync_this_line = false;
        last_line_phase_good = false;
        phase_recovery_lines = 0;
        cur_frame_h_ok = 0;
        cur_frame_h_bad = 0;
        cur_frame_missed = 0;
        cur_frame_v_half = 0;
        head = 0;
        write_idx = 0;
        std::memset(buf, 0, sizeof(buf));

        if (diag) {
            diag->lock = 0;
            diag->sync_locked = 0;
            diag->vertical_trusted = 0;
            diag->color_locked = 0;
            diag->dpll_err = 0.0f;
            diag->hsync_quality = 0.0f;
        }
    }

    // A line is handed out from a whole sample on, but it really begins (the
    // timing loop's phase passes zero) somewhere before that sample. start_frac
    // says how far before, in samples, 0 up to 1, for the line handed out.
    // Without it every line sits up to a sample off sideways, differently from
    // the next one.
    float next_start_frac = 0.0f;

    // Where in the line the vertical sync began: the timing loop's phase at
    // the leading edge of its first broad pulse, 0 up to 1. In an interlaced
    // signal the two fields begin half a line apart, so this alternates
    // between about 0 and about 0.5; it says which field is which.
    float vsync_run_phi = 0.0f, vsync_phi = 0.0f;

    inline float take_start_frac() {
        const float mine = next_start_frac;
        next_start_frac = std::clamp(phi * N_est, 0.0f, 0.999f);   // phi is what is left after the wrap
        return mine;
    }

    inline bool push(float x_in, float* out_line, bool& is_vsync, int& orig_len, float& start_frac) {
        is_vsync = false;
        bool emit = false;

        total_samples++;
        buf[write_idx] = x_in;
        write_idx = (write_idx + 1) & BUF_MASK;
        samples_in_line++; 

        // 4-sample boxcar filter: exact null at 3.579545 MHz (fs / 4) to eliminate color burst.
        // Maintain a running sum instead of loading and summing all four taps for every sample.
        boxcar_sum += x_in - boxcar[box_idx];
        boxcar[box_idx] = x_in;
        box_idx = (box_idx + 1) & 3;
        // Periodic rebasing prevents an indefinitely accumulated floating-point error.
        if ((++boxcar_rebase & 4095u) == 0u) {
            boxcar_sum = boxcar[0] + boxcar[1] + boxcar[2] + boxcar[3];
        }
        float x_notch = 0.25f * boxcar_sum;
        float s = lp_signal.step(x_notch);

        if (!initial_dc_set) {
            // The first levels, from a stretch of signal looked at as a whole
            // (measure_first_levels). They used to be the lowest and highest
            // sample of the first line, which put "blanking" up in the picture:
            // the slicer then cut through picture content and found few real
            // syncs until the levels had leaked down, half a second later.
            if (acq_n < ACQ_MAX) acq[acq_n++] = s;
            if (acq_n % ACQ_STEP == 0 && (measure_first_levels(false) || acq_n >= ACQ_MAX)) {
                if (acq_n >= ACQ_MAX) measure_first_levels(true);
                initial_dc_set = true;
                acq_n = 0;
                update_slice_levels();
            }
            phi += phase_inc;
            if (phi >= 1.0f) {
                phi -= 1.0f;
                start_frac = take_start_frac();
                emit = true;
                orig_len = samples_in_line;
                samples_in_line = 0;
                int max_copy = std::min(orig_len, t.samp_per_line);
                int part1 = std::min(max_copy, BUF_CAP - head);
                std::memcpy(out_line, &buf[head], part1 * sizeof(float));
                if (max_copy > part1) std::memcpy(out_line + part1, &buf[0], (max_copy - part1) * sizeof(float));
                head = (head + orig_len) & BUF_MASK;
            }
            return emit;
        }

        // Standard EIA-170 NTSC 50% sync-to-blanking slicing:
        // Sync tip = -40 IRE, Blanking = 0 IRE. Slicing at 50% = -20 IRE.
        // Independent of scene video content / active video brightness.
        if (!in_sync && s < (slice_thr - slice_hyst)) {
            in_sync = true;
            sync_width = 0;
            falling_phi = phi; 
            min_pulse_s = s;
            // A new threshold crossing invalidates any unfinished porch
            // measurement. Only a subsequently accepted H-sync may restart it.
            back_porch_active = false;
        } else if (in_sync) {
            if (s < min_pulse_s) min_pulse_s = s;
            if (s > (slice_thr + slice_hyst) || sync_width > 450) {
                in_sync = false;
                last_sync_width = sync_width;
                const int vs_min = std::max(3 * t.sync_samp, 50);
                const int vs_max = std::max(10 * t.sync_samp, vs_min + 1);
                const bool is_vertical_pulse =
                    last_sync_width >= vs_min && last_sync_width <= vs_max;

                // Pulse classes scale with the selected video sample rate. The
                // user bounds remain an additional constraint, but equalizing
                // pulses and dark active picture may never steer the line PLL.
                const int genuine_h_min = std::max(
                    hsync_min, (int)std::llround(0.70 * (double)t.sync_samp));
                const int genuine_h_max = std::min(
                    hsync_max, (int)std::llround(1.42 * (double)t.sync_samp));
                const int equalizing_min = std::max(
                    1, (int)std::llround(0.27 * (double)t.sync_samp));
                const int equalizing_max = std::max(
                    equalizing_min, (int)std::llround(0.70 * (double)t.sync_samp));
                const bool is_genuine_hsync = genuine_h_min <= genuine_h_max &&
                    last_sync_width >= genuine_h_min && last_sync_width <= genuine_h_max;
                const bool is_equalizing = last_sync_width >= equalizing_min &&
                    last_sync_width < genuine_h_min && last_sync_width <= equalizing_max;

                bool accepted_hsync = false;
                bool phase_snap = false;
                float samp_err = 0.0f;

                if (is_genuine_hsync) {
                    const uint64_t falling_edge_sample =
                        total_samples - (uint64_t)last_sync_width;
                    bool period_consistent = false;
                    if (last_hsync_candidate_sample > 0) {
                        const uint64_t delta_s =
                            falling_edge_sample - last_hsync_candidate_sample;
                        const float period_lo = N_est * 0.96f;
                        const float period_hi = N_est * 1.04f;
                        period_consistent = (float)delta_s >= period_lo &&
                                            (float)delta_s <= period_hi;
                        if (period_consistent) {
                            hsync_period_run = std::min(hsync_period_run + 1, 1000);
                            if (!is_locked) {
                                N_est = 0.85f * N_est + 0.15f * (float)delta_s;
                            } else {
                                N_est += 0.002f * ((float)delta_s - N_est);
                            }
                            N_est = std::clamp(N_est, N_min, N_max);
                        } else {
                            hsync_period_run = 1;
                        }
                    } else {
                        hsync_period_run = 1;
                    }
                    last_hsync_candidate_sample = falling_edge_sample;

                    float phase_err = falling_phi;
                    if (phase_err > 0.5f) phase_err -= 1.0f;
                    samp_err = phase_err * N_est;

                    if (!is_locked) {
                        // Two line-period-consistent pulses establish cadence;
                        // then phase acquisition takes only a few more lines.
                        if (hsync_period_run >= 2) {
                            phi = (float)last_sync_width / N_est;
                            accepted_hsync = true;
                            phase_snap = true;
                            lines_locked = std::min(lines_locked + 1, 1000000);
                            if (lines_locked >= 5) is_locked = true;
                        }
                    } else if (std::fabs(samp_err) < 40.0f) {
                        // Normal tracking uses the conservative known-good
                        // gains. The integral term never gets silently boosted.
                        N_est += Ki * samp_err;
                        N_est = std::clamp(N_est, N_min, N_max);
                        phi -= Kp * phase_err;
                        accepted_hsync = true;
                        precise_hsync_this_line = true;
                        lines_locked = std::min(lines_locked + 1, 1000000);
                    } else if (period_consistent && hsync_period_run >= 3) {
                        // A real input sample insertion/deletion shifts all
                        // following H-sync edges. Require two good periods after
                        // the shift before snapping to that new phase; an
                        // isolated picture edge cannot pull the raster sideways.
                        phi = (float)last_sync_width / N_est;
                        accepted_hsync = true;
                        phase_snap = true;
                        phase_recovery_lines = 1;
                        if (diag) diag->phase_snaps++;
                    } else {
                        bad_syncs_in_a_row++;
                        cur_frame_h_bad++;
                        if (diag) {
                            diag->hsync_bad++;
                            diag->dpll_err = samp_err;
                        }
                    }

                    if (accepted_hsync) {
                        bad_syncs_in_a_row = 0;
                        missed_syncs = 0;
                        sync_seen_this_line = true;
                        hsync_events_this_line++;
                        cur_frame_h_ok++;
                        if (phase_snap) {
                            // Acquisition and recovery output may contain the
                            // old buffer boundary for a few lines. Keep those
                            // lines out of video-level and chroma tracking.
                            phase_recovery_lines = std::max(phase_recovery_lines, 1);
                        }
                        if (diag) {
                            diag->hsync_ok++;
                            diag->lock = is_locked ? 1 : 0;
                            diag->dpll_err = samp_err;
                        }

                        // Only a phase-credible horizontal pulse owns the sync
                        // tip and the following back-porch measurement.
                        const float clamped_tip =
                            std::clamp(min_pulse_s, -1.40f, 0.10f);
                        sync_tip = 0.98f * sync_tip + 0.02f * clamped_tip;
                        back_porch_samps = 0;
                        back_porch_acc = 0.0f;
                        back_porch_active = true;
                        update_slice_levels();
                    }
                } else if (is_equalizing && is_locked) {
                    // Equalizing pulses maintain the flywheel through VBI but
                    // never change phase or adaptive slicing levels.
                    float phase_err = falling_phi;
                    if (phase_err > 0.5f) phase_err -= 1.0f;
                    float half_err = falling_phi - 0.5f;
                    if (half_err > 0.5f) half_err -= 1.0f;
                    else if (half_err < -0.5f) half_err += 1.0f;
                    if (std::fabs(phase_err * N_est) < 100.0f ||
                        std::fabs(half_err * N_est) < 100.0f) {
                        sync_seen_this_line = true;
                        bad_syncs_in_a_row = 0;
                        cur_frame_v_half++;
                    }
                }

                if (is_vertical_pulse) {
                    // Vertical serration pulse: mark sync seen!
                    sync_seen_this_line = true;
                    bad_syncs_in_a_row = 0;
                    if (vsync_integrator == 0) vsync_run_phi = falling_phi;
                    vsync_integrator++;
                    // A broad vertical pulse is also safe evidence for the
                    // bottom of sync, but there is no horizontal back porch.
                    const float clamped_tip =
                        std::clamp(min_pulse_s, -1.40f, 0.10f);
                    sync_tip = 0.99f * sync_tip + 0.01f * clamped_tip;
                    update_slice_levels();
                } else {
                    vsync_integrator = 0; 
                }

                if (vsync_integrator == 2) {
                    is_vsync = true;
                    vsync_phi = vsync_run_phi;
                    vsync_integrator = 3; 
                    if (diag) diag->vsync_like++;
                }

                // N_est can only change while handling a completed sync pulse.
                // Cache its reciprocal so the 14.3 Msps hot path does no division.
                phase_inc = 1.0f / N_est;
            }
        }

        if (in_sync) {
            sync_width++;
        } else if (back_porch_active) {
            // Measure blanking level on the back porch (breezeway, 10..30 samples after sync rising edge)
            back_porch_samps++;
            if (back_porch_samps >= 10 && back_porch_samps <= 30) {
                back_porch_acc += s;
                if (back_porch_samps == 30) {
                    float bp_mean = back_porch_acc * (1.0f / 21.0f);
                    blank_level = 0.98f * blank_level + 0.02f * bp_mean;
                    back_porch_active = false;
                    update_slice_levels();
                }
            }
        } else {
            if (s > white_peak) {
                float clamped_white = std::min(s, 2.00f);
                white_peak = 0.98f * white_peak + 0.02f * clamped_white;
            }
        }

        phi += phase_inc;

        if (phi >= 1.0f) {
            phi -= 1.0f;
            start_frac = take_start_frac();

            // Adaptive leak rates: very slow when stably locked, faster when hunting
            float leak = (is_locked && lines_locked > 100) ? 0.00001f : (is_locked ? 0.00005f : 0.0002f);
            sync_tip += leak;
            blank_level -= leak;
            white_peak -= leak;
            sync_tip = std::clamp(sync_tip, -1.40f, 0.00f);
            blank_level = std::clamp(blank_level, -0.70f, 0.50f);
            white_peak = std::clamp(white_peak, 0.20f, 2.00f);
            update_slice_levels();
            
            // With nothing to lock to, the line length is whatever chance
            // pulses last made it; let it come back to the standard's, so that
            // pictures of static keep coming at the usual rate.
            if (!is_locked) {
                N_est += 0.02f * ((float)t.samp_per_line - N_est);
                phase_inc = 1.0f / N_est;
            }

            if (!sync_seen_this_line) {
                missed_syncs++;
                cur_frame_missed++;
                // NTSC's equalizing/vertical interval fits inside this
                // flywheel. A longer absence should reacquire from qualified
                // periodic H-sync instead of preserving a false phase.
                if (missed_syncs > 20) {
                    missed_syncs = 0;
                    is_locked = false;
                    lines_locked = 0;
                    hsync_period_run = 0;
                    last_hsync_candidate_sample = 0;
                    phase_recovery_lines = 1;
                    if (diag) {
                        diag->lock = 0;
                        diag->lock_drops++;
                        diag->dpll_err = 0.0f;
                    }
                }
            } else {
                missed_syncs = 0;
            }
            sync_seen_this_line = false;

            // A real NTSC signal supplies one phase-consistent horizontal sync
            // per generated line (apart from the short vertical interval).
            // Random FM/static can satisfy the pulse-width slicer often enough
            // to set is_locked, but only on a minority of lines.  This leaky
            // confidence therefore distinguishes usable timing from noise
            // without imposing an RF-amplitude or SNR threshold.
            constexpr float HSYNC_QUALITY_ALPHA = 1.0f / 64.0f;
            const float quality_sample = (hsync_events_this_line == 1) ? 1.0f : 0.0f;
            hsync_quality += HSYNC_QUALITY_ALPHA * (quality_sample - hsync_quality);
            last_line_phase_good = is_locked && hsync_events_this_line == 1 &&
                                   precise_hsync_this_line && phase_recovery_lines == 0;
            hsync_events_this_line = 0;
            precise_hsync_this_line = false;
            if (phase_recovery_lines > 0) phase_recovery_lines--;
            if (diag) diag->hsync_quality = hsync_quality;

            emit = true;
            orig_len = samples_in_line;
            samples_in_line = 0; 

            int max_copy = std::min(orig_len, t.samp_per_line);
            int part1 = std::min(max_copy, BUF_CAP - head);
            std::memcpy(out_line, &buf[head], part1 * sizeof(float));
            if (max_copy > part1) std::memcpy(out_line + part1, &buf[0], (max_copy - part1) * sizeof(float));
            
            float pad_val = (max_copy > 0) ? out_line[max_copy - 1] : 0.0f;
            for (int i = max_copy; i < t.samp_per_line; i++) out_line[i] = pad_val;

            head = (head + orig_len) & BUF_MASK;

            if (diag) {
                diag->dpll_n_est = N_est;
                diag->sync_thr = slice_thr;
                diag->dpll_tip = sync_tip;
                diag->dpll_peak = blank_level;
                diag->hsync_w = last_sync_width;
                diag->lines_out++;
            }
        }
        return emit;
    }
};

// --------------------------
// Line stream (--line_udp): each picture line the moment it is decoded
// --------------------------
// A picture sent whole has to wait for its last line: the top line is then a
// field (16.7 ms) old before anything leaves. Sent a line at a time and not
// compressed, a line leaves about as soon as its samples have arrived, and a
// lost datagram costs one line. About 150 Mbit/s: for a wired or otherwise
// roomy link between the receiver and the viewer.
//
// One UDP datagram per line, all integers little-endian:
//   0  4  magic "QRFL". The first byte, 0x51, cannot begin an RTP packet
//         (0x80..0xBF), so a viewer can take both on one port.
//   4  1  version, 1
//   5  1  type: 0 a picture line, 1 the end of a field (no payload)
//   6  1  pixel format: 0 = Y0 U Y1 V (4:2:2), 8 bits, studio range, BT.601
//   7  1  flags: bit 0 line sync locked, bit 1 vertical sync trusted,
//         bit 2 colour decoded, bit 3 line repeated from the one above,
//         bit 4 field parity known, bit 5 (with bit 4) the lower field
//   8  4  seq: one more with every datagram, to count losses
//  12  4  field: one more with every field
//  16  2  row: 0 is the top line; in an end-of-field datagram, the rows sent
//  18  2  width: pixels in the payload (640)
//  20  2  rows: the rows of a whole field (240)
//  22  2  age: from the line's samples reaching this program to this datagram
//         being sent, in units of 10 microseconds (65535 = that or more)
//  24  .. width * 2 bytes of pixels (type 0)
// A field's lines carry the same field number. Its end is told twice over: by
// the end-of-field datagram, and by the next line's new field number.
struct LineSender {
    static constexpr int HEADER = 24;
    static constexpr int FIELD_ROWS = OUT_H / 2;
    enum : uint8_t { F_SYNC = 1, F_VERTICAL = 2, F_COLOUR = 4, F_REPEATED = 8, F_PARITY = 16, F_LOWER = 32 };

    int fd = -1;
    uint32_t seq = 0, field = 0;
    Diag* diag = nullptr;
    uint8_t pkt[HEADER + OUT_W * 2];

    static void put16(uint8_t* p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
    static void put32(uint8_t* p, uint32_t v) { put16(p, v); put16(p + 2, v >> 16); }

    // dest: host or host:port
    bool open(const std::string& dest, std::string& err) {
        std::string host = dest, port = "5600";
        size_t colon = dest.rfind(':');
        if (colon != std::string::npos) { host = dest.substr(0, colon); port = dest.substr(colon + 1); }
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        int rc = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
        if (rc != 0 || !res) { err = ::gai_strerror(rc); return false; }
        fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        bool ok = fd >= 0 && ::connect(fd, res->ai_addr, res->ai_addrlen) == 0;
        ::freeaddrinfo(res);
        if (!ok) { err = std::strerror(errno); if (fd >= 0) ::close(fd); fd = -1; return false; }
        int buf = 4 << 20;   // room for the burst of lines one block of samples yields
        ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
        std::memcpy(pkt, "QRFL", 4);
        pkt[4] = 1;
        pkt[6] = 0;
        put16(pkt + 18, OUT_W);
        put16(pkt + 20, FIELD_ROWS);
        return true;
    }

    inline void send(uint8_t type, uint8_t flags, int row, uint64_t arrival_ns, const uint8_t* pixels) {
        if (fd < 0) return;
        pkt[5] = type;
        pkt[7] = flags;
        put32(pkt + 8, seq++);
        put32(pkt + 12, field);
        put16(pkt + 16, (uint32_t)row);
        uint64_t age = arrival_ns ? (now_ns() - arrival_ns) / 10000u : 65535u;
        put16(pkt + 22, (uint32_t)std::min<uint64_t>(age, 65535u));
        size_t len = HEADER;
        if (pixels) { std::memcpy(pkt + HEADER, pixels, (size_t)OUT_W * 2); len += (size_t)OUT_W * 2; }
        // Never wait for the network: a datagram that does not fit is a lost line.
        ssize_t w = ::send(fd, pkt, len, MSG_DONTWAIT);
        if (diag) (w == (ssize_t)len ? diag->line_tx : diag->line_tx_fail).fetch_add(1, std::memory_order_relaxed);
    }

    void line(int row, uint8_t flags, uint64_t arrival_ns, const uint8_t* pixels) { send(0, flags, row, arrival_ns, pixels); }
    void end_field(int rows_sent, uint8_t flags, uint64_t arrival_ns) {
        send(1, flags, rows_sent, arrival_ns, nullptr);
        field++;
    }
};

// --------------------------
// Decoupled Non-blocking Display Worker
// --------------------------
struct DisplayWorker {
    static constexpr uint64_t QUEUE_CAP = 4;
    std::vector<uint8_t> bufs[QUEUE_CAP];
    alignas(64) std::atomic<uint64_t> head{0};
    alignas(64) std::atomic<uint64_t> tail{0};
    std::atomic<bool> running{true};
    std::thread th;
    int flush_frames = 0;
    int frames_since_flush = 0;
    Diag* diag = nullptr;
    // When each queued picture's first and last lines were handed to this
    // program (see Diag::note_age). 0 = not known.
    uint64_t t_first[QUEUE_CAP] = {0, 0, 0, 0};
    uint64_t t_last[QUEUE_CAP] = {0, 0, 0, 0};
    // Off-line decoding of a recording: wait for the reader of stdout instead
    // of dropping a picture, so the output does not depend on its speed.
    bool lossless = false;

    DisplayWorker(int flushN, Diag* d) : flush_frames(flushN), diag(d) {
        for (auto& buf : bufs) {
            buf.resize((size_t)OUT_W * OUT_H * 2);
            // Studio-range YUV black is a safe initial owner after the first
            // zero-copy swap, even if a future caller submits it before every
            // row has been replaced.
            for (size_t i = 0; i < buf.size(); i += 4) {
                buf[i + 0] = 16;
                buf[i + 1] = 128;
                buf[i + 2] = 16;
                buf[i + 3] = 128;
            }
        }
        th = std::thread([this]() {
            while (running.load(std::memory_order_relaxed) ||
                   head.load(std::memory_order_acquire) != tail.load(std::memory_order_relaxed)) {
                uint64_t current_tail = tail.load(std::memory_order_relaxed);
                uint64_t current_head = head.load(std::memory_order_acquire);
                if (current_tail == current_head) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                    continue;
                }

                const size_t slot = (size_t)(current_tail & (QUEUE_CAP - 1));
                auto& buf = bufs[slot];
                const size_t frame_size = buf.size();
                size_t written = std::fwrite(buf.data(), 1, frame_size, stdout);
                if (written == frame_size) {
                    frames_since_flush++;
                    if (flush_frames > 0 && frames_since_flush >= flush_frames) {
                        std::fflush(stdout);
                        frames_since_flush = 0;
                    }
                    if (diag) {
                        diag->frames_out++;
                        if (t_last[slot] != 0) {
                            const uint64_t t_out = now_ns();
                            diag->note_age(t_out - t_first[slot], t_out - t_last[slot]);
                        }
                    }
                }

                const uint64_t next_tail = current_tail + 1;
                tail.store(next_tail, std::memory_order_release);
                if (diag) {
                    uint64_t newest_head = head.load(std::memory_order_acquire);
                    diag->display_q_level.store((uint32_t)(newest_head - next_tail),
                                                std::memory_order_relaxed);
                }
            }
        });
    }

    ~DisplayWorker() {
        running.store(false, std::memory_order_release);
        if (th.joinable()) th.join();
    }

    inline void submit(std::vector<uint8_t>& yuv, uint64_t first_ns, uint64_t last_ns) {
        uint64_t current_head = head.load(std::memory_order_relaxed);
        uint64_t current_tail = tail.load(std::memory_order_acquire);
        while (lossless && current_head - current_tail >= QUEUE_CAP) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            current_tail = tail.load(std::memory_order_acquire);
        }
        if (current_head - current_tail >= QUEUE_CAP) {
            // Downstream display consumer (mpv/pipe) is lagging behind real-time.
            // Drop this display frame to guarantee the real-time DSP consumer thread NEVER stalls!
            if (diag) diag->dropped_frames++;
            return;
        }

        // All vectors have the same fixed size. Swapping ownership avoids a
        // 614,400-byte copy while four slots absorb short X11 scheduling stalls.
        bufs[current_head & (QUEUE_CAP - 1)].swap(yuv);
        t_first[current_head & (QUEUE_CAP - 1)] = first_ns;
        t_last[current_head & (QUEUE_CAP - 1)] = last_ns;
        const uint64_t next_head = current_head + 1;
        head.store(next_head, std::memory_order_release);

        if (diag) {
            uint32_t level = (uint32_t)(next_head - current_tail);
            diag->display_q_level.store(level, std::memory_order_relaxed);
            uint32_t high = diag->display_q_high_water.load(std::memory_order_relaxed);
            while (high < level &&
                   !diag->display_q_high_water.compare_exchange_weak(
                       high, level, std::memory_order_relaxed, std::memory_order_relaxed)) {}
        }
    }
};

// --------------------------
// Robust Low-SNR NTSC Decoder
// --------------------------
struct NtscDecoder {
    std::unique_ptr<DisplayWorker> display;
    bool no_color = false;
    Diag* diag = nullptr;

    float blank_level = 0.0f, sync_level = -0.5f;
    float white_level = 0.7f, hue_rad = 0.0f, saturation = 1.0f;
    static constexpr int WHITE_BINS = 64;            // 4 IRE each, 0 to 256 IRE
    static constexpr float WHITE_BIN_IRE = 4.0f;
    static constexpr int WHITE_LINES = 8;            // lines of a field that must reach a level for it to count
    int white_hist[WHITE_BINS] = {};                 // the lines of this field, by their brightest 2.2 us
    float white_held_ire = 0.0f;                     // the white level the last fields asked for, IRE
    float white_fixed_ire = 0.0f;                    // --white: a fixed white level, IRE (0: measured)
    float hue_deg = 0.0f;
    int ctrl_check_countdown = 0;
    std::atomic<int>* tune_request_mhz = nullptr;
    int last_tune_request_mhz = 0;
    VideoTiming t;
    float fsc_norm = 0.25f, fs_vid_rate = 14318180.0f;
    float fsc_phase = 0.0f, fsc_dp = 0.0f;
    float last_phase_err = 0.0f;
    float noise_variance = 0.005f;
    float notch_z1 = 0.0f, notch_z2 = 0.0f;

    std::vector<uint8_t> frame_yuv;
    int out_line = 0, lines_since_v = 0;
    uint64_t samples_since_v = 0;
    uint64_t nominal_field_samples = 0;
    uint64_t sync_timeout_samples = 0;
    bool vsync_locked = false;
    int flush_frames = 0, frames_since_flush = 0;
    float avg_burst_amp = 0.0f;
    // Where each output pixel falls in a line's samples, for a line that starts
    // exactly on a sample (process_line takes the line's own start_frac off).
    float xpos[OUT_W + 2];
    bool write_stdout = true;

    std::string dump_dir;
    int dump_count = 0;
    int dump_after = 8;
    int dump_written = 0;
    int frames_seen = 0;
    std::atomic<bool>* stop_flag = nullptr;

    LineDpll* dpll = nullptr;
    FILE* frame_log_f = nullptr;
    std::chrono::steady_clock::time_point t_epoch;

    // Picture age (Diag::note_age). cur_arrival_ns: when the samples now being
    // decoded were handed to this program; set by the consumer loop.
    uint64_t cur_arrival_ns = 0;
    uint64_t frame_first_ns = 0, frame_last_ns = 0;
    LineSender* lines = nullptr;   // --line_udp

    // Interlace. A field is every other line of the picture, and the two
    // fields are half a line apart. As this decoder counts lines, the field
    // whose vertical sync began at the start of a line is the upper one (its
    // lines go on the even rows) and the one whose sync began half a line in
    // is the lower: measured on a camera, where the other way round made each
    // picture agree worse with its neighbours than no placing at all.
    //
    // Each field's lines go on their own rows. The row between two of them is
    // their average where the picture is moving, and where it is still, the
    // other field's own line, which lies exactly there: full detail for what
    // holds still, and text that a camera or an on-screen display puts on the
    // same lines of both fields stays where it is instead of stepping up and
    // down. "Still" is judged per pixel against the same field one picture
    // earlier. Nothing is held back: only lines already decoded are used.
    // While it is not known which field this is (no vertical sync was found
    // for it), each line goes on two rows as before.
    bool parity_known = false;
    int field_lower = 0;
    bool swap_fields = false;

    // Field flywheel (--no_flywheel: off). A field lasts 262.5 lines. Once six
    // vertical syncs in a row have come at that distance, the decoder goes by
    // the count and no longer by each sync it thinks it sees: a sync that is
    // not found (a fade) ends the field where it was due, with the field
    // parity that was due, and one that turns up anywhere else is ignored.
    // Without this a deep fade as the aircraft turns gave a picture started in
    // the wrong place or cut short: the whole picture jumped. A sync the same
    // one to three lines off for two fields running is followed, three strays
    // a field apart are taken as a new signal, and after FW_COAST_MAX fields
    // without a sync the decoder is back to taking whatever it finds.
    bool flywheel = true;
    static constexpr int FW_LOCK = 6, FW_TOL = 3, FW_COAST_MAX = 90;
    int fw_good = 0;                    // syncs in a row at the right distance; FW_LOCK and more: locked
    int fw_conf = 0;                    // fields the flywheel may still run without a sync
    int fw_par = 0, fw_par_bad = 0;     // the parity of the field being decoded; measured parities against the count
    bool fw_par_valid = false;
    int fw_alt_votes = 0;               // above 0: the fields alternate (interlaced); under 0: they do not
    int fw_seen[2] = {0, 0};
    int64_t fw_len[2] = {0, 0};         // samples from one boundary to the next, by the parity of the field that then starts
    int64_t fw_t = 0;                   // samples since the last boundary
    bool fw_last_coast = false;         // the last boundary was the flywheel's own
    uint64_t fw_abs = 0, fw_stray_abs = 0, fw_boundaries = 0, fw_obs_idx = 0;
    int fw_stray_run = 0, fw_obs_off = 99;
    bool line_double = false;      // --line_double: the old way, for comparison
    bool edge_colour = true;       // --no_edge_colour: leave the fringes beside sharp edges
    alignas(64) uint8_t row_cur[OUT_W * 2];
    alignas(64) uint8_t row_prev[OUT_W * 2];
    static constexpr int FIELD_ROWS = OUT_H / 2;
    // The last lines of each field (0 upper, 1 lower), and for each pixel how
    // much its brightness differed from the picture before (0..255).
    std::vector<uint8_t> field_rows[2];
    // Holding (--hold_ms, 0: off). A line that is plainly not picture (its
    // timing lost, its sync pulse not where or what it should be, or nothing
    // but noise on it) is not shown: the same line of the picture before
    // stays, for as long as that line is no older than hold_fields fields of
    // its own parity. A fade of some tens of milliseconds then leaves the
    // picture standing where it used to flash to noise and bars; a signal
    // gone for longer shows what is received, so that it can be seen to be
    // gone. Lines held were before either repeated from the line above
    // (bars down the picture) or shown as noise.
    int hold_fields = 3;                       // 3 fields of one parity are 100 ms
    static constexpr float HOLD_FAR = 0.3f;    // a sync-tip sample this far from the tip's level is noise;
                                               // three in ten of them, and the line is
    uint8_t field_age[2][OUT_H / 2];           // fields since each line was last fresh; 255: never
    alignas(64) uint8_t row_hold[OUT_W * 2];
    std::vector<uint8_t> field_moved[2];
    // Below STILL a pixel counts as not having moved; above MOVING, as moving.
    // Between the two the row is blended. Noise alone must stay under STILL.
    static constexpr int STILL = 20, MOVING = 44;
    // The other field's line counts as detail when it is further than DETAIL
    // from the average of the lines above and below; under FLAT, as none.
    static constexpr int FLAT = 12, DETAIL = 30;

    // How much each pixel of `cur` differs in brightness from `old` (the same
    // line one picture earlier), smoothed over five pixels so that noise on
    // one pixel does not count as movement.
    inline void movement(const uint8_t* cur, const uint8_t* old, uint8_t* moved) {
        int d[OUT_W + 4];
        d[0] = d[1] = d[OUT_W + 2] = d[OUT_W + 3] = 0;
        for (int x = 0; x < OUT_W; x++) d[x + 2] = std::abs((int)cur[2 * x] - (int)old[2 * x]);
        for (int x = 0; x < OUT_W; x++) {
            moved[x] = (uint8_t)std::min(255, (d[x] + d[x + 1] + d[x + 2] + d[x + 3] + d[x + 4]) / 5);
        }
    }

    // The row between two lines of this field: their average where either
    // field moved there, the other field's line (`other`) where both are still.
    inline void between(uint8_t* out, const uint8_t* above, const uint8_t* below, const uint8_t* other,
                        const uint8_t* m_above, const uint8_t* m_below, const uint8_t* m_other) {
        for (int x = 0; x < OUT_W; x += 2) {
            int m = std::max(std::max(m_above[x], m_below[x]), m_other[x]);
            m = std::max(m, std::max(std::max((int)m_above[x + 1], (int)m_below[x + 1]), (int)m_other[x + 1]));
            // 0 = still: the other field's line; 256 = moving: the average.
            int w = std::clamp((m - STILL) * 256 / (MOVING - STILL), 0, 256);
            // Where the other field's line says nothing the average does not
            // (a flat area), the average it is: it carries half the noise, and
            // two fields' noise on alternate rows shows as fine stripes.
            const int a0 = (above[2 * x] + below[2 * x] + 1) >> 1;
            const int a1 = (above[2 * x + 2] + below[2 * x + 2] + 1) >> 1;
            const int detail = std::max(std::abs((int)other[2 * x] - a0), std::abs((int)other[2 * x + 2] - a1));
            const int keep = std::clamp((detail - FLAT) * 256 / (DETAIL - FLAT), 0, 256);
            w = 256 - ((256 - w) * keep >> 8);
            for (int k = 0; k < 4; k++) {
                const int avg = (above[2 * x + k] + below[2 * x + k] + 1) >> 1;
                out[2 * x + k] = (uint8_t)((avg * w + other[2 * x + k] * (256 - w) + 128) >> 8);
            }
        }
    }

    // The field's line number out_line / 2, as pixels in `cur`, into the picture.
    inline void place_row(const uint8_t* cur) {
        const size_t rb = (size_t)OUT_W * 2;
        uint8_t* dst = frame_yuv.data();
        const int r = out_line / 2;
        if (parity_known && !line_double && r < FIELD_ROWS) {
            const int p = field_lower, q = 1 - p;
            uint8_t* mine = field_rows[p].data() + (size_t)r * rb;
            uint8_t* moved = field_moved[p].data() + (size_t)r * OUT_W;
            movement(cur, mine, moved);
            std::memcpy(mine, cur, rb);
            field_age[p][r] = 0;
            const int y = 2 * r + p;
            std::memcpy(dst + (size_t)y * rb, cur, rb);
            // The row below is this line too until the next line of the field comes.
            if (y + 1 < OUT_H) std::memcpy(dst + (size_t)(y + 1) * rb, cur, rb);
            if (y > 0) {
                uint8_t* mid = dst + (size_t)(y - 1) * rb;
                if (r == 0) {
                    std::memcpy(mid, cur, rb);
                } else {
                    // Row y - 1 is the other field's line r (upper field, when this is the lower) or r - 1.
                    const int ro = (p == 1) ? r : r - 1;
                    between(mid, field_rows[p].data() + (size_t)(r - 1) * rb, cur,
                            field_rows[q].data() + (size_t)ro * rb,
                            field_moved[p].data() + (size_t)(r - 1) * OUT_W, moved,
                            field_moved[q].data() + (size_t)ro * OUT_W);
                }
            }
            if (cur != row_prev) std::memcpy(row_prev, cur, rb);
            return;
        }
        std::memcpy(dst + (size_t)(2 * r) * rb, cur, rb);
        std::memcpy(dst + (size_t)(2 * r + 1) * rb, cur, rb);
        if (cur != row_prev) std::memcpy(row_prev, cur, rb);
    }

    inline uint8_t line_flags(bool colour, bool repeated) const {
        uint8_t f = 0;
        if (diag && diag->sync_locked) f |= LineSender::F_SYNC;
        if (vsync_locked) f |= LineSender::F_VERTICAL;
        if (colour) f |= LineSender::F_COLOUR;
        if (repeated) f |= LineSender::F_REPEATED;
        if (parity_known) f |= (uint8_t)(LineSender::F_PARITY | (field_lower ? LineSender::F_LOWER : 0));
        return f;
    }
    // What ended the picture last sent (frame log): 1 vertical sync found,
    // 2 best-effort count of samples, 3 time-out waiting for a vertical sync.
    int last_boundary_kind = 0;
    uint64_t last_field_samples = 0;   // samples from the boundary before to this one

    alignas(64) float Y_line[MAX_LINE_SAMPS];
    alignas(64) float U_line[MAX_LINE_SAMPS];
    alignas(64) float V_line[MAX_LINE_SAMPS];
    alignas(64) float U_prev_raw[MAX_LINE_SAMPS];
    alignas(64) float V_prev_raw[MAX_LINE_SAMPS];
    // The colour band of this line and of the one before, for the comb. Each
    // is kept as its own line's samples, so the one before is read start_frac
    // apart (c_prev_frac is its start_frac); the padding takes the sample that
    // reaches past either end.
    static constexpr int C_PAD = 8;
    alignas(64) float C_raw[2][MAX_LINE_SAMPS + 2 * C_PAD];
    int c_flip = 0;
    float c_prev_frac = 0.0f;
    bool c_prev_valid = false;

    void clear_comb() {
        std::memset(C_raw, 0, sizeof(C_raw));
        c_prev_valid = false;
    }
    alignas(64) float prev_comp_line[MAX_LINE_SAMPS];

    // Precomputed per-line oscillator (computed once per line; stored to enable NEON vector loads)
    alignas(64) float osc_cos[MAX_LINE_SAMPS + 4];
    alignas(64) float osc_sin[MAX_LINE_SAMPS + 4];

    void update_controls() {
        if (--ctrl_check_countdown > 0) return;
        // About 61 checks/s at the 15.734 kHz NTSC line rate. This remains
        // responsive to key controls without opening/parsing a file ~524 times/s.
        ctrl_check_countdown = 256;

        FILE* cf = std::fopen("/dev/shm/quadrf-ntsc-ctrl", "r");
        if (!cf) cf = std::fopen("/tmp/quadrf-ntsc-ctrl", "r");
        if (cf) {
            char line[128];
            float s_val = saturation;
            float h_val = hue_deg;
            int m_val = no_color ? 1 : 0;
            while (std::fgets(line, sizeof(line), cf)) {
                float fv = 0.0f;
                int iv = 0;
                if (std::sscanf(line, "sat=%f", &fv) == 1) s_val = fv;
                else if (std::sscanf(line, "hue=%f", &fv) == 1) h_val = fv;
                else if (std::sscanf(line, "mono=%d", &iv) == 1) m_val = iv;
            }
            std::fclose(cf);

            saturation = std::clamp(s_val, 0.0f, 3.0f);
            hue_deg = h_val;
            hue_rad = hue_deg * (float)M_PI / 180.0f;
            no_color = (m_val == 1) || (saturation <= 0.001f);
        }

        FILE* tf = std::fopen("/dev/shm/quadrf-ntsc-tune", "r");
        if (!tf) tf = std::fopen("/tmp/quadrf-ntsc-tune", "r");
        if (tf) {
            char line[128];
            int requested_mhz = 0;
            while (std::fgets(line, sizeof(line), tf)) {
                int iv = 0;
                if (std::sscanf(line, "freq=%d", &iv) == 1) requested_mhz = iv;
            }
            std::fclose(tf);

            if (requested_mhz >= 4900 && requested_mhz <= 6000 &&
                requested_mhz != last_tune_request_mhz) {
                last_tune_request_mhz = requested_mhz;
                if (tune_request_mhz) {
                    // Coalesce repeated key presses; the producer applies only
                    // the newest request at a safe point between SDR reads.
                    tune_request_mhz->store(requested_mhz, std::memory_order_release);
                }
            }
        }
    }

    NtscDecoder(bool grayscale, Diag* d, int flushN, float h_deg, float sat, double fs_vid)
        : no_color(grayscale), diag(d), saturation(sat), hue_deg(h_deg),
          t(fs_vid), flush_frames(flushN) {
        
        fs_vid_rate = (float)fs_vid;
        hue_rad = h_deg * (float)M_PI / 180.0f;
        fsc_norm = (float)(FSC / fs_vid);
        noise_variance = 0.005f;
        frame_yuv.resize((size_t)OUT_W * OUT_H * 2);
        for (int f = 0; f < 2; f++) {
            field_rows[f].assign((size_t)OUT_W * 2 * FIELD_ROWS, 0);
            std::memset(field_age[f], 255, sizeof(field_age[f]));
            field_moved[f].assign((size_t)OUT_W * FIELD_ROWS, 255);   // nothing is known to be still yet
        }
        // NTSC has exactly 525 lines per two interlaced fields.  Accumulating
        // samples (rather than noisy DPLL line counts) gives a stable 59.94 Hz
        // best-effort output cadence when vertical sync is unusable.
        nominal_field_samples = ((uint64_t)t.samp_per_line * 525u) / 2u;
        sync_timeout_samples = (uint64_t)t.samp_per_line * 280u;

        std::memset(U_prev_raw, 0, sizeof(U_prev_raw));
        std::memset(V_prev_raw, 0, sizeof(V_prev_raw));
        clear_comb();
        std::memset(prev_comp_line, 0, sizeof(prev_comp_line));
        
        int a0 = std::clamp(t.active_start - 7, 0, t.samp_per_line);
        int a1 = std::clamp(a0 + t.active_samp, 0, t.samp_per_line);
        int active_len = std::max(1, a1 - a0);
        for (int x = 0; x < OUT_W + 2; x++) {
            xpos[x] = (float)a0 + (float)x * (float)active_len / (float)OUT_W;
        }
        reset_signal();
    }

    void reset_signal() {
        blank_level = 0.0f;
        sync_level = -0.5f;
        white_level = 0.7f;
        white_held_ire = 0.0f;
        std::fill(white_hist, white_hist + WHITE_BINS, 0);
        fsc_phase = 0.0f;
        fsc_dp = 0.0f;
        last_phase_err = 0.0f;
        noise_variance = 0.005f;
        notch_z1 = 0.0f;
        notch_z2 = 0.0f;
        out_line = 0;
        lines_since_v = 0;
        samples_since_v = 0;
        fw_good = 0; fw_conf = 0; fw_seen[0] = fw_seen[1] = 0; fw_t = 0; fw_par_valid = false;
        fw_last_coast = false; fw_stray_run = 0; fw_obs_off = 99; fw_par_bad = 0;
        vsync_locked = false;
        avg_burst_amp = 0.0f;
        std::memset(Y_line, 0, sizeof(Y_line));
        std::memset(U_line, 0, sizeof(U_line));
        std::memset(V_line, 0, sizeof(V_line));
        std::memset(U_prev_raw, 0, sizeof(U_prev_raw));
        std::memset(V_prev_raw, 0, sizeof(V_prev_raw));
        clear_comb();
        std::memset(prev_comp_line, 0, sizeof(prev_comp_line));

        // Black studio-range YUYV prevents a partially old raster after retune.
        for (size_t i = 0; i < frame_yuv.size(); i += 4) {
            frame_yuv[i + 0] = 16;
            frame_yuv[i + 1] = 128;
            frame_yuv[i + 2] = 16;
            frame_yuv[i + 3] = 128;
        }

        if (diag) {
            diag->sync_locked = 0;
            diag->vertical_trusted = 0;
            diag->color_locked = 0;
            diag->snr_db = 0.0f;
            diag->chroma_jitter = 0.0f;
            diag->subcarrier_err_hz = 0.0f;
        }
    }

    void dump_ppm(const char* path) {
        FILE* f = std::fopen(path, "wb");
        if (!f) {
            std::cerr << "dump_ppm: cannot write " << path << "\n";
            return;
        }
        std::fprintf(f, "P6\n%d %d\n255\n", OUT_W, OUT_H);
        std::vector<uint8_t> rgb((size_t)OUT_W * OUT_H * 3);
        uint8_t* dst_pix = rgb.data();
        const uint8_t* p = frame_yuv.data();
        for (int i = 0; i < OUT_W * OUT_H; i += 2) {
            int y0 = p[0], u = p[1], y1 = p[2], v = p[3];
            p += 4;
            int c0 = y0 - 16, d = u - 128, e = v - 128;
            int c1 = y1 - 16;
            dst_pix[0] = u8_sat((298 * c0 + 409 * e + 128) >> 8);
            dst_pix[1] = u8_sat((298 * c0 - 100 * d - 208 * e + 128) >> 8);
            dst_pix[2] = u8_sat((298 * c0 + 516 * d + 128) >> 8);
            dst_pix[3] = u8_sat((298 * c1 + 409 * e + 128) >> 8);
            dst_pix[4] = u8_sat((298 * c1 - 100 * d - 208 * e + 128) >> 8);
            dst_pix[5] = u8_sat((298 * c1 + 516 * d + 128) >> 8);
            dst_pix += 6;
        }
        std::fwrite(rgb.data(), 1, rgb.size(), f);
        std::fclose(f);
        std::cerr << "wrote " << path << "\n";
    }

    inline void emit_frame() {
        frames_seen++;
        if (!dump_dir.empty() && frames_seen > dump_after) {
            if (dump_count <= 0 || dump_written < dump_count) {
                char path[768];
                std::snprintf(path, sizeof(path), "%s/frame_%04d.ppm", dump_dir.c_str(), dump_written);
                dump_ppm(path);
                dump_written++;
                if (dump_count > 0 && dump_written >= dump_count && stop_flag) {
                    stop_flag->store(false, std::memory_order_release);
                }
            }
        }

        if (frame_log_f) {
            double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_epoch).count();
            int ok = dpll ? dpll->cur_frame_h_ok : 0;
            int bad = dpll ? dpll->cur_frame_h_bad : 0;
            int missed = dpll ? dpll->cur_frame_missed : 0;
            int vhalf = dpll ? dpll->cur_frame_v_half : 0;
            float dpll_e = diag ? diag->dpll_err : 0.0f;
            float nest = dpll ? dpll->N_est : 0.0f;
            int locked = dpll ? (dpll->is_locked ? 1 : 0) : (diag ? (diag->lock == 1 ? 1 : 0) : 0);
            // Age of the picture's first and last line, here where it is finished.
            const uint64_t t_emit = now_ns();
            const double age_first = frame_last_ns ? (double)(t_emit - frame_first_ns) * 1.0e-6 : 0.0;
            const double age_last = frame_last_ns ? (double)(t_emit - frame_last_ns) * 1.0e-6 : 0.0;
            std::fprintf(frame_log_f, "%d,%.4f,%d,%d,%d,%d,%d,%.3f,%.3f,%d,%.2f,%.2f,%d,%.3f,%llu\n",
                         frames_seen, now_s, ok, bad, missed, vhalf, out_line, dpll_e, nest, locked,
                         age_first, age_last, last_boundary_kind, dpll ? dpll->vsync_phi : 0.0f,
                         (unsigned long long)last_field_samples);
            std::fflush(frame_log_f);
            if (dpll) {
                dpll->cur_frame_h_ok = 0;
                dpll->cur_frame_h_bad = 0;
                dpll->cur_frame_missed = 0;
                dpll->cur_frame_v_half = 0;
            }
        }

        if (write_stdout && display) {
            display->submit(frame_yuv, frame_first_ns, frame_last_ns);
        } else if (diag && frame_last_ns != 0) {
            // Nothing is written out: the picture is finished here.
            const uint64_t t_out = now_ns();
            diag->note_age(t_out - frame_first_ns, t_out - frame_last_ns);
        }
    }

    inline void process_line(const float* ln, bool is_vsync, int orig_len, float start_frac = 0.0f) {
        // Qualify vertical sync with hysteresis. A real NTSC vertical interval
        // intentionally replaces ordinary H-sync with equalizing/serration
        // pulses, briefly lowering hsync_quality every field. A single 0.75
        // threshold therefore chattered between detected and forced timing.
        // Static cannot enter trusted mode, while a real signal survives its
        // normal VBI and only releases after a substantial cadence loss.
        constexpr float VSYNC_ACQUIRE_QUALITY = 0.85f;
        constexpr float VSYNC_RELEASE_QUALITY = 0.45f;
        const float h_quality = dpll ? dpll->hsync_quality : 0.0f;
        if (vsync_locked) {
            if (h_quality < VSYNC_RELEASE_QUALITY) vsync_locked = false;
        } else if (h_quality >= VSYNC_ACQUIRE_QUALITY) {
            vsync_locked = true;
        }
        const bool reliable_hsync = vsync_locked;
        if (diag) {
            diag->vertical_trusted = reliable_hsync ? 1 : 0;
            diag->sync_locked = (reliable_hsync && h_quality >= 0.70f) ? 1 : 0;
        }
        const bool fw_locked = flywheel && fw_good >= FW_LOCK;
        if (!ln && (!is_vsync || (!reliable_hsync && !fw_locked))) return;

        update_controls();

        if (ln) {
            const int accounted = (orig_len > 0) ? orig_len : t.samp_per_line;
            samples_since_v += (uint64_t)std::max(1, accounted);
            fw_t += std::max(1, accounted);
            fw_abs += (uint64_t)std::max(1, accounted);
        }

        bool valid_vsync = is_vsync && reliable_hsync;
        const bool raster_complete = out_line >= OUT_H;
        bool best_effort_boundary = !reliable_hsync && raster_complete &&
                                    samples_since_v >= nominal_field_samples;
        bool sync_timeout = samples_since_v >= sync_timeout_samples;
        bool fw_coast = false;          // the flywheel ends this field on its own
        bool fw_relock = false;         // strays a field apart: a new signal, start over
        int fw_coast_late = 0;
        int64_t fw_expected = 0;
        if (fw_locked) {
            const int64_t L = t.samp_per_line;
            const int p_exp = (fw_alt_votes >= 0) ? 1 - fw_par : fw_par;
            fw_expected = fw_len[p_exp];
            best_effort_boundary = false;
            sync_timeout = false;
            bool take = false;
            if (is_vsync) {
                // Where this sync is, in lines from where one was due: before
                // the boundary to come, or after one the flywheel already made.
                const int64_t d = fw_t - fw_expected;
                int off = 99;                                       // nowhere near
                if (d >= -L / 2 && d <= L / 2) off = 0;
                else if (d < 0 && d >= -(FW_TOL * L + L / 2)) off = -(int)((-d + L / 2) / L);
                else if (fw_last_coast && fw_t >= 0 && fw_t <= FW_TOL * L + L / 2) off = (int)((fw_t + L / 2) / L);
                const uint64_t idx = fw_boundaries + (off > 0 ? 0 : 1);
                if (off == 0) {
                    take = true;
                    fw_obs_off = 0; fw_obs_idx = idx;
                } else if (off != 99) {
                    if (off == fw_obs_off && idx == fw_obs_idx + 1) {
                        // The second field in a row with its sync the same few lines off: follow it.
                        if (off < 0) {
                            take = true;
                        } else {
                            lines_since_v = 0;                      // only blanked lines have gone by
                            fw_t = 0;
                            samples_since_v = 0;
                            fw_last_coast = false;
                        }
                        fw_obs_off = 0; fw_obs_idx = idx;
                    } else {
                        fw_obs_off = off; fw_obs_idx = idx;
                        if (diag) diag->fw_ignored++;
                    }
                } else if (reliable_hsync) {
                    const int64_t gap = (int64_t)(fw_abs - fw_stray_abs);
                    const bool a_field_on = fw_stray_run > 0 &&
                        std::llabs(gap - (int64_t)nominal_field_samples) <= 3 * L / 2;
                    fw_stray_run = a_field_on ? fw_stray_run + 1 : 1;
                    fw_stray_abs = fw_abs;
                    if (fw_stray_run >= 3) { take = true; fw_relock = true; fw_stray_run = 0; }
                    else if (diag) diag->fw_ignored++;
                } else if (diag) {
                    diag->fw_ignored++;
                }
            }
            valid_vsync = take;
            // On its own only once a sync on time could no longer come: that
            // is one line after it was due, which is made up for below.
            if (!take && ln && fw_t > fw_expected + L / 2) fw_coast = true;
        }
        const bool forced_boundary = best_effort_boundary || sync_timeout;

        if (valid_vsync || forced_boundary || fw_coast) {
            // A zero-copy submit swaps in an older backing buffer. Publishing
            // fewer than 480 newly written rows would splice that old raster
            // below the new one: the horizontal black/stale "tear" seen during
            // acquisition. An early vertical candidate may still realign field
            // timing, but the incomplete raster is never exposed.
            if (raster_complete) {
                if (forced_boundary && diag) diag->forced_frames++;
                last_boundary_kind = valid_vsync ? 1 : fw_coast ? 4 : (sync_timeout ? 3 : 2);
                last_field_samples = samples_since_v;
                emit_frame();
            } else if (out_line > 0 && diag) {
                diag->short_fields++;
            }
            if (lines && out_line > 0) lines->end_field(out_line / 2, line_flags(false, false), cur_arrival_ns);
            // The highlights of the field that just ended set the white level
            // of the next one: up by half the difference at once, down slowly
            // (half-way in a third of a second).
            {
                int seen = 0, bin = WHITE_BINS - 1, total = 0;
                for (int k = 0; k < WHITE_BINS; k++) total += white_hist[k];
                if (total >= 100) {
                    for (; bin > 0; bin--) { seen += white_hist[bin]; if (seen >= WHITE_LINES) break; }
                    const float ire = ((float)bin + 0.5f) * WHITE_BIN_IRE;
                    white_held_ire = (ire > white_held_ire) ? 0.5f * (white_held_ire + ire)
                                                            : 0.965f * white_held_ire + 0.035f * ire;
                }
                std::fill(white_hist, white_hist + WHITE_BINS, 0);
            }
            int measured = -1;                                      // the parity this sync shows, if it is one
            if (valid_vsync && dpll) {
                const float ph = dpll->vsync_phi;
                const bool at_line_start = ph < 0.25f || ph > 0.75f;
                measured = (at_line_start != swap_fields) ? 0 : 1;
            }
            if (fw_locked && !fw_relock) {
                // By the count. A measured parity against it is believed only
                // the third time running.
                const int p_exp = (fw_alt_votes >= 0) ? 1 - fw_par : fw_par;
                int par = p_exp;
                if (!fw_coast && measured >= 0) {
                    if (measured == p_exp) fw_par_bad = 0;
                    else if (++fw_par_bad >= 3) { par = measured; fw_par_bad = 0; }
                }
                field_lower = par;
                parity_known = true;
                if (fw_coast) {
                    fw_t -= fw_expected;                            // keeps the cadence to the sample
                    fw_coast_late = (int)((fw_t + t.samp_per_line / 2) / t.samp_per_line);
                    fw_last_coast = true;
                    if (diag) diag->fw_coasts++;
                    if (--fw_conf <= 0) { fw_good = 0; fw_seen[0] = fw_seen[1] = 0; }
                } else {
                    fw_len[p_exp] += (fw_t - fw_len[p_exp]) / 8;
                    fw_t = 0;
                    fw_last_coast = false;
                    fw_conf = std::min(fw_conf + 1, FW_COAST_MAX);
                }
                fw_par = par;
                samples_since_v = 0;
            } else {
                // Not locked: every sync is taken, as before, and the cadence learnt.
                if (measured >= 0) { field_lower = measured; parity_known = true; }
                else parity_known = false;
                if (flywheel) {
                    const int64_t L = t.samp_per_line;
                    if (valid_vsync && measured >= 0 && !fw_relock &&
                        std::llabs(fw_t - (int64_t)nominal_field_samples) <= 3 * L / 2) {
                        fw_len[measured] = fw_seen[measured] ? fw_len[measured] + (fw_t - fw_len[measured]) / 4 : fw_t;
                        if (fw_seen[measured] < 100) fw_seen[measured]++;
                        if (fw_par_valid) fw_alt_votes = std::clamp(fw_alt_votes + (measured != fw_par ? 1 : -1), -8, 8);
                        if (++fw_good >= FW_LOCK) {
                            if (fw_alt_votes >= 0 && !(fw_seen[0] && fw_seen[1])) fw_good = FW_LOCK - 1;
                            else { fw_good = FW_LOCK; fw_conf = FW_LOCK; }
                        }
                    } else {
                        fw_good = 0;
                        fw_seen[0] = fw_seen[1] = 0;
                    }
                    if (measured >= 0) fw_par = measured;
                    fw_par_valid = measured >= 0;
                    fw_t = 0;
                    fw_last_coast = false;
                    fw_par_bad = 0;
                    fw_obs_off = 99;
                }
                if (best_effort_boundary && !sync_timeout) {
                    // Preserve sub-line overshoot. This naturally alternates the
                    // 262- and 263-line fields needed for the 262.5-line cadence.
                    samples_since_v -= nominal_field_samples;
                } else {
                    samples_since_v = 0;
                }
            }
            fw_boundaries++;
            if (diag) diag->fw_lock.store((flywheel && fw_good >= FW_LOCK) ? 1 : 0, std::memory_order_relaxed);
            out_line = 0;
            lines_since_v = fw_coast ? fw_coast_late : 0;           // lines already gone by since the field was due to end
            // 2-line comb must not average field 2 against field 1's last line.
            std::memset(U_prev_raw, 0, sizeof(U_prev_raw));
            std::memset(V_prev_raw, 0, sizeof(V_prev_raw));
            clear_comb();
            return;
        }
        if (!ln) return;

        const int lineN = t.samp_per_line;

        lines_since_v++;
        if (lines_since_v <= 17 || out_line >= OUT_H) return;
        if (out_line == 0) frame_first_ns = cur_arrival_ns;   // the picture's first line
        frame_last_ns = cur_arrival_ns;                       // ... and, in the end, its last

        // Do not let a transient line-lock indication contaminate video levels.
        // The field log showed sync_level moving from about -0.9 to -0.1 during
        // brief cadence failures even though RF SNR remained above 20 dB. Keep
        // the last trustworthy levels until horizontal timing is stable again.
        const bool timing_stable = !dpll ||
                                   (reliable_hsync && h_quality >= 0.70f &&
                                    dpll->last_line_phase_good);

        // Hold: see hold_fields. What the line's sync tip looks like tells
        // noise from picture: its mean against the breezeway after it, and how
        // much it varies.
        if (hold_fields > 0 && parity_known && !line_double && out_line < OUT_H) {
            const int r = out_line / 2, par = field_lower;
            if (r < FIELD_ROWS && field_age[par][r] < hold_fields) {
                bool bad = !timing_stable;
                if (!bad) {
                    // A spike or two on the tip is not noise all over (the
                    // variance says it is): count the samples away from where
                    // the tip has been.
                    const int sn = std::min(t.sync_samp, lineN);
                    float m1 = 0.0f;
                    int far = 0;
                    for (int i = 0; i < sn; i++) {
                        m1 += ln[i];
                        if (std::fabs(ln[i] - sync_level) > HOLD_FAR) far++;
                    }
                    m1 /= (float)std::max(1, sn);
                    const int b0 = t.sync_samp + 2, b1 = std::min(lineN, t.burst_start - 2);
                    float bm = 0.0f;
                    for (int i = b0; i < b1; i++) bm += ln[i];
                    bm /= (float)std::max(1, b1 - b0);
                    const float depth = bm - m1;
                    bad = far * 10 > sn * 3 || !(depth >= 0.12f && depth <= 1.20f);
                }
                if (bad) {
                    const size_t rb = (size_t)OUT_W * 2;
                    const uint8_t age = field_age[par][r];
                    std::memcpy(row_hold, field_rows[par].data() + (size_t)r * rb, rb);
                    if (lines) lines->line(r, line_flags(false, true), cur_arrival_ns, row_hold);
                    place_row(row_hold);
                    field_age[par][r] = (uint8_t)(age + 1);
                    out_line += 2;
                    const int actual_len = (orig_len > 0) ? orig_len : lineN;
                    fsc_phase = wrap_pm_pi(fsc_phase + (float)actual_len *
                                           (2.0f * (float)M_PI * fsc_norm + fsc_dp));
                    clear_comb();
                    if (diag) diag->held_lines++;
                    return;
                }
            }
        }

        // Once a signal has genuinely acquired, a phase-recovery line is more
        // objectionable as a sideways band than as a repeated scanline. Reuse
        // the preceding row pair for only those few untrustworthy lines. This
        // is deliberately disabled in acquisition/static mode so weak or
        // absent channels continue to show fresh best-effort video/noise.
        if (reliable_hsync && !timing_stable && out_line < OUT_H) {
            if (out_line >= 2) {
                place_row(row_prev);
                if (lines) lines->line(out_line / 2, line_flags(false, true), cur_arrival_ns, row_prev);
            }
            out_line += 2;

            const int actual_len = (orig_len > 0) ? orig_len : lineN;
            const float skipped_d_phi =
                2.0f * (float)M_PI * fsc_norm + fsc_dp;
            fsc_phase = wrap_pm_pi(fsc_phase + (float)actual_len * skipped_d_phi);
            clear_comb();
            if (diag) {
                diag->color_locked = 0;
                diag->color_killed_lines++;
            }
            return;
        }

        // Sample breezeway (after sync tip, before burst) for clean blanking level
        int bz0 = t.sync_samp + 2;
        int bz1 = std::min(lineN, t.burst_start - 2);
        float bz_acc = 0.0f;
        float bz_sq_acc = 0.0f;
        for (int i = bz0; i < bz1; i++) {
            bz_acc += ln[i];
            bz_sq_acc += ln[i] * ln[i];
        }
        const float bz_n = (float)std::max(1, bz1 - bz0);
        const float bz_mean = bz_acc / bz_n;

        const int sN = std::min(t.sync_samp, lineN);
        float s_mean = 0.0f;
        for (int i = 0; i < sN; i++) s_mean += ln[i];
        s_mean /= (float)std::max(1, sN);

        // Treat blank and sync as one validated observation. In v5 a pulse
        // could count toward high hsync_quality while still being 150 samples
        // out of phase, poisoning both levels on a strong RF signal. The
        // per-line phase flag above closes that hole; the amplitude bounds are
        // a second guard against malformed/static lines.
        const float measured_sync_depth = bz_mean - s_mean;
        const bool sane_levels = std::isfinite(bz_mean) && std::isfinite(s_mean) &&
                                 measured_sync_depth >= 0.12f &&
                                 measured_sync_depth <= 1.20f;
        if (timing_stable && sane_levels) {
            const float cur_noise = std::max(
                0.0f, (bz_sq_acc / bz_n) - (bz_mean * bz_mean));
            noise_variance = 0.98f * noise_variance + 0.02f * cur_noise;
            blank_level = 0.98f * blank_level + 0.02f * bz_mean;
            sync_level = 0.98f * sync_level + 0.02f * s_mean;
        } else if (timing_stable && diag) {
            diag->level_rejects++;
        }

        float current_blank = blank_level; 

        // 100 IRE = 2.5 * (blank - sync)
        float sync_amp = std::clamp(current_blank - sync_level, 0.10f, 0.60f);
        float target_white = current_blank + sync_amp * 2.5f;

        // White level. 100 IRE by the sync pulse is the floor; a camera whose
        // highlights go above that raises it, so that they are not clipped
        // (the camera this was tuned on puts its white near 150 IRE).
        // That used to follow the brightest single sample line by line and
        // fall back within some 50 lines. Each field then grew brighter from
        // its highlights downwards, and on-screen text, which is whiter than
        // anything a camera sends, darkened every line after it by a fifth: a
        // warning blinking in the lower half of the picture made everything
        // under it blink darker. Now a line counts by its brightest stretch of
        // 2.2 us, which lettering and noise spikes do not fill; the level that
        // WHITE_LINES lines of a field reach sets the white of the next field,
        // so that one level holds from the top of a picture to its bottom; and
        // it is kept in IRE, so it follows the sync pulse if the deviation
        // drifts. --white <IRE> fixes it instead.
        int p0 = std::clamp(t.active_start, 0, lineN);
        int p1 = std::clamp(p0 + t.active_samp, 0, lineN);
        if (timing_stable && white_fixed_ire <= 0.0f) {
            const int W = std::max(8, 4 * (int)std::lround(fs_vid_rate * 2.2e-6 / 4.0));
            const float per = 4.0f / (float)W;
            float line_peak = -1.0e9f;
            for (int a = p0; a + W <= p1; a += W / 2) {
                float sum = 0.0f;
                for (int i = a; i < a + W; i += 4) sum += ln[i];
                if (sum > line_peak) line_peak = sum;
            }
            if (line_peak > -1.0e8f) {
                const float ire = 40.0f * (line_peak * per - current_blank) / sync_amp;
                white_hist[std::clamp((int)(ire * (1.0f / WHITE_BIN_IRE)), 0, WHITE_BINS - 1)]++;
            }
        }
        const float white_ire = (white_fixed_ire > 0.0f) ? white_fixed_ire : std::max(100.0f, white_held_ire);
        white_level = current_blank + sync_amp * white_ire * (1.0f / 40.0f);

        // Excursion is (white - blank), with floor based on measured sync amplitude
        // The sync_amp-based floor prevents Y-scale blowup when levels drift
        float min_excursion = std::max(0.10f, sync_amp * 2.0f);
        float video_excursion = std::max(min_excursion, white_level - current_blank);
        float y_scale = 219.0f / video_excursion;
        float gain_sat = saturation * y_scale;

        if (diag) {
            diag->curr_sat = saturation;
            diag->curr_hue = hue_deg;
            diag->is_mono = no_color ? 1 : 0;
            diag->white_lvl = white_level;
            diag->sync_level = sync_level;
            diag->y_scale = y_scale;
        }

        float d_phi = 2.0f * (float)M_PI * fsc_norm + fsc_dp;
        float d_cos = std::cos(d_phi), d_sin = std::sin(d_phi);

        int safe_burst_start = t.sync_samp + (int)std::llround(fs_vid_rate * 0.7e-6);
        int safe_burst_len   = (int)std::llround(fs_vid_rate * 2.0e-6);
        int b0 = std::clamp(safe_burst_start, 8, lineN); // Ensure >= 8 for history
        int b1 = std::clamp(safe_burst_start + safe_burst_len, 8, lineN);
        int b_len = std::max(1, b1 - b0);

        bool color_valid = false;
        float burst_amp = 0.0f;

        if (!no_color) {
            float c_cos = std::cos(fsc_phase + hue_rad);
            float c_sin = std::sin(fsc_phase + hue_rad);
            for (int i = 0; i < b1; i++) {
                osc_cos[i] = c_cos; osc_sin[i] = c_sin;
                float n_cos = c_cos * d_cos - c_sin * d_sin;
                float n_sin = c_sin * d_cos + c_cos * d_sin;
                c_cos = n_cos; c_sin = n_sin;
            }

            float u_acc = 0.0f, v_acc = 0.0f;
            for (int i = b0; i < b1; i++) {
                // 9-Tap FIR Bandpass Filter for pure burst extraction
                float bp_sample = 0.125f * (ln[i] + ln[i-8]) - 0.25f * (ln[i-2] + ln[i-6]) + 0.25f * ln[i-4];
                u_acc += bp_sample * osc_sin[i];
                v_acc += bp_sample * osc_cos[i];
            }

            burst_amp = (2.0f * std::sqrt(u_acc*u_acc + v_acc*v_acc)) / (float)b_len;
            if (timing_stable) {
                avg_burst_amp = 0.95f * avg_burst_amp + 0.05f * burst_amp;
            }
            // During a timing disturbance, preserve the chroma PLL state and
            // render best-effort monochrome lines instead of turning phase
            // errors into large colored bands.
            color_valid = timing_stable && (avg_burst_amp > 0.015f);

            if (color_valid) {
                float measured_phase = std::atan2(v_acc, u_acc);
                float phase_err = wrap_pm_pi(measured_phase - (float)M_PI);

                float current_jitter = std::fabs(wrap_pm_pi(phase_err - last_phase_err));
                last_phase_err = phase_err;
                if (diag) diag->chroma_jitter = 0.95f * diag->chroma_jitter + 0.05f * current_jitter;

                // 2nd-order PLL with clean physical bounds
                fsc_dp += 0.00002f * phase_err;
                fsc_dp = std::clamp(fsc_dp, -0.0005f, 0.0005f);
                fsc_phase += 0.20f * phase_err;
                fsc_phase = wrap_pm_pi(fsc_phase);

                d_phi = 2.0f * (float)M_PI * fsc_norm + fsc_dp;
                d_cos = std::cos(d_phi);
                d_sin = std::sin(d_phi);
            }
            
            if (diag) {
                diag->burst_amp = burst_amp;
                diag->avg_burst_amp = avg_burst_amp;
                diag->color_locked = color_valid ? 1 : 0;
                diag->subcarrier_err_hz = (fsc_dp / (2.0f * (float)M_PI)) * fs_vid_rate;

                float v_pp = std::max(0.1f, white_level - sync_level);
                float rms_noise = std::sqrt(std::max(1e-6f, noise_variance));
                float current_snr = 20.0f * std::log10(v_pp / rms_noise);
                if (timing_stable && current_snr > 2.0f && current_snr < 55.0f) {
                    diag->snr_db = 0.98f * diag->snr_db + 0.02f * current_snr;
                }
            }
        }

        // Generate aligned oscillator across the entire line for demodulation
        float c_cos = std::cos(fsc_phase + hue_rad);
        float c_sin = std::sin(fsc_phase + hue_rad);
        for (int i = 0; i < lineN; i++) {
            osc_cos[i] = c_cos; osc_sin[i] = c_sin;
            float n_cos = c_cos * d_cos - c_sin * d_sin;
            float n_sin = c_sin * d_cos + c_cos * d_sin;
            if ((i & 63) == 0) {
                float norm = 0.5f * (3.0f - (n_cos * n_cos + n_sin * n_sin)); 
                n_cos *= norm; n_sin *= norm;
            }
            c_cos = n_cos; c_sin = n_sin;
        }

        int actual_len = (orig_len > 0) ? orig_len : lineN;
        fsc_phase += (float)actual_len * d_phi;
        fsc_phase = wrap_pm_pi(fsc_phase);

        // Sample i of this line is start_frac past its line's start; the same
        // place in the line before is its sample i + (start_frac - c_prev_frac).
        float* cc = C_raw[c_flip] + C_PAD;
        const float* cp = C_raw[c_flip ^ 1] + C_PAD;
        const float c_shift = c_prev_valid ? std::clamp(start_frac - c_prev_frac, -1.0f, 1.0f) : 0.0f;
        const int c_step = (c_shift >= 0.0f) ? 1 : -1;
        const float cw1 = std::fabs(c_shift), cw0 = 1.0f - cw1;

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        // 7-tap FIR with exact mathematical zero at fSC (3.579545 MHz) and -6 dB rolloff at Nyquist:
        // H(w_sc) = h3 - 2*h1 = 0.375 - 2*(0.1875) = 0.000000 (-inf dB subcarrier rejection)
        // H(pi) = h3 - 2*h2 + 2*h1 - 2*h0 = 0.500 (-6.0 dB attenuation at Nyquist to reject high-freq FM discriminator noise)
        NeonFir7 fir_y(-0.0625f * y_scale, 0.1875f * y_scale, 0.1875f * y_scale, 0.375f * y_scale);
        NeonFir7 fir_u(0.052f, 0.124f, 0.205f, 0.238f);
        NeonFir7 fir_v(0.052f, 0.124f, 0.205f, 0.238f);

        float32x4_t v_blank = vdupq_n_f32(current_blank);
        float32x4_t v_half  = vdupq_n_f32(0.5f);
        
        float32x4_t v_remod_gain = vdupq_n_f32(color_valid ? 1.0f : 0.0f);
        float32x4_t v_gain_u_2x = vdupq_n_f32(gain_sat * 1.146f * 2.0f);
        float32x4_t v_gain_v_2x = vdupq_n_f32(gain_sat * 0.813f * 2.0f);

        float32x4_t v_h0 = vdupq_n_f32(0.125f);
        float32x4_t v_h2 = vdupq_n_f32(0.25f); 
        const float32x4_t v_cw0 = vdupq_n_f32(cw0), v_cw1 = vdupq_n_f32(cw1);

        float init_hist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float32x4_t prev1 = vld1q_f32(init_hist);
        float32x4_t prev2 = vld1q_f32(init_hist);

        int i = 0;
        for (; i <= lineN - 4; i += 4) {
            float32x4_t v_in = vld1q_f32(&ln[i]);
            float32x4_t v_comp = vsubq_f32(v_in, v_blank);

            // Shift 8 samples of history across registers (0 memory loads)
            float32x4_t v_z0 = v_comp;
            float32x4_t v_z2 = vextq_f32(prev1, v_comp, 2);
            float32x4_t v_z4 = prev1;
            float32x4_t v_z6 = vextq_f32(prev2, prev1, 2);
            float32x4_t v_z8 = prev2;

            prev2 = prev1;
            prev1 = v_comp;

            // 9-Tap Horizontal Bandpass (Odd taps are zero, reducing MACs)
            float32x4_t sum08 = vaddq_f32(v_z0, v_z8);
            float32x4_t sum26 = vaddq_f32(v_z2, v_z6);
            float32x4_t v_chroma = vmulq_f32(sum08, v_h0);
            v_chroma = vmlsq_f32(v_chroma, sum26, v_h2); // Subtract taps 2 and 6
            v_chroma = vmlaq_f32(v_chroma, v_z4, v_h2);  // Add tap 4
            
            float32x4_t v_c_prev = vmlaq_f32(vmulq_f32(vld1q_f32(&cp[i]), v_cw0),
                                             vld1q_f32(&cp[i + c_step]), v_cw1);
            vst1q_f32(&cc[i], v_chroma);

            // 2-line vertical comb filter in RF/chroma domain:
            // Subcarrier inverts 180° on adjacent lines, so C[k] - C[k-1] adds chroma and cancels luma!
            float32x4_t v_c_clean = vmulq_f32(vsubq_f32(v_chroma, v_c_prev), v_half);

            // Clean luma by subtracting comb-filtered chroma from delayed center tap:
            // (Y + C) - C = Y (exact subcarrier notch with ZERO remodulation beat moiré)
            float32x4_t v_luma = vsubq_f32(v_z4, vmulq_f32(v_c_clean, v_remod_gain));

            float32x4_t v_sin = vld1q_f32(&osc_sin[i]);
            float32x4_t v_cos = vld1q_f32(&osc_cos[i]);
            
            // Demodulate clean chroma with phase-locked subcarrier:
            float32x4_t v_u_raw = vmulq_f32(v_c_clean, v_sin);
            float32x4_t v_v_raw = vmulq_f32(v_c_clean, v_cos);

            float32x4_t v_u_out = vmulq_f32(v_u_raw, v_gain_u_2x);
            float32x4_t v_v_out = vmulq_f32(v_v_raw, v_gain_v_2x);

            float32x4_t v_y_filt = fir_y.step(v_luma);
            float32x4_t v_u_filt = fir_u.step(v_u_out);
            float32x4_t v_v_filt = fir_v.step(v_v_out);

            vst1q_f32(&Y_line[i], v_y_filt);
            vst1q_f32(&U_line[i], v_u_filt);
            vst1q_f32(&V_line[i], v_v_filt);
        }

        // Scalar fallback for the tail (Flushes the NEON history buffers)
        float hist[8];
        hist[7] = vgetq_lane_f32(prev2, 0);
        hist[6] = vgetq_lane_f32(prev2, 1);
        hist[5] = vgetq_lane_f32(prev2, 2);
        hist[4] = vgetq_lane_f32(prev2, 3);
        hist[3] = vgetq_lane_f32(prev1, 0);
        hist[2] = vgetq_lane_f32(prev1, 1);
        hist[1] = vgetq_lane_f32(prev1, 2);
        hist[0] = vgetq_lane_f32(prev1, 3);

        for (; i < lineN; i++) {
            float comp = ln[i] - current_blank;
            
            float z8 = hist[7];
            float z6 = hist[5];
            float z4 = hist[3];
            float z2 = hist[1];
            float z0 = comp;

            for(int k=7; k>0; k--) hist[k] = hist[k-1];
            hist[0] = comp;

            float chroma = 0.125f * (z0 + z8) - 0.25f * (z2 + z6) + 0.25f * z4;
            float c_prev = cw0 * cp[i] + cw1 * cp[i + c_step];
            cc[i] = chroma;
            float c_clean = (chroma - c_prev) * 0.5f;

            float y_raw = z4 - (color_valid ? c_clean : 0.0f);
            float u_raw = c_clean * osc_sin[i];
            float v_raw = c_clean * osc_cos[i];

            Y_line[i] = y_raw * y_scale;
            U_line[i] = u_raw * gain_sat * 1.146f * 2.0f;
            V_line[i] = v_raw * gain_sat * 0.813f * 2.0f;
        }
#else
        // 7-tap FIR with exact mathematical zero at fSC (3.579545 MHz) and -6 dB rolloff at Nyquist:
        ScalarFir7 fir_y(-0.0625f * y_scale, 0.1875f * y_scale, 0.1875f * y_scale, 0.375f * y_scale);
        ScalarFir7 fir_u(0.052f, 0.124f, 0.205f, 0.238f);
        ScalarFir7 fir_v(0.052f, 0.124f, 0.205f, 0.238f);

        float hist[8] = {0.0f};
        for (int i = 0; i < lineN; i++) {
            float comp = ln[i] - current_blank;
            
            float z8 = hist[7];
            float z6 = hist[5];
            float z4 = hist[3];
            float z2 = hist[1];
            float z0 = comp;

            for(int k=7; k>0; k--) hist[k] = hist[k-1];
            hist[0] = comp;

            float chroma = 0.125f * (z0 + z8) - 0.25f * (z2 + z6) + 0.25f * z4;
            float c_prev = cw0 * cp[i] + cw1 * cp[i + c_step];
            cc[i] = chroma;
            float c_clean = (chroma - c_prev) * 0.5f;

            float y_raw = z4 - (color_valid ? c_clean : 0.0f);
            float u_raw = c_clean * osc_sin[i];
            float v_raw = c_clean * osc_cos[i];

            float u_out = u_raw * gain_sat * 1.146f * 2.0f;
            float v_out = v_raw * gain_sat * 0.813f * 2.0f;

            Y_line[i] = fir_y.step(y_raw);
            U_line[i] = fir_u.step(u_out);
            V_line[i] = fir_v.step(v_out);
        }
#endif

        if (out_line < OUT_H) {
            // Each pixel from where it falls in this line's samples, the line's
            // own start_frac taken off so that every line's pixels are at the
            // same place in the picture. Between samples: a cubic through four
            // of them for brightness (taking the nearest one instead beat with
            // fine detail into a ripple some 8 pixels wide), a straight line
            // for the colour, which is low-passed already.
            alignas(64) float ypix[OUT_W + 16];
            alignas(64) float upix[OUT_W / 2 + 8], vpix[OUT_W / 2 + 8];
            const bool colour_out = !no_color && color_valid;
            for (int x = 0; x < OUT_W; x++) {
                const float p = xpos[x] - start_frac;
                const int i0 = (int)p;
                const float f = p - (float)i0;
                const float f2 = f * f, f3 = f2 * f;
                const float* y = &Y_line[i0];
                ypix[x] = (-0.5f * f3 + f2 - 0.5f * f) * y[-1] + (1.5f * f3 - 2.5f * f2 + 1.0f) * y[0]
                        + (-1.5f * f3 + 2.0f * f2 + 0.5f * f) * y[1] + (0.5f * f3 - 0.5f * f2) * y[2];
            }
            for (int x = 0; x < OUT_W; x += 2) {
                if (!colour_out) { upix[x >> 1] = 0.0f; vpix[x >> 1] = 0.0f; continue; }
                const float p = 0.5f * (xpos[x] + xpos[x + 1]) - start_frac;
                const int i0 = (int)p;
                const float f = p - (float)i0;
                upix[x >> 1] = U_line[i0] + (U_line[i0 + 1] - U_line[i0]) * f;
                vpix[x >> 1] = V_line[i0] + (V_line[i0 + 1] - V_line[i0]) * f;
            }

            // Colour is sent in a narrow band and cannot change within a few
            // pixels. Where brightness swings through most of its range that
            // fast (the strokes of on-screen text, white with a black outline)
            // what comes out of the colour band is brightness detail taken for
            // colour: the fringes beside the letters. There the colour is
            // faded out: fully where brightness spans 80 % of black to white
            // within 4 pixels either side, not at all under 50 %.
            if (colour_out && edge_colour) {
                constexpr int PAIRS = OUT_W / 2;
                float lo[PAIRS + 4], hi[PAIRS + 4];
                for (int i = 0; i < PAIRS; i++) {
                    lo[i + 2] = std::min(ypix[2 * i], ypix[2 * i + 1]);
                    hi[i + 2] = std::max(ypix[2 * i], ypix[2 * i + 1]);
                }
                lo[0] = lo[1] = lo[2]; hi[0] = hi[1] = hi[2];
                lo[PAIRS + 2] = lo[PAIRS + 3] = lo[PAIRS + 1]; hi[PAIRS + 2] = hi[PAIRS + 3] = hi[PAIRS + 1];
                constexpr float FULL = 219.0f;   // black to white, in the units of ypix
                for (int i = 0; i < PAIRS; i++) {
                    const float mn = std::min(std::min(std::min(lo[i], lo[i + 1]), std::min(lo[i + 2], lo[i + 3])), lo[i + 4]);
                    const float mx = std::max(std::max(std::max(hi[i], hi[i + 1]), std::max(hi[i + 2], hi[i + 3])), hi[i + 4]);
                    const float keep = 1.0f - std::clamp(((mx - mn) - 0.5f * FULL) / (0.3f * FULL), 0.0f, 1.0f);
                    upix[i] *= keep;
                    vpix[i] *= keep;
                }
            }

            uint8_t* row0 = row_cur;
            int x = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            const float32x4_t v_y_off = vdupq_n_f32(16.0f);
            const float32x4_t v_uv_off = vdupq_n_f32(128.0f);
            for (; x <= OUT_W - 16; x += 16) {
                const float32x4x2_t ya = vld2q_f32(&ypix[x]);       // even pixels, odd pixels
                const float32x4x2_t yb = vld2q_f32(&ypix[x + 8]);
                auto to_u8 = [](float32x4_t a, float32x4_t b) {
                    return vqmovun_s16(vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(a)), vqmovn_s32(vcvtaq_s32_f32(b))));
                };
                uint8x8x4_t yuyv;
                yuyv.val[0] = to_u8(vaddq_f32(ya.val[0], v_y_off), vaddq_f32(yb.val[0], v_y_off));
                yuyv.val[1] = to_u8(vaddq_f32(vld1q_f32(&upix[x >> 1]), v_uv_off),
                                    vaddq_f32(vld1q_f32(&upix[(x >> 1) + 4]), v_uv_off));
                yuyv.val[2] = to_u8(vaddq_f32(ya.val[1], v_y_off), vaddq_f32(yb.val[1], v_y_off));
                yuyv.val[3] = to_u8(vaddq_f32(vld1q_f32(&vpix[x >> 1]), v_uv_off),
                                    vaddq_f32(vld1q_f32(&vpix[(x >> 1) + 4]), v_uv_off));
                vst4_u8(row0 + x * 2, yuyv);
            }
#endif
            for (; x < OUT_W; x += 2) {
                row0[x * 2 + 0] = u8_sat(16 + (int)std::lrintf(ypix[x]));
                row0[x * 2 + 1] = u8_sat(128 + (int)std::lrintf(upix[x >> 1]));
                row0[x * 2 + 2] = u8_sat(16 + (int)std::lrintf(ypix[x + 1]));
                row0[x * 2 + 3] = u8_sat(128 + (int)std::lrintf(vpix[x >> 1]));
            }
            if (lines) lines->line(out_line / 2, line_flags(!no_color && color_valid, false), cur_arrival_ns, row_cur);
            place_row(row_cur);
            // This line is now "the line before" for the comb.
            c_flip ^= 1;
            c_prev_frac = start_frac;
            c_prev_valid = true;
            out_line += 2;
        }
    }
};

static inline DiscMode parse_disc(const std::string& s) {
    if (s == "atan2") return DiscMode::Atan2;
    return DiscMode::Ratio;
}

static std::atomic<bool>* g_stop_ptr = nullptr;
static void sig_handler(int) {
    if (g_stop_ptr) g_stop_ptr->store(false, std::memory_order_release);
}

int main(int argc, char** argv) {
    if (has_arg(argc, argv, "--help")) { usage(); return 0; }

    static char stdout_buf[1 << 20];
    std::setvbuf(stdout, stdout_buf, _IOFBF, sizeof(stdout_buf));

    const std::string driver = get_str(argc, argv, "--driver", "");
    const std::string serial = get_str(argc, argv, "--serial", "");
    const std::string antenna = get_str(argc, argv, "--antenna", "");
    const std::string extraArgs = get_str(argc, argv, "--args", "");

    int chan = (int)get_i64(argc, argv, "--chan", 0);
    const std::string ch = get_str(argc, argv, "--ch", "R5");
    double freq = get_dbl(argc, argv, "--freq", 0.0);
    if (freq <= 0.0 && !ch.empty()) {
        freq = fpv_channel_hz(ch);
        if (freq <= 0.0) {
            std::cerr << "Unknown channel '" << ch << "'. Use R1..R8, A1..A8, B1..B8, E1..E8, F1..F8.\n";
        }
    }
    double rate = get_dbl(argc, argv, "--rate", FS_IQ_DEFAULT);
    double gain = get_dbl(argc, argv, "--gain", -1.0);
    double bw   = get_dbl(argc, argv, "--bw", -1.0);
    const std::string low_if_arg = get_str(argc, argv, "--low_if", "");
    if (!low_if_arg.empty() && low_if_arg != "lo" && low_if_arg != "hi" && low_if_arg != "off") {
        std::cerr << "--low_if takes lo, hi or off\n";
        return 1;
    }
    const int low_if_side = (low_if_arg == "lo") ? 1 : (low_if_arg == "hi") ? -1 : 0;
    // What the receiver is tuned to, for a channel at f: f + low_if_shift_hz.
    const double low_if_shift_hz = -(double)low_if_side * rate * 0.25;
    // The channel's three widths: kept to / gone by, MHz. --low_if_pass and
    // --low_if_stop give one width for all three; --channel picks one for good.
    double low_if_pass_hz[LowIf::SETS] = {4.5e6, 3.8e6, 3.2e6};
    double low_if_stop_hz[LowIf::SETS] = {7.4e6, 6.4e6, 5.6e6};
    const std::string channel_arg = get_str(argc, argv, "--channel", "auto");
    int channel_fixed = (channel_arg == "wide") ? 0 : (channel_arg == "middle") ? 1 : (channel_arg == "narrow") ? 2 : -1;
    if (channel_fixed < 0 && channel_arg != "auto") { std::cerr << "--channel takes auto, wide, middle or narrow\n"; return 1; }
    if (has_arg(argc, argv, "--low_if_pass") || has_arg(argc, argv, "--low_if_stop")) {
        const double pass = get_dbl(argc, argv, "--low_if_pass", 4.5) * 1.0e6;
        const double stop = get_dbl(argc, argv, "--low_if_stop", 7.4) * 1.0e6;
        for (int k = 0; k < LowIf::SETS; k++) { low_if_pass_hz[k] = pass; low_if_stop_hz[k] = stop; }
        channel_fixed = 0;
    }
    // Clicks in a tenth of a second at which the next narrower width is taken
    // (from the widest, from the middle one), and under which, for a second,
    // the next wider one is taken again (from the narrowest, from the middle
    // one). A recording with noise 14 dB under the carrier in 12 MHz has 69
    // clicks a tenth with the widest and 40 with the middle width; at 11 dB
    // 352 and 219, and 247 with the narrowest; a strong signal has none.
    const double chan_narrower[2] = {get_dbl(argc, argv, "--channel_clicks_middle", 60.0),
                                     get_dbl(argc, argv, "--channel_clicks_narrow", 200.0)};
    const double chan_wider[2] = {80.0, 15.0};       // from the narrowest; from the middle one

    bool no_color = has_arg(argc, argv, "--no_color");
    bool no_dpll = has_arg(argc, argv, "--no_dpll");

    std::string bypass_iir = get_str(argc, argv, "--bypass_iir", "");
    std::string disc_s = get_str(argc, argv, "--disc", "atan2");
    DiscMode disc = parse_disc(disc_s);

    size_t read_samps = (size_t)get_i64(argc, argv, "--read_samps", 65536);
    if (read_samps < 4096) read_samps = 4096;

    int flush_frames = (int)get_i64(argc, argv, "--flush_frames", 0);
    int hsync_min = (int)get_i64(argc, argv, "--hsync_min", 20);
    int hsync_max = (int)get_i64(argc, argv, "--hsync_max", 100);
    
    float dpll_kp = (float)get_dbl(argc, argv, "--dpll_kp", 0.005);
    float dpll_ki = (float)get_dbl(argc, argv, "--dpll_ki", 0.00001);
    float hue_deg    = (float)get_dbl(argc, argv, "--hue", 0.0);
    float saturation = (float)get_dbl(argc, argv, "--sat", 1.0);

    double diag_hz = get_dbl(argc, argv, "--diag_hz", 2.0);
    if (diag_hz < 0.1) diag_hz = 0.1;

    const std::string dump_ppm_dir = get_str(argc, argv, "--dump_ppm", "");
    int dump_count = (int)get_i64(argc, argv, "--dump_count", 0);
    int dump_after = (int)get_i64(argc, argv, "--dump_after", 8);
    const std::string dump_fm_path = get_str(argc, argv, "--dump_fm", "");
    long long dump_fm_samps = get_i64(argc, argv, "--dump_fm_samps", 2000000);
    const std::string dump_iq_path = get_str(argc, argv, "--dump_iq", "");
    long long dump_iq_samps = get_i64(argc, argv, "--dump_iq_samps", 262144);
    const std::string dump_lines_path = get_str(argc, argv, "--dump_lines", "");
    int dump_nlines = (int)get_i64(argc, argv, "--dump_nlines", 32);
    bool dump_stop = has_arg(argc, argv, "--dump_stop");
    double duration = get_dbl(argc, argv, "--duration", 0.0);
    const std::string iq_file = get_str(argc, argv, "--iq_file", "");
    const bool iq_pace = has_arg(argc, argv, "--iq_pace");
    const std::string line_udp = get_str(argc, argv, "--line_udp", "");

    long long bytes_per_line = get_i64(argc, argv, "--bytes_per_line", -1);
    long long lines = get_i64(argc, argv, "--lines", -1);
    long long dt = get_i64(argc, argv, "--dt", -1);

#ifndef NTSC_NO_SOAPY
    SoapySDR::Kwargs args;
    if (!driver.empty()) args["driver"] = driver;
    if (!serial.empty()) args["serial"] = serial;

    if (!extraArgs.empty()) {
        size_t start = 0;
        while (start < extraArgs.size()) {
            size_t comma = extraArgs.find(',', start);
            std::string kv = extraArgs.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            size_t eq = kv.find('=');
            if (eq != std::string::npos) args[kv.substr(0, eq)] = kv.substr(eq + 1);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }

    if (bytes_per_line > 0) args["bytes_per_line"] = std::to_string(bytes_per_line);
    if (lines > 0)          args["lines"] = std::to_string(lines);
    if (dt > 0)             args["dt"] = std::to_string(dt);
#endif

    try {
        // A recording replaces the radio altogether: nothing is opened or tuned.
        FILE* iq_f = nullptr;
        if (!iq_file.empty()) {
            iq_f = std::fopen(iq_file.c_str(), "rb");
            if (!iq_f) { std::cerr << "cannot read " << iq_file << "\n"; return 1; }
        }
        // Off line, keep every sample and every picture; played at real speed
        // (--iq_pace) or from the radio, drop when behind.
        const bool lossless = iq_f && !iq_pace;

#ifndef NTSC_NO_SOAPY
        SoapySDR::Device* dev = nullptr;
        SoapySDR::Stream* stream = nullptr;
        bool stream_active = false;
        if (!iq_f) {
            dev = SoapySDR::Device::make(args);
            if (!dev) { std::cerr << "SoapySDR::Device::make failed.\n"; return 1; }

            if (freq > 0.0) dev->setFrequency(SOAPY_SDR_RX, chan, freq + low_if_shift_hz);
            dev->setSampleRate(SOAPY_SDR_RX, chan, rate);
            if (bw > 0.0) dev->setBandwidth(SOAPY_SDR_RX, chan, bw);
            if (gain >= 0.0) dev->setGain(SOAPY_SDR_RX, chan, gain);
            if (!antenna.empty()) dev->setAntenna(SOAPY_SDR_RX, chan, antenna);

            if (!bypass_iir.empty()) dev->writeSetting("bypass_iir", bypass_iir);

            stream = dev->setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32, {(long unsigned int)chan});
            if (!stream) {
                std::cerr << "setupStream failed.\n";
                SoapySDR::Device::unmake(dev);
                return 1;
            }

            int activate_rc = dev->activateStream(stream);
            if (activate_rc != 0) {
                std::cerr << "activateStream failed: " << activate_rc << "\n";
                dev->closeStream(stream);
                SoapySDR::Device::unmake(dev);
                return 1;
            }
            stream_active = true;
        }
#else
        if (!iq_f) {
            std::cerr << "Built without SoapySDR: give a recording with --iq_file.\n";
            return 1;
        }
#endif

        double fs_vid = rate / 2.0;
        VideoTiming timing(fs_vid);

        if (iq_f) {
            std::cerr << "Decoding recording " << iq_file
                      << (iq_pace ? " at real speed\n" : " (every sample and picture kept)\n");
        } else {
            std::cerr << "SoapySDR RX started (CF32)\n";
        }
        std::cerr << "  rate(iq)  = " << rate << "\n";
        LowIf low_if;
        if (low_if_side != 0) {
            low_if.setup(low_if_side, rate, low_if_pass_hz, low_if_stop_hz);
            if (channel_fixed >= 0) low_if.cur = channel_fixed;
        }
        ClickRepair clicks;
        clicks.area = (float)get_dbl(argc, argv, "--click_area", 4.2);
        const bool click_repair = !has_arg(argc, argv, "--no_click_repair") && disc == DiscMode::Atan2;
        // The width of the channel goes by the clicks: they are what a
        // narrower channel is there to prevent, and they tell a weak signal
        // from a strong one that merely varies in size (a first version
        // judged by how much the samples' size varied, and on a signal moving
        // about indoors it sat on the narrowest width four fifths of the
        // time whatever the strength).
        uint64_t ch_samples = 0, ch_clicks = 0;
        int ch_quiet = 0;                   // tenths of a second in a row with few enough clicks to widen
        std::cerr << "  rate(vid) = " << fs_vid << "\n";
        std::cerr << "  no_color  = " << (no_color ? "true" : "false") << "\n";
        std::cerr << "  dpll      = " << (!no_dpll ? "true" : "false") << " (Kp=" << dpll_kp << ", Ki=" << dpll_ki << ")\n";
        std::cerr << "  read_samps= " << read_samps << "\n";

        Diag diag;
        FastDecim2 hb;
        DeemphasisCCIR405 deemph(fs_vid);
        MedianFilter3 fm_med;
        std::atomic<int> tune_request_mhz{0};
        std::atomic<uint64_t> signal_generation{0};
        NtscDecoder ntsc(no_color, &diag, flush_frames, hue_deg, saturation, fs_vid);
        ntsc.tune_request_mhz = &tune_request_mhz;
        ntsc.swap_fields = has_arg(argc, argv, "--swap_fields");
        ntsc.flywheel = !has_arg(argc, argv, "--no_flywheel");
        // 33.37 ms from one field to the next of the same parity.
        ntsc.hold_fields = (int)std::clamp(std::lround(get_dbl(argc, argv, "--hold_ms", 100.0) / 33.37), 0L, 200L);
        ntsc.line_double = has_arg(argc, argv, "--line_double");
        ntsc.edge_colour = !has_arg(argc, argv, "--no_edge_colour");
        ntsc.white_fixed_ire = (float)std::clamp(get_dbl(argc, argv, "--white", 0.0), 0.0, 250.0);
        LineSender line_sender;
        if (!line_udp.empty()) {
            std::string err;
            line_sender.diag = &diag;
            if (!line_sender.open(line_udp, err)) {
                std::cerr << "--line_udp " << line_udp << ": " << err << "\n";
                return 1;
            }
            ntsc.lines = &line_sender;
            std::cerr << "  line_udp  = " << line_udp << " (one datagram a line, uncompressed)\n";
        }
        bool write_stdout = has_arg(argc, argv, "--stdout") || 
            (!has_arg(argc, argv, "--no_stdout") && dump_ppm_dir.empty() && !isatty(fileno(stdout)));
        ntsc.write_stdout = write_stdout;
        if (write_stdout) {
#ifdef F_SETPIPE_SZ
            fcntl(fileno(stdout), F_SETPIPE_SZ, 1048576);
#endif
            ntsc.display = std::make_unique<DisplayWorker>(flush_frames, &diag);
            ntsc.display->lossless = lossless;
        }
        std::cerr << "  stdout    = " << (write_stdout ? "enabled (decoupled async non-blocking)" : "disabled (TTY/dump_ppm/suppressed)") << "\n";

        LineDpll dpll(&diag, timing, (float)fs_vid);
        dpll.set_gains(dpll_kp, dpll_ki);
        dpll.hsync_min = hsync_min;
        dpll.hsync_max = hsync_max;
        ntsc.dpll = &dpll;

        const std::string frame_log_path = get_str(argc, argv, "--frame_log", "");
        FILE* frame_log_f = nullptr;
        if (!frame_log_path.empty()) {
            frame_log_f = std::fopen(frame_log_path.c_str(), "w");
            if (frame_log_f) {
                std::fprintf(frame_log_f, "frame,time,h_ok,h_bad,h_missed,v_half,lines,dpll_err,n_est,locked,age_first_ms,age_last_ms,boundary,vsync_phase,field_samples\n");
                ntsc.frame_log_f = frame_log_f;
                ntsc.t_epoch = std::chrono::steady_clock::now();
                std::cerr << "  frame_log = " << frame_log_path << "\n";
            }
        }

        // Buffers
        std::vector<std::complex<float>> rxbuf(read_samps);
        std::vector<float> dembuf(read_samps);
        std::vector<float> vidbuf(read_samps); 

        // One queue crosses the producer/consumer boundary. Keep raw IQ in the
        // Soapy read buffer and demodulate it in place on the producer side;
        // queueing IQ added two 229 MB/s memory copies with no useful feature.
        // video_queue holds ~36.6 ms of decimated composite samples.
        SpscQueue<float> video_queue(524288);
        // One entry per block read: when it arrived, and the count of composite
        // samples queued up to its end. Lets the consumer date what it decodes.
        SpscQueue<BlockStamp> stamp_queue(4096);
        std::vector<int16_t> iq_raw(iq_f ? read_samps * 2 : 0);
        std::atomic<bool> running{true};
        g_stop_ptr = &running;
        std::signal(SIGINT, sig_handler);
        std::signal(SIGTERM, sig_handler);
        std::atomic<int> dumps_pending{0};

        FILE* dump_iq_f = nullptr;
        FILE* dump_fm_f = nullptr;
        FILE* dump_lines_f = nullptr;
        long long iq_left = 0;
        long long fm_left = 0;
        std::atomic<int> lines_left{0};

        auto open_dump = [&](FILE** fp, const std::string& path, const char* tag) -> bool {
            if (path.empty()) return false;
            *fp = std::fopen(path.c_str(), "wb");
            if (!*fp) {
                std::cerr << "cannot write " << tag << " " << path << "\n";
                return false;
            }
            dumps_pending.fetch_add(1, std::memory_order_relaxed);
            std::cerr << "  " << tag << " = " << path << "\n";
            return true;
        };
        if (open_dump(&dump_iq_f, dump_iq_path, "dump_iq")) iq_left = dump_iq_samps;
        if (open_dump(&dump_fm_f, dump_fm_path, "dump_fm")) fm_left = dump_fm_samps;
        if (open_dump(&dump_lines_f, dump_lines_path, "dump_lines"))
            lines_left.store(dump_nlines, std::memory_order_relaxed);

        auto finish_dump = [&](FILE** fp) {
            if (*fp) {
                std::fclose(*fp);
                *fp = nullptr;
                dumps_pending.fetch_sub(1, std::memory_order_relaxed);
            }
        };

        if (!dump_ppm_dir.empty()) {
            if (mkdir(dump_ppm_dir.c_str(), 0755) != 0 && errno != EEXIST) {
                std::cerr << "mkdir " << dump_ppm_dir << " failed\n";
            }
            ntsc.dump_dir = dump_ppm_dir;
            ntsc.dump_count = dump_count;
            ntsc.dump_after = dump_after;
            ntsc.stop_flag = &running;
            std::cerr << "  dump_ppm = " << dump_ppm_dir
                      << " after " << dump_after << " frames, count=" << dump_count << "\n";
        }

        bool use_deemph = !has_arg(argc, argv, "--no_deemph");

        // --auto_gain: the gain is set from here, through FPGA register 0x6A
        // (the gain in dB; writing it also switches the FPGA's own AGC off).
        // That AGC lowers the gain when the signal grows and then leaves it
        // there: after a strong moment the level stayed 8 to 10 dB under its
        // target for as long as the stream ran, down where too few bits are
        // left. Here the level of each tenth of a second is compared with the
        // target, and the gain moved by what is missing (at most 12 dB down or
        // 9 dB up at a time) once that has been more than 3 dB for half a
        // second: a short fade as an antenna or the camera moves is over
        // sooner, and following one costs two changes of gain. More than 8 dB
        // off is acted on after two tenths: carried about, a transmitter's
        // level moved 20 dB within a few seconds, and at half a second the
        // gain ran behind it, down to -32 dBFS where the 8-bit samples leave
        // about three steps. Samples at full scale bring the gain 6 dB down at
        // once.
        const double auto_gain_dbfs = get_dbl(argc, argv, "--auto_gain", 1.0);
        bool auto_gain = has_arg(argc, argv, "--auto_gain") && auto_gain_dbfs <= 0.0;
        int rx_gain = (gain >= 0.0) ? (int)std::lround(gain) : 24;
        double ag_power = 0.0;
        uint64_t ag_count = 0, ag_clipped = 0;
        int ag_out = 0;      // tenths of a second in a row outside the 3 dB: above 0 too weak, under 0 too strong
        // Overload. With the gain far too high for a strong signal this
        // receiver does not clip: its output drops to what it gives with
        // nothing connected, under its own noise. To the rules below that
        // reads as too weak, and the gain stayed at 60 dB: a transmitter
        // switched on beside the receiver gave no picture for 40 s, until its
        // signal happened to dip. At 56 dB and more the receiver's noise alone
        // is over -29 dBFS; a level under -34 there for two tenths of a second
        // can only be this. The gain is then taken down 8 dB a tenth until
        // something shows (or to 8 dB, when there was nothing after all).
        constexpr int AG_CHOKE_GAIN = 56;
        constexpr double AG_CHOKE_DBFS = -34.0;
        int ag_choked = 0;       // tenths of a second in a row like that
        bool ag_search = false;  // going down to find the signal
        auto ag_since = std::chrono::steady_clock::now();
        auto ag_read_back = ag_since;                    // when the gain register was last compared with rx_gain
#ifndef NTSC_NO_SOAPY
        if (auto_gain && dev) {
            rx_gain = std::clamp(rx_gain, 0, 60);
            dev->writeRegister("FPGA", 0x6A, (unsigned)rx_gain);
            diag.rx_gain.store(rx_gain, std::memory_order_relaxed);
            std::cerr << "  auto_gain = " << auto_gain_dbfs << " dBFS, starting at " << rx_gain << " dB\n";
        } else {
            auto_gain = false;
        }
#else
        auto_gain = false;
#endif
        // ---------------------------------------------------------
        // THREAD 2: CONSUMER (de-emphasis, DPLL, and NTSC decoder)
        // ---------------------------------------------------------
        std::thread consumer_thread([&]() {
            alignas(64) float consumer_buf[8192];
            alignas(64) float line_fixed[MAX_LINE_SAMPS];
            alignas(64) float fixed_line[MAX_LINE_SAMPS];
            int fixed_line_pos = 0;
            
            auto t0 = std::chrono::steady_clock::now();
            auto t_last = t0;
            double diag_period = 1.0 / diag_hz;
            uint64_t samps_since = 0;
            uint64_t seen_signal_generation = signal_generation.load(std::memory_order_acquire);
            uint64_t consumed_total = 0;
            BlockStamp cur_stamp{0, 0};

            while (running.load(std::memory_order_relaxed) || video_queue.read_available() > 0) {
                uint64_t generation = signal_generation.load(std::memory_order_acquire);
                if (generation != seen_signal_generation) {
                    dpll.reset_signal();
                    ntsc.reset_signal();
                    deemph.x1 = 0.0f;
                    deemph.y1 = 0.0f;
                    fixed_line_pos = 0;
                    seen_signal_generation = generation;
                }

                size_t available = video_queue.read_available();
                diag.current_q_level.store(available, std::memory_order_relaxed);
                if (available == 0) {
                    diag.queue_empty_stalls.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    continue;
                }
                // Process in chunks to maintain cache warmth
                size_t chunk = std::min(available, (size_t)8192);
                video_queue.pop(consumer_buf, chunk);
                // The block that the last sample of this chunk came in.
                consumed_total += chunk;
                while (cur_stamp.end < consumed_total && stamp_queue.read_available() > 0) {
                    stamp_queue.pop(&cur_stamp, 1);
                }
                ntsc.cur_arrival_ns = cur_stamp.t_ns;
                samps_since += chunk; 

                // 4. PRE-PROCESSING
                auto t_op_start = std::chrono::steady_clock::now();
                if (use_deemph) {
                    for (size_t i = 0; i < chunk; i++) {
                        consumer_buf[i] = deemph.step(consumer_buf[i]);
                    }
                }
                auto t_op_end = std::chrono::steady_clock::now();
                diag.t_pre_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    t_op_end - t_op_start).count(), std::memory_order_relaxed);

                // 5. DPLL & NTSC DEMODULATION
                t_op_start = std::chrono::steady_clock::now();
                if (no_dpll) {
                    for (size_t i = 0; i < chunk; i++) {
                        fixed_line[fixed_line_pos++] = consumer_buf[i];
                        if (fixed_line_pos == timing.samp_per_line) {
                            ntsc.process_line(fixed_line, false, timing.samp_per_line);
                            fixed_line_pos = 0;
                            diag.lines_out++;
                        }
                    }
                } else {
                    for (size_t i = 0; i < chunk; i++) {
                        bool is_vsync = false;
                        int orig_len = 0; 
                        float start_frac = 0.0f;
                        if (dpll.push(consumer_buf[i], line_fixed, is_vsync, orig_len, start_frac)) {
                            int left = lines_left.load(std::memory_order_relaxed);
                            if (dump_lines_f && left > 0 && diag.lock == 1) {
                                std::fwrite(line_fixed, sizeof(float), (size_t)timing.samp_per_line, dump_lines_f);
                                if (lines_left.fetch_sub(1, std::memory_order_relaxed) == 1) {
                                    finish_dump(&dump_lines_f);
                                    if (dump_stop && dumps_pending.load(std::memory_order_relaxed) == 0)
                                        running.store(false, std::memory_order_release);
                                }
                            }
                            ntsc.process_line(line_fixed, is_vsync, orig_len, start_frac);
                        } else if (is_vsync) {
                            ntsc.process_line(nullptr, true, 0);
                        }
                    }
                }
                t_op_end = std::chrono::steady_clock::now();
                diag.t_ntsc_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    t_op_end - t_op_start).count(), std::memory_order_relaxed);

                // Print Diagnostics from the Consumer Thread
                auto now = std::chrono::steady_clock::now();
                double wall = std::chrono::duration<double>(now - t0).count();
                double since = std::chrono::duration<double>(now - t_last).count();
                if (since >= diag_period) {
                    double proc_sps = ((double)samps_since * 2.0) / since;
                    samps_since = 0;
                    t_last = now;
                    diag.print(rate, wall, since, proc_sps);
                }
            }
            // The totals as they stand at the end: a short run (a recording
            // decoded faster than real time) may end before a report is due.
            {
                auto now = std::chrono::steady_clock::now();
                double wall = std::chrono::duration<double>(now - t0).count();
                double since = std::chrono::duration<double>(now - t_last).count();
                std::cerr << "[done]\n";
                diag.print(rate, wall, since, since > 0.0 ? ((double)samps_since * 2.0) / since : 0.0);
            }
        });

        // ---------------------------------------------------------
        // THREAD 1 / MAIN: SDR read, FM discriminator, and decimator
        // ---------------------------------------------------------
        std::complex<float> fm_prev(1.0f, 0.0f);
        bool reset_fm_on_next_read = false;
        int applied_freq_mhz = (freq > 0.0) ? (int)std::llround(freq / 1.0e6) : 0;
        auto t_start = std::chrono::steady_clock::now();
        uint64_t iq_samples_played = 0, iq_samples_read = 0, iq_prefetched = 0;
        uint64_t queued_total = 0;
        while (running.load(std::memory_order_relaxed)) {
            if (duration > 0.0) {
                double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (wall >= duration) break;
            }

            // Retune only here, between readStream calls, using the same device
            // handle that owns the stream. This replaces the old Lua-spawned
            // quadrf-jtag process, which could contend with SoapySDR and hang.
            int requested_mhz = tune_request_mhz.exchange(0, std::memory_order_acq_rel);
#ifndef NTSC_NO_SOAPY
            if (dev && requested_mhz >= 4900 && requested_mhz <= 6000 &&
                requested_mhz != applied_freq_mhz) {
                auto retune_start = std::chrono::steady_clock::now();
                bool frequency_set = false;
                bool retune_ok = false;
                std::string retune_error;

                try {
                    int rc = dev->deactivateStream(stream);
                    if (rc != 0) {
                        retune_error = "deactivateStream returned " + std::to_string(rc);
                    } else {
                        stream_active = false;

                        // The queue holds at most 36.6 ms. Let the consumer
                        // finish old-frequency samples before resetting lock
                        // state and publishing samples from the new channel.
                        for (int wait = 0;
                             wait < 500 && !video_queue.empty_for_producer();
                             ++wait) {
                            std::this_thread::sleep_for(std::chrono::microseconds(100));
                        }

                        dev->setFrequency(SOAPY_SDR_RX, chan,
                                          (double)requested_mhz * 1.0e6 + low_if_shift_hz);
                        frequency_set = true;
                        rc = dev->activateStream(stream);
                        if (rc == 0) {
                            stream_active = true;
                            retune_ok = true;
                        } else {
                            retune_error = "activateStream returned " + std::to_string(rc);
                        }
                    }
                } catch (const std::exception& ex) {
                    retune_error = ex.what();
                }

                // One retry keeps a transient activation error from leaving
                // the receiver stopped. If frequency programming completed,
                // a successful retry also completes the requested retune.
                if (!stream_active) {
                    try {
                        int rc = dev->activateStream(stream);
                        if (rc == 0) {
                            stream_active = true;
                            if (frequency_set) retune_ok = true;
                        } else {
                            if (!retune_error.empty()) retune_error += "; ";
                            retune_error += "reactivateStream returned " + std::to_string(rc);
                        }
                    } catch (const std::exception& ex) {
                        if (!retune_error.empty()) retune_error += "; ";
                        retune_error += std::string("reactivateStream: ") + ex.what();
                    }
                }

                const uint64_t elapsed_ns = (uint64_t)
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - retune_start).count();
                diag.last_retune_ns.store(elapsed_ns, std::memory_order_relaxed);

                if (retune_ok) {
                    applied_freq_mhz = requested_mhz;
                    hb.reset();
                    reset_fm_on_next_read = true;
                    signal_generation.fetch_add(1, std::memory_order_release);
                    diag.retune_count.fetch_add(1, std::memory_order_relaxed);
                    std::cerr << "[tune] " << requested_mhz << " MHz in "
                              << (double)elapsed_ns * 1.0e-6 << " ms\n";
                } else {
                    diag.retune_failures.fetch_add(1, std::memory_order_relaxed);
                    std::cerr << "[tune] " << requested_mhz << " MHz failed: "
                              << (retune_error.empty() ? "unknown error" : retune_error) << "\n";
                    if (!stream_active) {
                        std::cerr << "[tune] receiver could not be restarted; stopping cleanly\n";
                        running.store(false, std::memory_order_release);
                        break;
                    }
                }
            }
#else
            (void)requested_mhz; (void)applied_freq_mhz;
#endif

            auto t_op_start = std::chrono::steady_clock::now();
            int n = 0;
            if (iq_f) {
                // int16 I,Q pairs, the driver's float value times 32767.
#ifdef __linux__
                // Ask for the next stretch of the file ahead of time: a read that
                // waits for the disk would show up as a late block when pacing.
                if (iq_samples_read >= iq_prefetched) {
                    constexpr off_t AHEAD = (off_t)64 << 20;
                    const off_t pos = (off_t)(iq_samples_read * 4);
                    ::posix_fadvise(fileno(iq_f), pos, 2 * AHEAD, POSIX_FADV_WILLNEED);
                    iq_prefetched = iq_samples_read + (uint64_t)(AHEAD / 4);
                }
#endif
                size_t got = std::fread(iq_raw.data(), 2 * sizeof(int16_t), read_samps, iq_f);
                if (got == 0) break;                       // end of the recording
                iq_samples_read += got;
                constexpr float IQ_SCALE = 1.0f / 32767.0f;
                for (size_t i = 0; i < got; i++) {
                    rxbuf[i] = {(float)iq_raw[2 * i] * IQ_SCALE, (float)iq_raw[2 * i + 1] * IQ_SCALE};
                }
                n = (int)got;
                if (iq_pace) {
                    // Hand the block over when its last sample would have arrived.
                    iq_samples_played += got;
                    std::this_thread::sleep_until(t_start + std::chrono::duration_cast<
                        std::chrono::steady_clock::duration>(std::chrono::duration<double>(
                            (double)iq_samples_played / rate)));
                }
            } else {
#ifndef NTSC_NO_SOAPY
                void* buffs[] = {rxbuf.data()};
                int flags = 0;
                long long timeNs = 0;
                n = dev->readStream(stream, buffs, (int)read_samps, flags, timeNs, 100000);
#endif
            }
            const uint64_t t_block_ns = now_ns();
            diag.read_calls++;
            auto t_op_end = std::chrono::steady_clock::now();
            diag.t_rx_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_op_end - t_op_start).count(), std::memory_order_relaxed);

            if (n == SOAPY_SDR_TIMEOUT) { diag.read_timeouts++; continue; }
            if (n < 0) {
                diag.read_errors++;
                std::cerr << "readStream error: " << n << "\n";
                break;
            }
            if (n == 0) continue;
            diag.read_samps += (uint64_t)n;

            // --auto_gain goes by what the receiver delivered, before any
            // filtering here.
            if (auto_gain) {
                for (int i = 0; i < n; i += 8) {
                    const float I = rxbuf[(size_t)i].real();
                    const float Q = rxbuf[(size_t)i].imag();
                    ag_power += I * I + Q * Q;
                    ag_count++;
                    if (std::fabs(I) > 0.98f || std::fabs(Q) > 0.98f) ag_clipped++;
                }
            }

            if (low_if.side != 0) {
                const auto t_lif = std::chrono::steady_clock::now();
                low_if.run(rxbuf.data(), n);
                diag.t_fm_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_lif).count(), std::memory_order_relaxed);
            }

            if (reset_fm_on_next_read) {
                // Avoid a discriminator impulse between the last sample from
                // the old RF channel and the first sample from the new one.
                fm_prev = rxbuf[0];
                reset_fm_on_next_read = false;
            }

            if (dump_iq_f && iq_left > 0) {
                long long take = std::min<long long>(iq_left, n);
                std::fwrite(rxbuf.data(), sizeof(std::complex<float>), (size_t)take, dump_iq_f);
                iq_left -= take;
                if (iq_left <= 0) {
                    finish_dump(&dump_iq_f);
                    if (dump_stop && dumps_pending.load(std::memory_order_relaxed) == 0)
                        running.store(false, std::memory_order_release);
                }
            }

            // FM discriminator and downsampled diagnostic telemetry.
            t_op_start = std::chrono::steady_clock::now();
            fm_disc_block(fm_prev, rxbuf.data(), n, dembuf.data(), disc);

            float local_fm_peak = 0.0f;
            float local_fm_acc = 0.0f;
            float local_mag_min = 1e9f;
            float local_mag_acc = 0.0f;
            uint32_t local_current_drop = 0;
            {
                std::lock_guard<std::mutex> lock(diag.rf_metrics_mutex);
                local_current_drop = diag.current_dropout_len;
            }
            uint32_t local_max_drop = local_current_drop;
            constexpr float DROP_THR_SQ = 0.05f * 0.05f;

            for (int i = 0; i < n; i += 8) {
                float abs_v = std::fabs(dembuf[(size_t)i]);
                if (abs_v > local_fm_peak) local_fm_peak = abs_v;
                local_fm_acc += dembuf[(size_t)i] * 8.0f;

                float I = rxbuf[(size_t)i].real();
                float Q = rxbuf[(size_t)i].imag();
                float mag_sq = I * I + Q * Q;
                if (mag_sq < DROP_THR_SQ) {
                    local_current_drop += 8;
                    if (local_current_drop > local_max_drop) local_max_drop = local_current_drop;
                } else {
                    local_current_drop = 0;
                }

                // Magnitude is HUD-only telemetry. Sampling it at 0.895 Msps
                // retains ample resolution while avoiding 2.68 million scalar
                // square roots per second. Dropout width still uses the 8-sample grid.
                if ((i & 31) == 0) {
                    float mag = std::sqrt(mag_sq);
                    if (mag < local_mag_min) local_mag_min = mag;
                    local_mag_acc += mag * 32.0f;
                }
            }

            {
                std::lock_guard<std::mutex> lock(diag.rf_metrics_mutex);
                if (local_fm_peak > diag.fm_peak) diag.fm_peak = local_fm_peak;
                if (local_mag_min < diag.iq_mag_min) diag.iq_mag_min = local_mag_min;
                diag.iq_mag_acc += local_mag_acc;
                diag.fm_acc += local_fm_acc;
                diag.fm_count += (uint64_t)n;
                diag.current_dropout_len = local_current_drop;
                if (local_max_drop > diag.max_dropout_len) diag.max_dropout_len = local_max_drop;
            }

            if (click_repair) {
                const int found = clicks.run(dembuf.data(), n);
                ch_clicks += (uint64_t)found;
                diag.clicks.fetch_add((uint64_t)found, std::memory_order_relaxed);
            }

            // Every tenth of a second of samples (counted in samples, so that
            // a recording decodes the same at any speed): the width of the
            // channel. Narrower at once when the clicks call for it, wider
            // only after a second of quiet, so that it does not go to and fro
            // with every fade.
            ch_samples += (uint64_t)n;
            if ((double)ch_samples >= rate * 0.1) {
                const double per_tenth = (double)ch_clicks * (rate * 0.1) / (double)ch_samples;
                if (low_if.side != 0 && channel_fixed < 0 && click_repair) {
                    const int cur = low_if.cur;
                    if (cur < LowIf::SETS - 1 && per_tenth > chan_narrower[cur]) {
                        low_if.cur = cur + 1;
                        ch_quiet = 0;
                    } else if (cur > 0 && per_tenth < chan_wider[LowIf::SETS - 1 - cur]) {
                        if (++ch_quiet >= 10) { low_if.cur = cur - 1; ch_quiet = 0; }
                    } else {
                        ch_quiet = 0;
                    }
                }
                diag.click_rate.store((int)std::lround(per_tenth * 10.0), std::memory_order_relaxed);
                diag.chan_set.store(low_if.side != 0 ? low_if.cur : -1, std::memory_order_relaxed);
                diag.chan_time[std::clamp(low_if.cur, 0, 2)].fetch_add(1, std::memory_order_relaxed);
                ch_samples = 0;
                ch_clicks = 0;
            }

#ifndef NTSC_NO_SOAPY
            if (auto_gain && ag_count > 0 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - ag_since).count() >= 0.1) {
                const double level = 10.0 * std::log10(ag_power / (double)ag_count + 1e-12);
                const double missing = auto_gain_dbfs - level;          // above 0: too weak
                int step = 0;
                if (!ag_search) {
                    ag_choked = (rx_gain >= AG_CHOKE_GAIN && level < AG_CHOKE_DBFS) ? ag_choked + 1 : 0;
                    if (ag_choked >= 2) {
                        ag_search = true;
                        ag_choked = 0;
                        std::cerr << "[gain] level " << level << " dBFS at " << rx_gain
                                  << " dB is under the receiver's own noise: overloaded, going down\n";
                    }
                }
                if (ag_search) {
                    if (level >= AG_CHOKE_DBFS || rx_gain <= 8) ag_search = false;   // found, or nothing there
                    else step = -8;
                    ag_out = 0;
                }
                if (ag_search) {
                    // the step is set
                } else if (ag_clipped * 200 > ag_count) {               // over 0.5 % at full scale
                    step = -6;
                    ag_out = 0;
                } else if (missing > 3.0 || missing < -3.0) {
                    const int side = (missing > 0.0) ? 1 : -1;
                    ag_out = (ag_out * side > 0) ? ag_out + side : side;
                    const int wait = (missing > 8.0 || missing < -8.0) ? 2 : 5;
                    if (ag_out >= wait || ag_out <= -wait) {
                        step = (int)std::lround(std::clamp(missing, -12.0, 9.0));
                        ag_out = 0;
                    }
                } else {
                    ag_out = 0;
                }
                const int want = std::clamp(rx_gain + step, 0, 60);
                if (want != rx_gain) {
                    dev->writeRegister("FPGA", 0x6A, (unsigned)want);
                    std::cerr << "[gain] " << rx_gain << " -> " << want << " dB (level " << level << " dBFS)\n";
                    rx_gain = want;
                    diag.rx_gain.store(rx_gain, std::memory_order_relaxed);
                }
                diag.rx_level_cdb.store((int)std::lround(level * 100.0), std::memory_order_relaxed);

                // The gain is only written when it is to change, so a write
                // that did not take, or another program setting the gain,
                // would leave it wrong for good, above all at the 60 dB end
                // where nothing more is written (a run once showed 14 dB less
                // noise than 60 dB gives). Every 2 s the register is read
                // back and, if it differs, set again and reported.
                if (auto_gain && std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - ag_read_back).count() >= 2.0) {
                    ag_read_back = std::chrono::steady_clock::now();
                    try {
                        const unsigned reg = dev->readRegister("FPGA", 0x6A) & 0xFFu;
                        if (reg != (unsigned)rx_gain) {
                            std::cerr << "[gain] the receiver's gain register reads " << (reg & 0x7Fu) << " dB"
                                      << ((reg & 0x80u) ? " with its own AGC on" : "") << ", not the "
                                      << rx_gain << " dB set here: set again\n";
                            dev->writeRegister("FPGA", 0x6A, (unsigned)rx_gain);
                        }
                    } catch (const std::exception& ex) {
                        std::cerr << "[gain] cannot read the gain register back (" << ex.what() << "): not checked from here on\n";
                        ag_read_back += std::chrono::hours(24 * 365);
                    }
                }
                ag_power = 0.0;
                ag_count = 0;
                ag_clipped = 0;
                ag_since = std::chrono::steady_clock::now();
            }
#endif

            t_op_end = std::chrono::steady_clock::now();
            diag.t_fm_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_op_end - t_op_start).count(), std::memory_order_relaxed);

            // Half-band decimation to the 4*fSC composite-video rate.
            t_op_start = std::chrono::steady_clock::now();
            int nv = hb.process_block(dembuf.data(), n, vidbuf.data());
            t_op_end = std::chrono::steady_clock::now();
            diag.t_decim_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_op_end - t_op_start).count(), std::memory_order_relaxed);

            if (dump_fm_f && fm_left > 0 && nv > 0) {
                long long take = std::min<long long>(fm_left, nv);
                std::fwrite(vidbuf.data(), sizeof(float), (size_t)take, dump_fm_f);
                fm_left -= take;
                if (fm_left <= 0) {
                    finish_dump(&dump_fm_f);
                    if (dump_stop && dumps_pending.load(std::memory_order_relaxed) == 0)
                        running.store(false, std::memory_order_release);
                }
            }

            size_t can_write = video_queue.write_available();
            if (lossless) {
                // Off line: wait for the decoder instead of dropping samples.
                while (can_write < (size_t)nv && running.load(std::memory_order_relaxed)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                    can_write = video_queue.write_available();
                }
            }
            size_t keep = (size_t)nv;
            if (can_write < (size_t)nv) {
                diag.queue_full_stalls.fetch_add(1, std::memory_order_relaxed);
                keep = can_write;
            }
            if (keep > 0) {
                // The stamp goes in first, so the decoder never meets samples
                // it cannot date.
                queued_total += keep;
                BlockStamp stamp{queued_total, t_block_ns};
                if (stamp_queue.write_available() > 0) stamp_queue.push(&stamp, 1);
                video_queue.push(vidbuf.data(), keep);
            }
        }

        running.store(false, std::memory_order_release);
        if (consumer_thread.joinable()) consumer_thread.join();
        finish_dump(&dump_iq_f);
        finish_dump(&dump_fm_f);
        finish_dump(&dump_lines_f);
        if (frame_log_f) {
            std::fclose(frame_log_f);
            frame_log_f = nullptr;
        }
        
        if (iq_f) std::fclose(iq_f);
#ifndef NTSC_NO_SOAPY
        if (dev) {
            if (stream_active) dev->deactivateStream(stream);
            dev->closeStream(stream);
            SoapySDR::Device::unmake(dev);
        }
#endif
        return 0;

    } catch (const std::exception& ex) {
        std::cerr << "Exception: " << ex.what() << "\n";
        return 1;
    }
}
