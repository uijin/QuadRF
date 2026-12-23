// ntsc_iqrec.cpp
// Build: g++ -O3 -march=native -std=c++17 -pthread ntsc_iqrec.cpp -o quadrf-ntsc-iqrec -lSoapySDR
//
// Record the IQ stream exactly as quadrf-ntsc-demod receives it (same SoapySDR
// device arguments, sample rate and format), for decoding off line later.
//
// Output: <out>      16-bit little-endian I,Q pairs; the driver's float value
//                    (-1..+1) times 32767
//         <out>.json what was recorded, and whether anything was lost
//
// The front end is tuned by the caller, as ntsc.sh does:
//   quadrf-jtag --rx autosteer=1,antennas=15,interleave=0,tone_en=0,bw=12.0,agc=-14.0
//
// The driver does not report lost samples. Its kernel ring holds about 28 ms,
// so this program notes the longest time between two reads: while that stays
// well under 28 ms nothing can have been lost on the way in. Samples go through
// a ring in memory to a writer thread, so a slow disk does not delay reading;
// if that ring ever fills, the samples that did not fit are counted as dropped.

#include <SoapySDR/Device.hpp>
#include <SoapySDR/Formats.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

static std::string get_str(int argc, char** argv, const char* key, const std::string& def) {
    for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == key) return argv[i + 1];
    return def;
}
static double get_dbl(int argc, char** argv, const char* key, double def) {
    for (int i = 1; i + 1 < argc; i++) if (std::string(argv[i]) == key) return std::stod(argv[i + 1]);
    return def;
}

static std::atomic<bool> g_run{true};
static void on_signal(int) { g_run.store(false); }

int main(int argc, char** argv) {
    const std::string out = get_str(argc, argv, "--out", "");
    const double freq = get_dbl(argc, argv, "--freq", 0.0);
    const double rate = get_dbl(argc, argv, "--rate", 8.0 * 3579545.0);
    const double seconds = get_dbl(argc, argv, "--seconds", 30.0);
    const std::string extra = get_str(argc, argv, "--args", "numBuffers=2,bufferLength=65536");
    const std::string note = get_str(argc, argv, "--note", "");
    if (out.empty() || freq <= 0.0) {
        std::cerr << "usage: quadrf-ntsc-iqrec --freq <Hz> --out <file> [--seconds 30] [--rate sps] [--args k=v,...] [--note text]\n";
        return 2;
    }

    SoapySDR::Kwargs args;
    for (size_t start = 0; start < extra.size();) {
        size_t comma = extra.find(',', start);
        std::string kv = extra.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        size_t eq = kv.find('=');
        if (eq != std::string::npos) args[kv.substr(0, eq)] = kv.substr(eq + 1);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }

    int fd = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { std::perror(out.c_str()); return 1; }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    try {
        SoapySDR::Device* dev = SoapySDR::Device::make(args);
        if (!dev) { std::cerr << "SoapySDR::Device::make failed\n"; return 1; }
        dev->setFrequency(SOAPY_SDR_RX, 0, freq);
        dev->setSampleRate(SOAPY_SDR_RX, 0, rate);
        dev->writeSetting("bypass_iir", "true");
        SoapySDR::Stream* stream = dev->setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32, {0});
        if (!stream || dev->activateStream(stream) != 0) {
            std::cerr << "could not start the RX stream\n";
            SoapySDR::Device::unmake(dev);
            return 1;
        }

        const uint64_t want = (uint64_t)std::llround(rate * seconds);   // IQ samples
        const size_t READ = 65536;
        // Ring of int16 values (two per IQ sample): 2^26 values = 128 MB = about 1.2 s.
        const size_t CAP = (size_t)1 << 26, MASK = CAP - 1;
        std::vector<int16_t> ring(CAP);
        std::atomic<uint64_t> head{0}, tail{0};
        std::atomic<bool> reading{true};
        std::atomic<bool> write_failed{false};

        std::thread writer([&]() {
            const size_t CHUNK = (size_t)1 << 21;          // values per write: 4 MB
            const off_t WINDOW = (off_t)64 << 20;          // hand 64 MB at a time to the disk
            off_t written = 0, flushed = 0;
            for (;;) {
                uint64_t t = tail.load(std::memory_order_relaxed);
                uint64_t h = head.load(std::memory_order_acquire);
                uint64_t avail = h - t;
                if (avail == 0) {
                    if (!reading.load(std::memory_order_acquire)) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    continue;
                }
                size_t n = (size_t)std::min<uint64_t>(avail, CHUNK);
                size_t idx = (size_t)(t & MASK);
                n = std::min(n, CAP - idx);                // up to the end of the ring
                const char* p = reinterpret_cast<const char*>(&ring[idx]);
                size_t bytes = n * sizeof(int16_t);
                while (bytes > 0) {
                    ssize_t w = ::write(fd, p, bytes);
                    if (w <= 0) { write_failed.store(true); bytes = 0; break; }
                    p += w; bytes -= (size_t)w; written += w;
                }
                tail.store(t + n, std::memory_order_release);
                if (write_failed.load()) break;
#ifdef __linux__
                // Keep the page cache from filling a small machine's memory:
                // start writing each finished window out, and release the one before.
                if (written - flushed >= WINDOW) {
                    ::sync_file_range(fd, flushed, WINDOW, SYNC_FILE_RANGE_WRITE);
                    if (flushed >= WINDOW) {
                        ::sync_file_range(fd, flushed - WINDOW, WINDOW,
                            SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
                        ::posix_fadvise(fd, flushed - WINDOW, WINDOW, POSIX_FADV_DONTNEED);
                    }
                    flushed += WINDOW;
                }
#endif
            }
        });

        std::vector<std::complex<float>> rx(READ);
        uint64_t got = 0, dropped = 0, timeouts = 0, reads = 0, clipped = 0;
        uint64_t ring_high = 0;
        double max_gap_ms = 0.0, gap_over_10ms = 0;
        double pow_acc = 0.0; uint64_t pow_n = 0; float peak = 0.0f, env_min = 1e9f;
        int next_report = 1;
        std::vector<std::string> per_second;

        const auto t_start = std::chrono::steady_clock::now();
        auto t_prev = t_start;
        const std::time_t wall_start = std::time(nullptr);
        bool first = true;

        while (g_run.load() && got < want && !write_failed.load()) {
            void* buffs[] = {rx.data()};
            int flags = 0; long long timeNs = 0;
            int n = dev->readStream(stream, buffs, (int)READ, flags, timeNs, 100000);
            const auto now = std::chrono::steady_clock::now();
            if (n == SOAPY_SDR_TIMEOUT) { timeouts++; continue; }
            if (n < 0) { std::cerr << "readStream error " << n << "\n"; break; }
            if (n == 0) continue;
            reads++;
            if (!first) {
                double gap = std::chrono::duration<double, std::milli>(now - t_prev).count();
                if (gap > max_gap_ms) max_gap_ms = gap;
                if (gap > 10.0) gap_over_10ms++;
            }
            first = false;
            t_prev = now;

            size_t take = (size_t)std::min<uint64_t>((uint64_t)n, want - got);
            uint64_t h = head.load(std::memory_order_relaxed);
            uint64_t used = h - tail.load(std::memory_order_acquire);
            if (used > ring_high) ring_high = used;
            if (CAP - used < take * 2) {                   // the disk is too far behind
                dropped += take;
                got += take;
                continue;
            }
            for (size_t i = 0; i < take; i++) {
                float I = rx[i].real(), Q = rx[i].imag();
                float a = std::max(std::fabs(I), std::fabs(Q));
                if (a > peak) peak = a;
                if (a >= 0.999f) clipped++;
                if ((i & 15) == 0) {
                    float e = I * I + Q * Q;
                    pow_acc += e; pow_n++;
                    if (e < env_min) env_min = e;
                }
                ring[(size_t)((h + 2 * i) & MASK)]     = (int16_t)std::lrintf(std::clamp(I, -1.0f, 1.0f) * 32767.0f);
                ring[(size_t)((h + 2 * i + 1) & MASK)] = (int16_t)std::lrintf(std::clamp(Q, -1.0f, 1.0f) * 32767.0f);
            }
            head.store(h + 2 * take, std::memory_order_release);
            got += take;

            if (got >= (uint64_t)(rate * next_report)) {
                double rms_dbfs = pow_n ? 10.0 * std::log10(pow_acc / (double)pow_n + 1e-20) : -99.0;
                double min_dbfs = 10.0 * std::log10((double)env_min + 1e-20);
                char line[160];
                std::snprintf(line, sizeof(line), "t=%2ds level=%.1f dBFS  lowest=%.1f dBFS  peak=%.3f  ring=%.0f%%",
                              next_report, rms_dbfs, min_dbfs, peak, 100.0 * (double)used / (double)CAP);
                std::cerr << line << "\n";
                per_second.push_back(line);
                pow_acc = 0.0; pow_n = 0; env_min = 1e9f; peak = 0.0f;
                next_report++;
            }
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        reading.store(false, std::memory_order_release);
        writer.join();
        ::fsync(fd);
        ::close(fd);
        dev->deactivateStream(stream);
        dev->closeStream(stream);
        SoapySDR::Device::unmake(dev);

        const double measured_rate = elapsed > 0 ? (double)got / elapsed : 0.0;
        const bool complete = got >= want && dropped == 0 && !write_failed.load();
        // Reads come about every 2.3 ms; the kernel ring holds about 28 ms.
        const bool input_safe = max_gap_ms < 20.0;

        char when[40];
        std::strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&wall_start));
        FILE* jf = std::fopen((out + ".json").c_str(), "w");
        if (jf) {
            std::fprintf(jf,
                "{\n"
                "  \"format\": \"int16 little-endian, interleaved I,Q\",\n"
                "  \"scale\": 32767,\n"
                "  \"sample_rate_hz\": %.3f,\n"
                "  \"center_frequency_hz\": %.1f,\n"
                "  \"samples\": %llu,\n"
                "  \"samples_dropped_before_disk\": %llu,\n"
                "  \"started_utc\": \"%s\",\n"
                "  \"elapsed_s\": %.3f,\n"
                "  \"measured_rate_hz\": %.1f,\n"
                "  \"reads\": %llu,\n"
                "  \"read_timeouts\": %llu,\n"
                "  \"longest_gap_between_reads_ms\": %.2f,\n"
                "  \"gaps_over_10ms\": %.0f,\n"
                "  \"ring_high_water_percent\": %.1f,\n"
                "  \"samples_at_full_scale\": %llu,\n"
                "  \"write_failed\": %s,\n"
                "  \"complete\": %s,\n"
                "  \"input_gap_safe\": %s,\n"
                "  \"soapy_args\": \"%s\",\n"
                "  \"note\": \"%s\"\n"
                "}\n",
                rate, freq, (unsigned long long)(got - dropped), (unsigned long long)dropped, when, elapsed,
                measured_rate, (unsigned long long)reads, (unsigned long long)timeouts, max_gap_ms, gap_over_10ms,
                100.0 * (double)ring_high / (double)CAP, (unsigned long long)clipped,
                write_failed.load() ? "true" : "false", complete ? "true" : "false",
                input_safe ? "true" : "false", extra.c_str(), note.c_str());
            std::fclose(jf);
        }

        std::cerr << "recorded " << (got - dropped) << " samples in " << elapsed << " s ("
                  << measured_rate / 1e6 << " Msps), dropped before disk " << dropped
                  << ", longest gap between reads " << max_gap_ms << " ms, ring high water "
                  << 100.0 * (double)ring_high / (double)CAP << " %, full-scale samples " << clipped << "\n";
        return complete && input_safe ? 0 : 3;
    } catch (const std::exception& ex) {
        std::cerr << "Exception: " << ex.what() << "\n";
        return 1;
    }
}
