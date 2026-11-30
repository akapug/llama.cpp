// Client of the three-custodian nonlinear-op service; protocol in dark_custodiand.rs of the dark-pouw reference crate.
#include "dark-nonlin-client.h"
#include "dark-pouw.h"
#include "ggml.h"

#include <cerrno>
#include <fcntl.h>
#if defined(__APPLE__)
#include <sys/ucred.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;

namespace dpw {

namespace {

inline uint64_t padd(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= P61_PRIME ? s - P61_PRIME : s; }
inline uint64_t psub(uint64_t a, uint64_t b) { return a >= b ? a - b : a + P61_PRIME - b; }
inline uint64_t pmul(uint64_t a, uint64_t b) { return (uint64_t) ((unsigned __int128) a * b % P61_PRIME); }

inline uint64_t fp_of_i64(int64_t v) {
    const uint64_t m = (uint64_t) (v < 0 ? -(__int128) v : (__int128) v) % P61_PRIME;
    return v < 0 && m ? P61_PRIME - m : m;
}

inline uint64_t fp_of(double v, int frac) {
    return fp_of_i64((int64_t) std::llround(std::ldexp(v, frac)));
}

inline double fp_to(uint64_t v, int frac) {
    const int64_t s = v > P61_PRIME / 2 ? (int64_t) v - (int64_t) P61_PRIME : (int64_t) v;
    return std::ldexp((double) s, -frac);
}

void put_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}

uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i);
    return v;
}

} // namespace

struct dnl_client::link {
    int fd = -1;
    uint64_t sent = 0, recv = 0;

    void write_all(const void * p, size_t n) {
        const uint8_t * q = (const uint8_t *) p;
        while (n) {
            const ssize_t w = ::write(fd, q, n);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) GGML_ABORT("dark-nonlin: custodian link write failed (%s)", strerror(errno));
            q += w;
            n -= (size_t) w;
        }
    }
    void read_all(void * p, size_t n) {
        uint8_t * q = (uint8_t *) p;
        while (n) {
            const ssize_t r = ::read(fd, q, n);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) GGML_ABORT("dark-nonlin: a custodian closed its link (it aborted a check or failed); see its stderr");
            q += r;
            n -= (size_t) r;
        }
    }
    void send(const std::vector<uint8_t> & b) {
        uint8_t l[8];
        for (int i = 0; i < 8; ++i) l[i] = (uint8_t) ((uint64_t) b.size() >> (8 * i));
        write_all(l, 8);
        write_all(b.data(), b.size());
        sent += 8 + b.size();
    }
    std::vector<uint8_t> recv_frame() {
        uint8_t l[8];
        read_all(l, 8);
        const uint64_t n = get_u64(l);
        // no op output is near this size (a 2^24-entry output is 128 MiB); a custodian cannot make the client allocate more
        if (n > (1ull << 30)) GGML_ABORT("dark-nonlin: custodian frame of %llu bytes refused", (unsigned long long) n);
        std::vector<uint8_t> b(n);
        read_all(b.data(), n);
        recv += 8 + n;
        return b;
    }
};

// PID of the process at the other end of a connected Unix socket (kernel-supplied, not claimed by the peer).
static int peer_pid(int fd) {
#if defined(__linux__)
    struct ucred cr{};
    socklen_t len = sizeof(cr);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cr, &len) == 0) return (int) cr.pid;
#elif defined(__APPLE__)
    pid_t pid = 0;
    socklen_t len = sizeof(pid);
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &len) == 0) return (int) pid;
#endif
    return -1;
}

dnl_client::dnl_client(const std::string & bin, int threads) {
    char tmpl[] = "/tmp/dnl-XXXXXX";
    if (!mkdtemp(tmpl)) GGML_ABORT("dark-nonlin: mkdtemp failed");
    dir = tmpl;
    const std::string sock = dir + "/client.sock";
    const int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    GGML_ASSERT(sock.size() < sizeof(addr.sun_path));
    memcpy(addr.sun_path, sock.c_str(), sock.size() + 1);
    if (lfd >= 0) fcntl(lfd, F_SETFD, FD_CLOEXEC);
    if (lfd < 0 || bind(lfd, (sockaddr *) &addr, sizeof(addr)) != 0 || listen(lfd, 3) != 0) {
        GGML_ABORT("dark-nonlin: cannot listen on %s (%s)", sock.c_str(), strerror(errno));
    }
    {
        FILE * f = fopen("/dev/urandom", "rb");
        GGML_ASSERT(f && fread(rng_seed, 1, 32, f) == 32);
        fclose(f);
    }
    const std::string th = std::to_string(threads);
    for (int i = 0; i < 3; ++i) {
        const std::string id = std::to_string(i);
        const char * argv[] = {bin.c_str(), "--custodian", id.c_str(), "--dir", dir.c_str(), "--threads", th.c_str(), nullptr};
        // the custodians get no environment of the client (they need none)
        const char * envp[] = {"PATH=/usr/bin:/bin", nullptr};
        pid_t pid = 0;
        if (posix_spawn(&pid, bin.c_str(), nullptr, nullptr, (char * const *) argv, (char * const *) envp) != 0) {
            GGML_ABORT("dark-nonlin: cannot start custodian %d from %s (DPW_NONLIN_BIN)", i, bin.c_str());
        }
        pids.push_back((int) pid);
        // the custodians' PIDs, written as each starts, for stopping them by PID if this process dies before finish()
        std::ofstream(dir + "/custodians.pid", std::ios::app) << pid << "\n";
    }
    links.assign(3, nullptr);
    for (int k = 0; k < 3; ++k) {
        const int fd = accept(lfd, nullptr, nullptr);
        if (fd < 0) GGML_ABORT("dark-nonlin: accept failed (%s)", strerror(errno));
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        link * l = new link();
        l->fd = fd;
        const auto idf = l->recv_frame();
        if (idf.size() != 1 || idf[0] >= 3 || links[idf[0]]) GGML_ABORT("dark-nonlin: bad custodian id frame");
        // the id a custodian claims must belong to the process spawned for it, so no process can take two links
        const int pp = peer_pid(fd);
        if (pp != pids[idf[0]]) GGML_ABORT("dark-nonlin: link claiming custodian %d comes from pid %d, not the spawned %d", idf[0], pp, pids[idf[0]]);
        links[idf[0]] = l;
    }
    close(lfd);
    for (link * l : links) {
        const auto r = l->recv_frame();
        if (std::string(r.begin(), r.end()) != "READY") GGML_ABORT("dark-nonlin: custodian did not send READY");
    }
}

dnl_client::~dnl_client() {
    if (!done) finish();
    for (link * l : links) delete l;
}

std::vector<std::string> dnl_client::finish() {
    std::vector<std::string> out;
    if (done) return out;
    done = true;
    for (link * l : links) {
        std::vector<uint8_t> m = {'D', 'N', 'L', '2', DNL_QUIT};
        put_u32(m, 0);
        put_u32(m, 0);
        l->send(m);
    }
    for (link * l : links) {
        const auto s = l->recv_frame();
        GGML_ASSERT(s.size() >= 5 && memcmp(s.data(), "STATS", 5) == 0);
        out.emplace_back(s.begin() + 5, s.end());
        bytes_sent += l->sent;
        bytes_recv += l->recv;
        close(l->fd);
    }
    for (int p : pids) {
        int st = 0;
        pid_t r;
        while ((r = waitpid(p, &st, 0)) < 0 && errno == EINTR) {}
        if (r != p) GGML_ABORT("dark-nonlin: waitpid(%d) failed (%s)", p, strerror(errno));
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) GGML_ABORT("dark-nonlin: custodian %d exited with status %d", p, st);
    }
    for (const char * f : {"/client.sock", "/peer0.sock", "/peer1.sock", "/peer2.sock", "/custodians.pid"}) unlink((dir + f).c_str());
    rmdir(dir.c_str());
    return out;
}

void dnl_client::share(const std::vector<uint64_t> & x, std::vector<uint64_t> out[3]) {
    ts h(ds::SEED);
    h.absorb(rng_seed, 32).absorb("dnl/share", 9).absorb_u64(rng_ctr++);
    field_stream st = h.reader();
    for (int p = 0; p < 3; ++p) out[p].resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const uint64_t a = st.next_below(P61_PRIME), b = st.next_below(P61_PRIME);
        out[0][i] = a;
        out[1][i] = b;
        out[2][i] = psub(psub(x[i], a), b);
    }
}

std::vector<double> dnl_client::call(dnl_op op, int64_t rows, int64_t cols, const std::vector<const std::vector<uint64_t> *> & arrays, const std::vector<uint8_t> * mask_bits) {
    const double t0 = now_ms();
    std::vector<std::vector<uint64_t>> sh(3 * arrays.size());
    for (size_t a = 0; a < arrays.size(); ++a) share(*arrays[a], &sh[3 * a]);
    for (int p = 0; p < 3; ++p) {
        std::vector<uint8_t> m = {'D', 'N', 'L', '2', (uint8_t) op};
        put_u32(m, (uint32_t) rows);
        put_u32(m, (uint32_t) cols);
        for (size_t a = 0; a < arrays.size(); ++a) {
            const auto & v = sh[3 * a + p];
            put_u64(m, v.size());
            const size_t o = m.size();
            m.resize(o + 8 * v.size());
            memcpy(m.data() + o, v.data(), 8 * v.size()); // little-endian hosts only (x86-64, arm64)
        }
        if (mask_bits) m.insert(m.end(), mask_bits->begin(), mask_bits->end());
        links[p]->send(m);
    }
    // values: tag, frac, shares
    std::vector<uint64_t> y;
    int frac = -1;
    const size_t n_want = (size_t) (rows * cols);
    for (int p = 0; p < 3; ++p) {
        const auto r = links[p]->recv_frame();
        if (r.size() < 8) GGML_ABORT("dark-nonlin: short output frame");
        uint32_t tl;
        memcpy(&tl, r.data(), 4);
        if (tl > r.size() - 8 || (r.size() - 8 - tl) % 8 != 0) GGML_ABORT("dark-nonlin: malformed output frame from custodian %d", p);
        uint32_t fr;
        memcpy(&fr, r.data() + 4 + tl, 4);
        const size_t n = (r.size() - 8 - tl) / 8;
        if (n != n_want) GGML_ABORT("dark-nonlin: custodian %d returned %zu values for %zu", p, n, n_want);
        if (p == 0) {
            y.assign(n, 0);
            frac = (int) fr;
        } else if (n != y.size() || (int) fr != frac) {
            GGML_ABORT("dark-nonlin: custodians disagree on the output shape");
        }
        // the scale is a protocol constant, not something a custodian reports
        if ((int) fr != DNL_OUT_FRAC) GGML_ABORT("dark-nonlin: custodian %d reports output scale 2^-%u, not 2^-%d: output rejected", p, fr, DNL_OUT_FRAC);
        for (size_t i = 0; i < n; ++i) y[i] = padd(y[i], get_u64(r.data() + 8 + tl + 8 * i) % P61_PRIME);
    }
    // MAC check: Delta_j from both of its holders must agree, and sum_p m_p = Delta y. The relation holds for the sum
    // over all three custodians only (single pairs (y_p, m_p) are not MACs), so a custodian that replays or alters its
    // own pair without knowing Delta breaks it.
    uint64_t dk[3][2];
    std::vector<uint64_t> msum(y.size(), 0);
    for (int p = 0; p < 3; ++p) {
        const auto r = links[p]->recv_frame();
        if (r.size() != 20 + 8 * y.size() || memcmp(r.data(), "MACS", 4) != 0) GGML_ABORT("dark-nonlin: bad MAC frame from custodian %d", p);
        dk[p][0] = get_u64(r.data() + 4);
        dk[p][1] = get_u64(r.data() + 12);
        for (size_t i = 0; i < y.size(); ++i) msum[i] = padd(msum[i], get_u64(r.data() + 20 + 8 * i) % P61_PRIME);
    }
    uint64_t delta = 0;
    for (int j = 0; j < 3; ++j) {
        // custodian j + 1 reports (Delta_{j+2}, Delta_j), custodian j + 2 reports (Delta_j, Delta_{j+1})
        const uint64_t from1 = dk[(j + 1) % 3][1], from2 = dk[(j + 2) % 3][0];
        if (from1 != from2) GGML_ABORT("dark-nonlin: the two holders of a MAC key part disagree: output rejected");
        delta = padd(delta, from1);
    }
    for (size_t i = 0; i < y.size(); ++i) {
        if (msum[i] != pmul(delta, y[i])) GGML_ABORT("dark-nonlin: output MAC check failed (entry %zu): output rejected", i);
    }
    mac_checked_outputs += y.size();
    std::vector<double> out(y.size());
    for (size_t i = 0; i < y.size(); ++i) out[i] = fp_to(y[i], frac);
    stat[op].calls++;
    stat[op].elements += (uint64_t) (rows * cols);
    stat[op].ms += now_ms() - t0;
    return out;
}

void dnl_client::rms_norm(const float * x, int64_t rows, int64_t d, float eps, float * yo) {
    if (!(eps > 0)) GGML_ABORT("dark-nonlin: RMS_NORM eps %g must be positive", (double) eps);
    // all-zero rows: x / sqrt(0 + eps) = 0 exactly, as in the stock op; the other rows go to the custodians
    std::vector<int64_t> live;
    for (int64_t r = 0; r < rows; ++r) {
        const float * row = x + r * d;
        bool any = false;
        for (int64_t j = 0; j < d; ++j) {
            if (!std::isfinite(row[j])) GGML_ABORT("dark-nonlin: RMS_NORM row %lld has a non-finite entry", (long long) r);
            any |= row[j] != 0.0f;
        }
        if (any) {
            live.push_back(r);
        } else {
            for (int64_t j = 0; j < d; ++j) yo[r * d + j] = 0.0f;
        }
    }
    if (live.empty()) return;
    if (d > 8192) GGML_ABORT("dark-nonlin: RMS_NORM rows of %lld > 8192 entries are outside the custodians' rsqrt bound", (long long) d);
    const int64_t nl = (int64_t) live.size();
    // x' at 2^24 (the output product) and at 2^20 (the custodians' sum of squares): two encodings of the client's values
    std::vector<uint64_t> xs((size_t) (nl * d)), x20((size_t) (nl * d)), cs((size_t) nl);
    for (int64_t k = 0; k < nl; ++k) {
        const float * row = x + live[(size_t) k] * d;
        double amax = 0;
        for (int64_t j = 0; j < d; ++j) amax = std::max(amax, (double) std::fabs(row[j]));
        // Power-of-two scale x' = x 2^-e, kept from the custodians; the eps term becomes c = d eps 2^-2e. e = max(e_x,
        // e_c): e_x puts max |x'| in (1/2, 1], e_c is the smallest e with c < d/2 (then c >= d/8). Either way
        // w = sum x'^2 + c lies in (min(1/4, d/8), 3d/2), inside the window of the custodians' rsqrt (dark_custodiand/ops.rs).
        int ex = 0;
        const double m = std::frexp(amax, &ex); // amax = m 2^ex, m in [1/2, 1)
        if (m == 0.5) ex -= 1;
        int ec = (int) std::floor(std::log2((double) eps) / 2.0) + 1;
        while ((double) d * eps * std::ldexp(1.0, -2 * ec) >= (double) d / 2) ++ec;
        while (ec > -1000 && (double) d * eps * std::ldexp(1.0, -2 * (ec - 1)) < (double) d / 2) --ec;
        const int e = std::max(ex, ec);
        const double c = (double) d * eps * std::ldexp(1.0, -2 * e);
        GGML_ASSERT(c < (double) d / 2 && (e == ex || c >= (double) d / 8));
        for (int64_t j = 0; j < d; ++j) {
            xs[(size_t) (k * d + j)] = fp_of(std::ldexp((double) row[j], -e), DNL_X_FRAC);
            x20[(size_t) (k * d + j)] = fp_of(std::ldexp((double) row[j], -e), 20);
        }
        cs[(size_t) k] = fp_of(c, DNL_C_FRAC);
    }
    const auto y = call(DNL_RMS_NORM, nl, d, {&xs, &x20, &cs}, nullptr);
    for (int64_t k = 0; k < nl; ++k) {
        for (int64_t j = 0; j < d; ++j) yo[live[(size_t) k] * d + j] = (float) y[(size_t) (k * d + j)];
    }
}

void dnl_client::silu(const float * g, int64_t n, float * yo) {
    std::vector<uint64_t> gs((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        if (!(std::fabs(g[i]) < DNL_GATE_ABS)) GGML_ABORT("dark-nonlin: SILU input %g outside (-63.5, 63.5)", (double) g[i]);
        gs[(size_t) i] = fp_of(g[i], DNL_GATE_FRAC);
    }
    const auto y = call(DNL_SILU, 1, n, {&gs}, nullptr);
    for (size_t i = 0; i < y.size(); ++i) yo[i] = (float) y[i];
}

void dnl_client::swiglu(const float * g, const float * u, int64_t n, float * yo) {
    std::vector<uint64_t> gs((size_t) n), us((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        if (!(std::fabs(g[i]) < DNL_GATE_ABS)) GGML_ABORT("dark-nonlin: SWIGLU gate %g outside (-63.5, 63.5)", (double) g[i]);
        if (!(std::fabs(u[i]) < DNL_UP_ABS)) GGML_ABORT("dark-nonlin: SWIGLU up %g outside (-256, 256)", (double) u[i]);
        gs[(size_t) i] = fp_of(g[i], DNL_GATE_FRAC);
        us[(size_t) i] = fp_of(u[i], DNL_UP_FRAC);
    }
    const auto y = call(DNL_SWIGLU, 1, n, {&gs, &us}, nullptr);
    for (size_t i = 0; i < y.size(); ++i) yo[i] = (float) y[i];
}

void dnl_client::soft_max(const float * s, const uint8_t * masked, int64_t rows, int64_t len, float * yo) {
    std::vector<uint64_t> ss((size_t) (rows * len));
    std::vector<uint8_t> bits((size_t) ((rows * len + 7) / 8), 0);
    for (int64_t r = 0; r < rows; ++r) {
        double m = -INFINITY;
        for (int64_t j = 0; j < len; ++j) {
            if (masked[r * len + j]) continue;
            if (!std::isfinite(s[r * len + j])) GGML_ABORT("dark-nonlin: SOFT_MAX row %lld has a non-finite unmasked score", (long long) r);
            m = std::max(m, (double) s[r * len + j]);
        }
        if (!std::isfinite(m)) GGML_ABORT("dark-nonlin: SOFT_MAX row %lld has no unmasked finite entry", (long long) r);
        for (int64_t j = 0; j < len; ++j) {
            const int64_t i = r * len + j;
            // softmax(s - m) = softmax(s); exp(-32) < 1.3e-14
            const double v = masked[i] ? DNL_SCORE_MIN : std::max((double) s[i] - m, DNL_SCORE_MIN);
            ss[(size_t) i] = fp_of(v, DNL_SCORE_FRAC);
            if (masked[i]) bits[(size_t) (i / 8)] |= (uint8_t) (1u << (i % 8));
        }
    }
    if (len > 8192) GGML_ABORT("dark-nonlin: SOFT_MAX rows of %lld > 8192 entries are outside the custodians' rsqrt bound", (long long) len);
    const auto y = call(DNL_SOFT_MAX, rows, len, {&ss}, &bits);
    for (size_t i = 0; i < y.size(); ++i) yo[i] = (float) y[i];
}

} // namespace dpw
