// Client side of the three-custodian nonlinear-op service (`dark_custodiand` in the dark-pouw reference crate),
// request magic DNL2.
//
// The client spawns three custodian processes, which form their own socket mesh and connect back to it. For each op
// it splits the input into additive F_p61 shares (one per custodian), receives the three output shares with their MAC
// shares, and accepts the output only if the MAC relation sum m = Delta sum y holds (the custodians run at most one
// actively malicious party with abort; see notes/bonsai27b-3proc-malicious.md in the reference crate).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace dpw {

enum dnl_op : uint8_t { DNL_QUIT = 0, DNL_RMS_NORM = 1, DNL_SILU = 2, DNL_SWIGLU = 3, DNL_SOFT_MAX = 4 };

// Fixed point of the service (dark_custodiand/ops.rs).
constexpr int DNL_OUT_FRAC = 24, DNL_X_FRAC = 24, DNL_C_FRAC = 32, DNL_GATE_FRAC = 17, DNL_UP_FRAC = 18, DNL_SCORE_FRAC = 18;
// gate window: two buckets (of 1/4) inside the [-64, 64) SiLU table (the last bucket's neighbour wraps to bucket 0);
// dark_custodiand/ops.rs GATE_WINDOW
constexpr double DNL_GATE_ABS = 63.5, DNL_UP_ABS = 256.0, DNL_SCORE_MIN = -32.0;

struct dnl_op_stat {
    uint64_t calls = 0, elements = 0;
    double ms = 0;
};

class dnl_client {
  public:
    // Spawns `bin --custodian i --dir <fresh dir> --threads n` for i = 0, 1, 2 and waits for their READY. Aborts on
    // failure.
    dnl_client(const std::string & bin, int threads);
    ~dnl_client();

    // y = x / sqrt(mean_row(x^2) + eps), rows x d.
    void rms_norm(const float * x, int64_t rows, int64_t d, float eps, float * y);
    // y = silu(g)
    void silu(const float * g, int64_t n, float * y);
    // y = silu(g) * u
    void swiglu(const float * g, const float * u, int64_t n, float * y);
    // Row softmax of s (rows x len), masked[i] entries get probability 0; every row has at least one unmasked entry.
    void soft_max(const float * s, const uint8_t * masked, int64_t rows, int64_t len, float * y);

    // Sends QUIT, collects the custodians' stats JSON objects and waits for the processes.
    std::vector<std::string> finish();

    dnl_op_stat stat[5];
    uint64_t bytes_sent = 0, bytes_recv = 0, mac_checked_outputs = 0;

  private:
    struct link;
    std::vector<link *> links;
    std::vector<int> pids;
    std::string dir;
    bool done = false;
    uint64_t rng_ctr = 0;
    uint8_t rng_seed[32];

    void share(const std::vector<uint64_t> & x, std::vector<uint64_t> out[3]);
    // one request; returns the reconstructed output (F_p61, signed at DNL_OUT_FRAC) after the MAC check
    std::vector<double> call(dnl_op op, int64_t rows, int64_t cols, const std::vector<const std::vector<uint64_t> *> & arrays, const std::vector<uint8_t> * mask_bits);
};

} // namespace dpw
