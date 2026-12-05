#include "nn/netq.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <thread>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace lo::nn {
namespace {

// Batched fp32 linear for all 64 squares: the weight row stays L1-hot
// across the square loop (the same traffic argument as qlinear_batch64).
inline void linear_f32_batch64(const float* in, const float* W, const float* b,
                               float* out, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = W + static_cast<std::size_t>(o) * in_dim;
        const float bias = b[o];
        for (int s = 0; s < 64; ++s) {
            const float* ir = in + static_cast<std::size_t>(s) * in_dim;
            float acc = bias;
            for (int i = 0; i < in_dim; ++i) acc += ir[i] * wr[i];
            out[static_cast<std::size_t>(s) * out_dim + o] = acc;
        }
    }
}

// Persistent parallel-for pool: the eval runs ~32 fan-out regions per call,
// so threads must stay hot (spawn overhead would eat the threading win).
struct ParPool {
    std::vector<std::thread> workers;
    std::function<void(unsigned)> job;
    std::atomic<unsigned> gen{0};
    std::atomic<unsigned> done{0};
    std::condition_variable cv_go, cv_done;
    std::mutex m;
    unsigned n = 1;
    bool stop = false;

    explicit ParPool(unsigned nt) : n(nt) {
        for (unsigned t = 1; t < n; ++t)
            workers.emplace_back([this, t] { worker(t); });
    }
    ~ParPool() {
        { std::lock_guard<std::mutex> lk(m); stop = true; }
        cv_go.notify_all();
        for (auto& w : workers) w.join();
    }
    void worker(unsigned t) {
        unsigned seen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(m);
            cv_go.wait(lk, [&] { return stop || gen != seen; });
            seen = gen.load();
            if (stop) return;
            lk.unlock();
            job(t);
            std::lock_guard<std::mutex> lk2(m);
            if (++done == n - 1) cv_done.notify_one();
        }
    }
    template <typename F>
    void run(F&& fn) {  // fn(unsigned t) runs slice t; t=0 on the caller
        {
            std::lock_guard<std::mutex> lk(m);
            done = 0;
            job = std::function<void(unsigned)>(fn);
            gen.store(gen.load() + 1);
        }
        cv_go.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&] { return done == n - 1; });
    }
};

ParPool& pool() {
    static ParPool p([] {
        unsigned hw = std::thread::hardware_concurrency();
        return hw ? std::min(hw, 8u) : 1u;
    }() );
    return p;
}

template <typename F>
void par_squares(F&& fn) {  // fn(int sq) for sq in [0, 64)
    pool().run([&](unsigned t) {
        for (int sq = static_cast<int>(t); sq < 64; sq += pool().n) fn(sq);
    });
}

}  // namespace


namespace {

constexpr std::uint32_t kMagic = 0x57514F4C;  // "LOQW" LE
constexpr std::uint32_t kVersion1 = 1;
constexpr std::uint32_t kVersion2GAB = 2;
constexpr std::uint32_t kVersion3 = 3;
constexpr float kLnEps = 1e-5f;
constexpr int kMaxD = 1024;
constexpr int kMaxDff = 4096;
constexpr int kMaxLayers = 32;

inline float gelu(float x) {
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
}

// Square-relation bucket ids (matches net.cpp / trainer gab_bucket_table).
std::uint8_t gab_bucket(int s, int t) {
    const int fs = s % 8, rs = s / 8, ft = t % 8, rt = t / 8;
    const int df = std::abs(fs - ft), dr = std::abs(rs - rt);
    if (s == t) return 0;
    if ((df == 1 && dr == 2) || (df == 2 && dr == 1)) return 1;
    if (fs == ft) return 2;
    if (rs == rt) return 3;
    if (df == dr) return 4;
    const int cheb = df > dr ? df : dr;
    if (cheb == 1) return 5;
    if (cheb == 2) return 6;
    return 7;
}

void layernorm(const float* x, const float* g, const float* b, float* y, int n) {
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    var /= n;
    const float inv = 1.0f / std::sqrt(var + kLnEps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * inv * g[i] + b[i];
}

void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = x[i] > mx ? x[i] : mx;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

void linear_f32(const float* x, const float* W, const float* b, float* y, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; ++o) {
        float acc = b[o];
        const float* row = W + static_cast<std::size_t>(o) * in_dim;
        for (int i = 0; i < in_dim; ++i) acc += x[i] * row[i];
        y[o] = acc;
    }
}

float q_x[64 * kMaxD];
float q_h[64 * kMaxD];
float q_q[64 * kMaxD];
float q_k[64 * kMaxD];
float q_v[64 * kMaxD];
float q_att[64 * 64];
float q_vec[kMaxD];
float q_wide[kMaxDff];
float q_pooled[kMaxD];
float q_hv[kMaxD];
thread_local float q_vhid[128];
std::uint8_t q_a[kMaxD];
std::uint8_t q_a64[64 * kMaxD];  // the batched rows
float q_vec64[64 * kMaxD];   // the batched layernorm outputs
float q_wide64[64 * kMaxDff]; // the batched FFN wide
float q_res64[64 * kMaxD];   // the batched Wo/FFN-out residuals

}  // namespace

// The exact integer kernel: out[o] = dequant(dot(a_centered, w_row)) + b[o].
// AVX2 widens to s16 and subtracts the 128 center before madd — partial
// products stay <= 2*128*127 = 32512, so the s16 madd cannot saturate and the
// AVX2 and scalar paths produce identical integers.
void NetQ::qlinear(const float* in, const QL& q, float* out) const {
    const int in_dim = q.in_dim, out_dim = q.out_dim;
    const signed char* w = iw_.data() + q.w_off;
    const std::int32_t* rs = rs_.data() + q.rs_off;

    for (int i = 0; i < in_dim; ++i) {
        const long v = std::lrint(in[i] / q.act_s) + q.act_zp;  // lrint: round-half-even, matches numpy rint (parity harness)
        q_a[i] = static_cast<std::uint8_t>(std::clamp(v, 0L, 255L));
    }

#if defined(__x86_64__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
    if (has_avx2) {
        const __m256i v128 = _mm256_set1_epi16(128);
        for (int o = 0; o < out_dim; ++o) {
            const signed char* wr = w + static_cast<std::size_t>(o) * in_dim;
            __m256i acc = _mm256_setzero_si256();
            int i = 0;
            for (; i + 16 <= in_dim; i += 16) {
                const __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_a + i));
                const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + i));
                const __m256i a16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(a8), v128);
                const __m256i w16 = _mm256_cvtepi8_epi16(w8);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a16, w16));
            }
            std::int32_t tail = 0;
            for (; i < in_dim; ++i) tail += (int(q_a[i]) - 128) * int(wr[i]);
            std::int32_t acc_arr[8];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_arr), acc);
            std::int32_t total = tail;
            for (int lane = 0; lane < 8; ++lane) total += acc_arr[lane];
            // w_s is ONE scalar per tensor (export_int8.py writes a single
            // f32); indexing ws_off + o read the bias array as scales — the
            // long-standing o>=1 parity divergence.
            out[o] = (static_cast<float>(total + (128 - q.act_zp) * rs[o]) *
                      q.act_s * f_[q.ws_off]) +
                     f_[q.b_off + o];
        }
        return;
    }
#endif
    for (int o = 0; o < out_dim; ++o) {
        const signed char* wr = w + static_cast<std::size_t>(o) * in_dim;
        std::int32_t total = 0;
        for (int i = 0; i < in_dim; ++i) total += (int(q_a[i]) - 128) * int(wr[i]);
        out[o] = (static_cast<float>(total + (128 - q.act_zp) * rs[o]) * q.act_s *
                  f_[q.ws_off]) +
                 f_[q.b_off + o];
    }
}


// Batched int8 linear for all 64 squares: the weight matrix streams ONCE
// (each row stays L1-resident across the square loop) instead of once per
// square — a ~64x reduction in weight traffic vs 64 single-vector calls.
// Numerically identical to qlinear per row (the same requant + the same
// madd chunk order); in/out are row-major [64][dim].
void NetQ::qlinear_batch64(const float* in, const QL& q, float* out) const {
    const int in_dim = q.in_dim, out_dim = q.out_dim;
    const signed char* w = iw_.data() + q.w_off;
    const std::int32_t* rs = rs_.data() + q.rs_off;

    // requant all 64 rows once
    for (int s = 0; s < 64; ++s) {
        const float* in_row = in + static_cast<std::size_t>(s) * in_dim;
        std::uint8_t* qa = q_a64 + static_cast<std::size_t>(s) * kMaxD;
        for (int i = 0; i < in_dim; ++i) {
            const long v = std::lrint(in_row[i] / q.act_s) + q.act_zp;
            qa[i] = static_cast<std::uint8_t>(std::clamp(v, 0L, 255L));
        }
    }

#if defined(__x86_64__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
    if (has_avx2) {
        const __m256i v128 = _mm256_set1_epi16(128);
        // the o-loop parallel over the pool (the wr row stays L1 per o; the
        // 64 qa rows stream; the threads split the o range — race-free)
        pool().run([&](unsigned t) {
            const unsigned nt = pool().n;
            for (int o = static_cast<int>(t); o < out_dim; o += static_cast<int>(nt)) {
                const signed char* wr = w + static_cast<std::size_t>(o) * in_dim;
                const std::int32_t rs_o = rs[o];
                const float scale_o = q.act_s * f_[q.ws_off];
                const float bias_o = f_[q.b_off + o];
                for (int s = 0; s < 64; ++s) {
                    const std::uint8_t* qa = q_a64 + static_cast<std::size_t>(s) * kMaxD;
                    __m256i acc = _mm256_setzero_si256();
                    int i = 0;
                    for (; i + 16 <= in_dim; i += 16) {
                        const __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qa + i));
                        const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + i));
                        const __m256i a16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(a8), v128);
                        const __m256i w16 = _mm256_cvtepi8_epi16(w8);
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a16, w16));
                    }
                    std::int32_t tail = 0;
                    for (; i < in_dim; ++i) tail += (int(qa[i]) - 128) * int(wr[i]);
                    std::int32_t acc_arr[8];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_arr), acc);
                    std::int32_t total = tail;
                    for (int lane = 0; lane < 8; ++lane) total += acc_arr[lane];
                    out[static_cast<std::size_t>(s) * out_dim + o] =
                        (static_cast<float>(total + (128 - q.act_zp) * rs_o) * scale_o) + bias_o;
                }
            }
        });
        return;
    }
#endif
    for (int o = 0; o < out_dim; ++o) {
        const signed char* wr = w + static_cast<std::size_t>(o) * in_dim;
        const std::int32_t rs_o = rs[o];
        const float scale_o = q.act_s * f_[q.ws_off];
        const float bias_o = f_[q.b_off + o];
        for (int s = 0; s < 64; ++s) {
            const std::uint8_t* qa = q_a64 + static_cast<std::size_t>(s) * kMaxD;
            std::int32_t total = 0;
            for (int i = 0; i < in_dim; ++i) total += (int(qa[i]) - 128) * int(wr[i]);
            out[static_cast<std::size_t>(s) * out_dim + o] =
                (static_cast<float>(total + (128 - q.act_zp) * rs_o) * scale_o) + bias_o;
        }
    }
}

std::optional<NetQ> NetQ::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::nullopt;

    std::uint32_t magic = 0, version = 0;
    NetQConfig cfg;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&cfg.d), 4);
    f.read(reinterpret_cast<char*>(&cfg.layers), 4);
    f.read(reinterpret_cast<char*>(&cfg.heads), 4);
    f.read(reinterpret_cast<char*>(&cfg.dff), 4);
    f.read(reinterpret_cast<char*>(&cfg.dpol), 4);
    if (!f || magic != kMagic) return std::nullopt;
    if (version != kVersion1 && version != kVersion2GAB && version != kVersion3)
        return std::nullopt;
    if (cfg.d > kMaxD || cfg.layers > kMaxLayers || cfg.dff > kMaxDff) return std::nullopt;

    NetQ net;
    net.cfg_ = cfg;
    const std::size_t d = cfg.d, dff = cfg.dff, dpol = cfg.dpol;

    auto rd_f32 = [&](std::size_t n) {
        const std::size_t off = net.f_.size();
        net.f_.resize(off + n);
        f.read(reinterpret_cast<char*>(net.f_.data() + off), static_cast<std::streamsize>(n * 4));
        return off;
    };
    auto rd_s8 = [&](std::size_t n) {
        const std::size_t off = net.iw_.size();
        net.iw_.resize(off + n);
        f.read(reinterpret_cast<char*>(net.iw_.data() + off), static_cast<std::streamsize>(n));
        return off;
    };
    auto rd_s32 = [&](std::size_t n) {
        const std::size_t off = net.rs_.size();
        net.rs_.resize(off + n);
        f.read(reinterpret_cast<char*>(net.rs_.data() + off), static_cast<std::streamsize>(n * 4));
        return off;
    };
    auto rd_ql = [&](int in_dim, int out_dim) {
        QL q{};
        q.in_dim = in_dim;
        q.out_dim = out_dim;
        f.read(reinterpret_cast<char*>(&q.act_s), 4);
        f.read(reinterpret_cast<char*>(&q.act_zp), 1);
        q.w_off = rd_s8(static_cast<std::size_t>(in_dim) * out_dim);
        q.ws_off = rd_f32(1);
        q.b_off = rd_f32(out_dim);
        q.rs_off = rd_s32(out_dim);
        net.ql_.push_back(q);
    };

    net.emb_off_ = rd_f32(15 * d);
    net.sq_off_ = rd_f32(64 * d);
    net.side_off_ = rd_f32(2 * d);

    net.ql_from_ = net.ql_.size();
    for (std::uint32_t l = 0; l < cfg.layers; ++l) {
        net.ln1_off_[l] = rd_f32(2 * d);
        rd_ql(d, d);                                         // Wq
        rd_ql(d, d);                                         // Wk
        rd_ql(d, d);                                         // Wv
        net.wo_off_[l] = rd_f32(d * d + d);
        net.ln2_off_[l] = rd_f32(2 * d);
        rd_ql(d, static_cast<int>(dff));                     // W1
        rd_ql(static_cast<int>(dff), d);                     // W2
    }
    net.lnP_ = rd_f32(2 * d);
    rd_ql(d, static_cast<int>(dpol));                        // Wfrom
    rd_ql(d, static_cast<int>(dpol));                        // Wto
    net.promo_ = rd_f32(4 * d + 4);
    net.lnV_ = rd_f32(2 * d);
    rd_ql(d, 128);                                           // V1
    net.v2_ = rd_f32(3 * 128 + 3);

    if (version >= kVersion2GAB) {
        net.gab_table_.resize(cfg.heads * 8);
        f.read(reinterpret_cast<char*>(net.gab_table_.data()),
               static_cast<std::streamsize>(net.gab_table_.size() * 4));
        if (!f) return std::nullopt;
    }
    if (version >= kVersion3) {
        net.v3_ = true;
        net.castle_emb_ = rd_f32(16 * d);
        net.ep_emb_ = rd_f32(9 * d);
        net.king_bucket_emb_ = rd_f32(16 * d);
        net.rating_emb_ = rd_f32(16 * d);
        net.hist_emb_ = rd_f32(3 * 2 * d);
        net.hist_gate_ = rd_f32(3);
        net.v3_v2W_ = rd_f32(3 * 8 * 128);
        net.v3_v2B_ = rd_f32(8 * 3);
        if (!f) return std::nullopt;
    }
    if (!f) return std::nullopt;
    return net;
}

NetQOutput NetQ::evaluate(const PositionState& pos, const NetHistory& hist) const {
    const int d = static_cast<int>(cfg_.d);
    const int heads = static_cast<int>(cfg_.heads);
    const int hd = d / heads;
    const int dff = static_cast<int>(cfg_.dff);
    const int dpol = static_cast<int>(cfg_.dpol);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // tokens (fp32 embeddings, shard piece-code convention)
    for (int sq = 0; sq < 64; ++sq) {
        std::uint8_t code = 0;
        for (int t = 0; t < PIECE_NB; ++t) {
            if (pos.pieces[WHITE][t] & SQUARE_BB[sq]) code = static_cast<std::uint8_t>(t + 1);
            if (pos.pieces[BLACK][t] & SQUARE_BB[sq]) code = static_cast<std::uint8_t>(t + 9);
        }
        for (int i = 0; i < d; ++i) {
            q_x[sq * d + i] = f_[emb_off_ + code * d + i] +
                              f_[sq_off_ + static_cast<std::size_t>(sq) * d + i] +
                              f_[side_off_ + static_cast<std::size_t>(pos.side_to_move) * d + i];
        }
    }

    for (std::uint32_t l = 0; l < cfg_.layers; ++l) {
        const std::size_t ln1 = ln1_off_[l], ln2 = ln2_off_[l], wo = wo_off_[l];
        const std::size_t wq = ql_from_ + l * 5;

        for (int s = 0; s < 64; ++s) {
            layernorm(&q_x[s * d], f_.data() + ln1, f_.data() + ln1 + d, q_vec, d);
            qlinear(q_vec, ql_[wq], &q_q[s * d]);
            qlinear(q_vec, ql_[wq + 1], &q_k[s * d]);
            qlinear(q_vec, ql_[wq + 2], &q_v[s * d]);
        }

        for (int head = 0; head < heads; ++head) {
            for (int s = 0; s < 64; ++s) {
                const float* qp = &q_q[s * d + head * hd];

                for (int t = 0; t < 64; ++t) {
                    const float* kp = &q_k[t * d + head * hd];
                    float dot = 0.0f;
                    for (int i = 0; i < hd; ++i) dot += qp[i] * kp[i];
                    q_att[s * 64 + t] = dot * scale;
                }
                softmax_inplace(&q_att[s * 64], 64);
                for (int i = 0; i < hd; ++i) {
                    float acc = 0.0f;
                    for (int t = 0; t < 64; ++t)
                        acc += q_att[s * 64 + t] * q_v[t * d + head * hd + i];
                    q_h[s * d + head * hd + i] = acc;
                }
            }
        }
        for (int s = 0; s < 64; ++s) {
            linear_f32(&q_h[s * d], f_.data() + wo, f_.data() + wo + d * d, q_vec, d, d);
            for (int i = 0; i < d; ++i) q_x[s * d + i] += q_vec[i];
        }
        for (int s = 0; s < 64; ++s) {
            layernorm(&q_x[s * d], f_.data() + ln2, f_.data() + ln2 + d, q_vec, d);
            qlinear(q_vec, ql_[wq + 3], q_wide);
            for (int i = 0; i < dff; ++i) q_wide[i] = gelu(q_wide[i]);
            qlinear(q_wide, ql_[wq + 4], q_vec);
            for (int i = 0; i < d; ++i) q_x[s * d + i] += q_vec[i];
        }
    }

    // heads
    NetQOutput out{};
    for (int sq = 0; sq < 64; ++sq)
        layernorm(&q_x[sq * d], f_.data() + lnP_, f_.data() + lnP_ + d, &q_h[sq * d], d);
    for (int i = 0; i < d; ++i) {
        float s = 0.0f;
        for (int sq = 0; sq < 64; ++sq) s += q_h[sq * d + i];
        q_pooled[i] = s / 64.0f;
    }
    layernorm(q_pooled, f_.data() + lnV_, f_.data() + lnV_ + d, q_hv, d);

    const std::size_t wfrom = ql_from_ + cfg_.layers * 5;
    const std::size_t wto = wfrom + 1;
    const std::size_t v1 = wto + 1;
    for (int sq = 0; sq < 64; ++sq) {
        qlinear(&q_h[sq * d], ql_[wfrom], &q_q[sq * d]);
        qlinear(&q_h[sq * d], ql_[wto], &q_k[sq * d]);
    }
    for (int u = 0; u < 64; ++u)
        for (int v = 0; v < 64; ++v) {
            float dot = 0.0f;
            for (int i = 0; i < dpol; ++i) dot += q_q[u * d + i] * q_k[v * d + i];
            out.scores[u * 64 + v] = dot / std::sqrt(static_cast<float>(dpol));
        }
    linear_f32(q_pooled, f_.data() + promo_, f_.data() + promo_ + 4 * d, out.promo_logit, d, 4);

    qlinear(q_hv, ql_[v1], q_vhid);
    for (int i = 0; i < 128; ++i) q_vhid[i] = gelu(q_vhid[i]);
    if (v3_) {
        const int pc = static_cast<int>(popcount(occupancy_all(pos))) - 2;
        const int mb = std::min(7, std::max(0, pc * 8 / 30));
        const float* W = f_.data() + v3_v2W_ + static_cast<std::size_t>(mb) * 3 * 128;
        const float* B = f_.data() + v3_v2B_ + static_cast<std::size_t>(mb) * 3;
        for (int j = 0; j < 3; ++j) {
            float acc = B[j];
            for (int i = 0; i < 128; ++i) acc += q_vhid[i] * W[j * 128 + i];
            out.wdl[j] = acc;
        }
    } else {
        linear_f32(q_vhid, f_.data() + v2_, f_.data() + v2_ + 3 * 128, out.wdl, 128, 3);
    }
    softmax_inplace(out.wdl, 3);
    return out;
}

NetQ::ValueOut NetQ::evaluate_value(const PositionState& pos) const {
    const int d = static_cast<int>(cfg_.d);
    const int heads = static_cast<int>(cfg_.heads);
    const int hd = d / heads;
    const int dff = static_cast<int>(cfg_.dff);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // tokens (fp32 embeddings, shard piece-code convention)
    for (int sq = 0; sq < 64; ++sq) {
        std::uint8_t code = 0;
        for (int t = 0; t < PIECE_NB; ++t) {
            if (pos.pieces[WHITE][t] & SQUARE_BB[sq]) code = static_cast<std::uint8_t>(t + 1);
            if (pos.pieces[BLACK][t] & SQUARE_BB[sq]) code = static_cast<std::uint8_t>(t + 9);
        }
        for (int i = 0; i < d; ++i) {
            q_x[sq * d + i] = f_[emb_off_ + code * d + i] +
                              f_[sq_off_ + static_cast<std::size_t>(sq) * d + i] +
                              f_[side_off_ + static_cast<std::size_t>(pos.side_to_move) * d + i];
        }
    }

    for (std::uint32_t l = 0; l < cfg_.layers; ++l) {
        const std::size_t ln1 = ln1_off_[l], ln2 = ln2_off_[l], wo = wo_off_[l];
        const std::size_t wq = ql_from_ + l * 5;

        // layernorm all 64 squares first (their outputs feed the batched GEMM)
        for (int s = 0; s < 64; ++s)
            layernorm(&q_x[s * d], f_.data() + ln1, f_.data() + ln1 + d, q_vec64 + static_cast<std::size_t>(s) * d, d);
        // batched QKV: the weight matrix streams ONCE per matrix
        qlinear_batch64(q_vec64, ql_[wq], &q_q[0]);
        qlinear_batch64(q_vec64, ql_[wq + 1], &q_k[0]);
        qlinear_batch64(q_vec64, ql_[wq + 2], &q_v[0]);

        for (int head = 0; head < heads; ++head) {
            for (int s = 0; s < 64; ++s) {
                const float* qp = &q_q[s * d + head * hd];
                for (int t = 0; t < 64; ++t) {
                    const float* kp = &q_k[t * d + head * hd];
                    float dot = 0.0f;
                    for (int i = 0; i < hd; ++i) dot += qp[i] * kp[i];
                    q_att[s * 64 + t] = dot * scale;
                }
                softmax_inplace(&q_att[s * 64], 64);
                for (int i = 0; i < hd; ++i) {
                    float acc = 0.0f;
                    for (int t = 0; t < 64; ++t)
                        acc += q_att[s * 64 + t] * q_v[t * d + head * hd + i];
                    q_h[s * d + head * hd + i] = acc;
                }
            }
        }
        // batched Wo (fp32 scalar path — Wo is not int8 in the blob)
        linear_f32_batch64(&q_h[0], f_.data() + wo, f_.data() + wo + d * d, q_res64, d, d);
        for (int s = 0; s < 64; ++s)
            for (int i = 0; i < d; ++i) q_x[s * d + i] += q_res64[s * d + i];
        // layernorm all squares, then the batched FFN
        for (int s = 0; s < 64; ++s)
            layernorm(&q_x[s * d], f_.data() + ln2, f_.data() + ln2 + d, q_vec64 + static_cast<std::size_t>(s) * d, d);
        qlinear_batch64(q_vec64, ql_[wq + 3], q_wide64);
        for (int s = 0; s < 64; ++s)
            for (int i = 0; i < dff; ++i) q_wide64[s * dff + i] = gelu(q_wide64[s * dff + i]);
        qlinear_batch64(q_wide64, ql_[wq + 4], q_res64);
        for (int s = 0; s < 64; ++s)
            for (int i = 0; i < d; ++i) q_x[s * d + i] += q_res64[s * d + i];
    }

    // value head only — no policy head in the search path
    ValueOut out{};
    for (int sq = 0; sq < 64; ++sq)
        layernorm(&q_x[sq * d], f_.data() + lnP_, f_.data() + lnP_ + d, &q_h[sq * d], d);
    for (int i = 0; i < d; ++i) {
        float s = 0.0f;
        for (int sq = 0; sq < 64; ++sq) s += q_h[sq * d + i];
        q_pooled[i] = s / 64.0f;
    }
    layernorm(q_pooled, f_.data() + lnV_, f_.data() + lnV_ + d, q_hv, d);

    const std::size_t v1 = (ql_from_ + cfg_.layers * 5) + 2;
    qlinear(q_hv, ql_[v1], q_vhid);
    for (int i = 0; i < 128; ++i) q_vhid[i] = gelu(q_vhid[i]);
    if (v3_) {
        const int pc = static_cast<int>(popcount(occupancy_all(pos))) - 2;
        const int mb = std::min(7, std::max(0, pc * 8 / 30));
        const float* W = f_.data() + v3_v2W_ + static_cast<std::size_t>(mb) * 3 * 128;
        const float* B = f_.data() + v3_v2B_ + static_cast<std::size_t>(mb) * 3;
        for (int j = 0; j < 3; ++j) {
            float acc = B[j];
            for (int i = 0; i < 128; ++i) acc += q_vhid[i] * W[j * 128 + i];
            out.wdl[j] = acc;
        }
    } else {
        linear_f32(q_vhid, f_.data() + v2_, f_.data() + v2_ + 3 * 128, out.wdl, 128, 3);
    }
    softmax_inplace(out.wdl, 3);
    return out;
}

float* NetQ::x_buf() {
    static thread_local float buf[64 * kMaxD];
    return buf;
}

NetQOutput NetQ::evaluate(const PositionState& pos) const {
    return evaluate(pos, NetHistory{});
}

}  // namespace lo::nn
