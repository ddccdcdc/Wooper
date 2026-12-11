// ============================================================================
// WOOPER PURE C++ AVX2 + OpenMP MULTI-THREADED CPU TRANSFORMER CORE
// Guarantees blazing-fast zero-Python LLM execution on CPU-only machines
// (no GPU required!), using AVX2 SIMD vector intrinsics + OpenMP threading!
// Supports Qwen2 / Llama / Mistral (RMSNorm + GQA + RoPE + SwiGLU + INT8 GEMV).
// ============================================================================
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define WOOPER_API __declspec(dllexport)
#else
#define WOOPER_API __attribute__((visibility("default")))
#endif

struct CpuLayerWeights {
    const float* ln1_w;
    const float* ln2_w;
    const int8_t* qkv_q;
    const float* qkv_s;
    const float* qkv_b;   // optional
    const int8_t* o_q;
    const float* o_s;
    const int8_t* gu_q;
    const float* gu_s;
    const int8_t* down_q;
    const float* down_s;
};

struct WooperCpuLLMState {
    int n_layers, hidden_size, inter_size, n_heads, n_kv_heads, head_dim;
    int vocab_size, max_seq_len;
    float rms_eps, rope_theta;

    const float* embed_w;      // [V, D]
    const float* final_ln_w;   // [D]
    const int8_t* lm_head_q;   // [V, D]
    const float* lm_head_s;    // [V]
    std::vector<CpuLayerWeights> layers;

    // Pre-allocated CPU scratch buffers (ZERO allocations during decode!)
    std::vector<float> x, xn, tmp, q, attn_out, logits, scores;
    std::vector<int8_t> qx;
    std::vector<float> k_cache, v_cache; // [L, max_seq, n_kv, HD]
};

static inline void rmsnorm_quant_i8(const float* x, const float* w, int8_t* q_out, float* s_out, int D, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(ss / (float)D + eps);
    float amax = 1e-8f;
    // Temporary stack/thread-local float buffer for normalized values
    float tmp[8192];
    for (int i = 0; i < D; ++i) {
        float v = x[i] * inv_rms * w[i];
        tmp[i] = v;
        float av = std::fabs(v);
        if (av > amax) amax = av;
    }
    float inv_s = 127.0f / amax;
    *s_out = amax / 127.0f;
    for (int i = 0; i < D; ++i) {
        int q = (int)std::lrintf(tmp[i] * inv_s);
        q_out[i] = (int8_t)std::max(-127, std::min(127, q));
    }
}

static inline void quant_f32_to_i8(const float* x, int8_t* q_out, float* s_out, int D) {
    float amax = 1e-8f;
    for (int i = 0; i < D; ++i) {
        float av = std::fabs(x[i]);
        if (av > amax) amax = av;
    }
    float inv_s = 127.0f / amax;
    *s_out = amax / 127.0f;
    for (int i = 0; i < D; ++i) {
        int q = (int)std::lrintf(x[i] * inv_s);
        q_out[i] = (int8_t)std::max(-127, std::min(127, q));
    }
}

// AVX2-accelerated INT8 dot product (16 int8 elements per iteration -> int32)
static inline int32_t dot_i8_avx2(const int8_t* a, const int8_t* b, int K) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= K; i += 16) {
        __m128i a8 = _mm_loadu_si128((const __m128i*)(a + i));
        __m128i b8 = _mm_loadu_si128((const __m128i*)(b + i));
        __m256i a16 = _mm256_cvtepi8_epi16(a8);
        __m256i b16 = _mm256_cvtepi8_epi16(b8);
        __m256i prod32 = _mm256_madd_epi16(a16, b16);
        acc = _mm256_add_epi32(acc, prod32);
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s128 = _mm_add_epi32(lo, hi);
    s128 = _mm_hadd_epi32(s128, s128);
    s128 = _mm_hadd_epi32(s128, s128);
    int32_t sum = _mm_cvtsi128_si32(s128);
    for (; i < K; ++i) sum += (int32_t)a[i] * (int32_t)b[i];
    return sum;
#else
    int32_t sum = 0;
    for (int i = 0; i < K; ++i) sum += (int32_t)a[i] * (int32_t)b[i];
    return sum;
#endif
}

template <bool ADD_RES>
static void gemv_i8_omp(
    const int8_t* Wq, const float* Sw, const int8_t* Xq, float Sx,
    const float* bias, float* Y, int N, int K
) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        int32_t d = dot_i8_avx2(Wq + (size_t)r * K, Xq, K);
        float val = (float)d * Sw[r] * Sx;
        if (bias) val += bias[r];
        if constexpr (ADD_RES) Y[r] += val;
        else Y[r] = val;
    }
}

static int cpu_forward_one_token(WooperCpuLLMState* st, int tok, int pos, bool compute_logits) {
    int D = st->hidden_size, I = st->inter_size;
    int NH = st->n_heads, NKV = st->n_kv_heads, HD = st->head_dim;
    int N_qkv = (NH + 2 * NKV) * HD;
    size_t kv_layer_elems = (size_t)st->max_seq_len * NKV * HD;

    std::memcpy(st->x.data(), st->embed_w + (size_t)tok * D, D * sizeof(float));

    float sx = 1.0f;
    for (int l = 0; l < st->n_layers; ++l) {
        const CpuLayerWeights& lw = st->layers[l];
        float* k_cache_l = st->k_cache.data() + l * kv_layer_elems;
        float* v_cache_l = st->v_cache.data() + l * kv_layer_elems;

        rmsnorm_quant_i8(st->x.data(), lw.ln1_w, st->qx.data(), &sx, D, st->rms_eps);
        gemv_i8_omp<false>(lw.qkv_q, lw.qkv_s, st->qx.data(), sx, lw.qkv_b, st->tmp.data(), N_qkv, D);

        // RoPE + KV write
        int half_d = HD >> 1;
        int q_dim = NH * HD, kv_dim = NKV * HD;
        for (int h = 0; h < NH; ++h) {
            int base = h * HD;
            for (int i = 0; i < half_d; ++i) {
                float ang = (float)pos / std::pow(st->rope_theta, (float)(2 * i) / (float)HD);
                float c = std::cos(ang), s = std::sin(ang);
                float x0 = st->tmp[base + i], x1 = st->tmp[base + i + half_d];
                st->q[base + i] = x0 * c - x1 * s;
                st->q[base + i + half_d] = x1 * c + x0 * s;
            }
        }
        for (int h = 0; h < NKV; ++h) {
            int k_src = q_dim + h * HD;
            int v_src = q_dim + kv_dim + h * HD;
            size_t dst = ((size_t)pos * NKV + h) * HD;
            for (int i = 0; i < half_d; ++i) {
                float ang = (float)pos / std::pow(st->rope_theta, (float)(2 * i) / (float)HD);
                float c = std::cos(ang), s = std::sin(ang);
                float k0 = st->tmp[k_src + i], k1 = st->tmp[k_src + i + half_d];
                k_cache_l[dst + i] = k0 * c - k1 * s;
                k_cache_l[dst + i + half_d] = k1 * c + k0 * s;
                v_cache_l[dst + i] = st->tmp[v_src + i];
                v_cache_l[dst + i + half_d] = st->tmp[v_src + i + half_d];
            }
        }

        // GQA Attention across heads in parallel
        float inv_sqrt_d = 1.0f / std::sqrt((float)HD);
        int kv_mul = NH / NKV;
        int seq_len = pos + 1;
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < NH; ++h) {
            int kv_h = h / kv_mul;
            const float* qh = st->q.data() + h * HD;
            float* outh = st->attn_out.data() + h * HD;
            float sc[2048];
            float mmax = -1e30f;
            for (int t = 0; t < seq_len; ++t) {
                const float* kh = k_cache_l + ((size_t)t * NKV + kv_h) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
                float v = dot * inv_sqrt_d;
                sc[t] = v;
                if (v > mmax) mmax = v;
            }
            float sum = 0.0f;
            for (int t = 0; t < seq_len; ++t) { sc[t] = std::exp(sc[t] - mmax); sum += sc[t]; }
            float inv_sum = 1.0f / std::max(sum, 1e-12f);
            std::memset(outh, 0, HD * sizeof(float));
            for (int t = 0; t < seq_len; ++t) {
                float w = sc[t] * inv_sum;
                const float* vh = v_cache_l + ((size_t)t * NKV + kv_h) * HD;
                for (int d = 0; d < HD; ++d) outh[d] += w * vh[d];
            }
        }

        quant_f32_to_i8(st->attn_out.data(), st->qx.data(), &sx, q_dim);
        gemv_i8_omp<true>(lw.o_q, lw.o_s, st->qx.data(), sx, nullptr, st->x.data(), D, q_dim);

        rmsnorm_quant_i8(st->x.data(), lw.ln2_w, st->qx.data(), &sx, D, st->rms_eps);
        gemv_i8_omp<false>(lw.gu_q, lw.gu_s, st->qx.data(), sx, nullptr, st->tmp.data(), 2 * I, D);

        // SwiGLU + quant
        float amax = 1e-8f;
        for (int i = 0; i < I; ++i) {
            float g = st->tmp[i], u = st->tmp[I + i];
            float v = (g / (1.0f + std::exp(-g))) * u;
            st->tmp[i] = v;
            float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        float inv_s = 127.0f / amax;
        sx = amax / 127.0f;
        for (int i = 0; i < I; ++i) {
            int qv = (int)std::lrintf(st->tmp[i] * inv_s);
            st->qx[i] = (int8_t)std::max(-127, std::min(127, qv));
        }

        gemv_i8_omp<true>(lw.down_q, lw.down_s, st->qx.data(), sx, nullptr, st->x.data(), D, I);
    }

    if (!compute_logits) return 0;

    rmsnorm_quant_i8(st->x.data(), st->final_ln_w, st->qx.data(), &sx, D, st->rms_eps);
    gemv_i8_omp<false>(st->lm_head_q, st->lm_head_s, st->qx.data(), sx, nullptr, st->logits.data(), st->vocab_size, D);

    int best_i = 0;
    float best_v = st->logits[0];
    for (int i = 1; i < st->vocab_size; ++i) {
        if (st->logits[i] > best_v) { best_v = st->logits[i]; best_i = i; }
    }
    return best_i;
}

extern "C" {

WOOPER_API void* wooper_cpu_llm_create(
    int n_layers, int hidden_size, int inter_size,
    int n_heads, int n_kv_heads, int head_dim,
    int vocab_size, int max_seq_len,
    float rms_eps, float rope_theta,
    const float* embed_w, const float* final_ln_w,
    const int8_t* lm_head_q, const float* lm_head_s
) {
    auto* st = new WooperCpuLLMState();
    st->n_layers = n_layers; st->hidden_size = hidden_size; st->inter_size = inter_size;
    st->n_heads = n_heads; st->n_kv_heads = n_kv_heads; st->head_dim = head_dim;
    st->vocab_size = vocab_size; st->max_seq_len = max_seq_len;
    st->rms_eps = rms_eps; st->rope_theta = rope_theta;
    st->embed_w = embed_w; st->final_ln_w = final_ln_w;
    st->lm_head_q = lm_head_q; st->lm_head_s = lm_head_s;
    st->layers.resize(n_layers);

    int N_qkv = (n_heads + 2 * n_kv_heads) * head_dim;
    st->x.resize(hidden_size);
    st->tmp.resize(std::max(N_qkv, 2 * inter_size));
    st->qx.resize(std::max(hidden_size, inter_size));
    st->q.resize(n_heads * head_dim);
    st->attn_out.resize(n_heads * head_dim);
    st->logits.resize(vocab_size);
    size_t kv_sz = (size_t)n_layers * max_seq_len * n_kv_heads * head_dim;
    st->k_cache.resize(kv_sz);
    st->v_cache.resize(kv_sz);
    return st;
}

WOOPER_API void wooper_cpu_llm_set_layer(
    void* handle, int idx,
    const float* ln1_w, const float* ln2_w,
    const int8_t* qkv_q, const float* qkv_s, const float* qkv_b,
    const int8_t* o_q, const float* o_s,
    const int8_t* gu_q, const float* gu_s,
    const int8_t* down_q, const float* down_s
) {
    auto* st = (WooperCpuLLMState*)handle;
    auto& lw = st->layers[idx];
    lw.ln1_w = ln1_w; lw.ln2_w = ln2_w;
    lw.qkv_q = qkv_q; lw.qkv_s = qkv_s; lw.qkv_b = qkv_b;
    lw.o_q = o_q; lw.o_s = o_s;
    lw.gu_q = gu_q; lw.gu_s = gu_s;
    lw.down_q = down_q; lw.down_s = down_s;
}

WOOPER_API int wooper_cpu_llm_generate(
    void* handle, const int32_t* prompt_ids, int prompt_len,
    int max_new_tokens, int eos_token_id, int32_t* out_ids, double* out_decode_ms
) {
    auto* st = (WooperCpuLLMState*)handle;
    int next_tok = 0;
    for (int i = 0; i < prompt_len; ++i) {
        next_tok = cpu_forward_one_token(st, prompt_ids[i], i, i == prompt_len - 1);
    }
    int gen = 0;
    if (max_new_tokens <= 0) { if (out_decode_ms) *out_decode_ms = 0.0; return 0; }
    out_ids[gen++] = next_tok;
    if (next_tok == eos_token_id) { if (out_decode_ms) *out_decode_ms = 0.0; return gen; }

    auto t0 = std::chrono::steady_clock::now();
    while (gen < max_new_tokens && (prompt_len + gen) < st->max_seq_len) {
        next_tok = cpu_forward_one_token(st, next_tok, prompt_len + gen - 1, true);
        out_ids[gen++] = next_tok;
        if (next_tok == eos_token_id) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_decode_ms) *out_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return gen;
}

WOOPER_API void wooper_cpu_llm_destroy(void* handle) {
    delete (WooperCpuLLMState*)handle;
}

} // extern "C"
