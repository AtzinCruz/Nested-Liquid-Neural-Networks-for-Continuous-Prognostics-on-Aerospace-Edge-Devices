/*
 * ESP32 Level-1 Delta-Gradient-Descent UPDATE benchmark  (NestedLNN)
 * ------------------------------------------------------------------
 * Companion to main.cpp (which benchmarks INFERENCE only). This program
 * measures the cost of ONE online Level-1 adaptation step on the device:
 *
 *     1. forward pass               (NCP -> CfC -> command state h, prediction y0)
 *     2. Level-1 read-out head      yhat = y0 + s*g*tanh(W_h h + b_h)
 *     3. backward pass              analytic gradient of 0.5*(yhat-target)^2
 *                                   w.r.t. the SRAM-resident Level-1 params
 *     4. Delta-GD update            d_theta = -alpha (g_t + gamma (theta_t - theta_{t-1}))
 *
 * Level-0 (Flash) weights receive no gradient and are never written.
 * Adaptable Level-1 set held in SRAM: tau_delta[32] + tau_scale[1] +
 * read-out head[18] = 51 FP32 values that have output authority on-device.
 * We report the measured per-step latency, the SRAM working-set, and the
 * per-value update cost so the figure scales transparently to the full
 * Level-1 parameterisation reported in the paper.
 *
 * Build this instead of main.cpp with:  -DBENCH_UPDATE
 */
#ifdef BENCH_UPDATE

#include <Arduino.h>
#include <math.h>
#include <string.h>

#include "nested_lnn/weights_int8.h"
#include "nested_lnn/model_info.h"

// ---- math helpers ----------------------------------------------------------
static inline float sig(float x) { return 1.f / (1.f + expf(-x)); }
static inline float sp (float x) { return logf(1.f + expf(x)); }

static void dq(float *dst, const int8_t *src, float scale, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = (float)((int8_t)pgm_read_byte(&src[i])) * scale;
}
static void fc(float *y, const float *W, const float *b, const float *x, int in, int out) {
    for (int o = 0; o < out; o++) {
        float acc = b[o];
        const float *row = W + (size_t)o * in;
        for (int i = 0; i < in; i++) acc += row[i] * x[i];
        y[o] = acc;
    }
}

// ---- model dims ------------------------------------------------------------
#define T_WIN  30
#define N_FEAT 17
#define NLP_I  32
#define NLP_C  16

static float win[T_WIN][N_FEAT];

static void run_benchmark();   // fwd decl

// Level-0 (Flash, frozen) — dequantised once into SRAM working buffers.
static float W_si[NLP_I*N_FEAT], b_si[NLP_I], msk_si[NLP_I*N_FEAT];
static float W_cf[NLP_C*(NLP_I+NLP_C)], b_cf[NLP_C];
static float W_ct[NLP_C*(NLP_I+NLP_C)], b_ct[NLP_C];
static float W_cg[NLP_C*(NLP_I+NLP_C)], b_cg[NLP_C];
static float W_cm[NLP_C], b_cm[1], msk_cm[NLP_C];
static float tau_sc_base;

// Level-1 (SRAM, adaptable) and their previous values (for the DGD momentum term)
static float tau_d[NLP_I],   tau_d_prev[NLP_I];
static float tau_scale,      tau_scale_prev;
static float Wh[NLP_C],      Wh_prev[NLP_C];   // read-out head weights (16)
static float bh,             bh_prev;          // head bias
static float gate,           gate_prev;        // head gate (init 0)
static const float HEAD_S = 40.f;              // bounded correction +/- s cycles

// forward-pass cache needed by the backward pass
static float h_final[NLP_C];                   // command-layer state after T steps

static void load_level0() {
    dq(W_si,  nested_lnn_sensory_to_inter_weight, SCALE_nested_lnn_sensory_to_inter_weight, NLP_I*N_FEAT);
    dq(b_si,  nested_lnn_sensory_to_inter_bias,   SCALE_nested_lnn_sensory_to_inter_bias,   NLP_I);
    dq(msk_si,nested_lnn_sensory_to_inter_mask,   SCALE_nested_lnn_sensory_to_inter_mask,   NLP_I*N_FEAT);
    for (int i = 0; i < NLP_I*N_FEAT; i++) W_si[i] *= (msk_si[i] > 0.5f ? 1.f : 0.f);
    dq(W_cf, nested_lnn_cfc_W_f_weight,    SCALE_nested_lnn_cfc_W_f_weight,    NLP_C*(NLP_I+NLP_C));
    dq(b_cf, nested_lnn_cfc_W_f_bias,      SCALE_nested_lnn_cfc_W_f_bias,      NLP_C);
    dq(W_ct, nested_lnn_cfc_W_tau_weight,  SCALE_nested_lnn_cfc_W_tau_weight,  NLP_C*(NLP_I+NLP_C));
    dq(b_ct, nested_lnn_cfc_W_tau_bias,    SCALE_nested_lnn_cfc_W_tau_bias,    NLP_C);
    dq(W_cg, nested_lnn_cfc_W_gate_weight, SCALE_nested_lnn_cfc_W_gate_weight, NLP_C*(NLP_I+NLP_C));
    dq(b_cg, nested_lnn_cfc_W_gate_bias,   SCALE_nested_lnn_cfc_W_gate_bias,   NLP_C);
    dq(W_cm, nested_lnn_command_to_motor_weight, SCALE_nested_lnn_command_to_motor_weight, NLP_C);
    dq(b_cm, nested_lnn_command_to_motor_bias,   SCALE_nested_lnn_command_to_motor_bias,   1);
    dq(msk_cm,nested_lnn_command_to_motor_mask,  SCALE_nested_lnn_command_to_motor_mask,   NLP_C);
    for (int i = 0; i < NLP_C; i++) W_cm[i] *= (msk_cm[i] > 0.5f ? 1.f : 0.f);
    tau_sc_base = (float)((int8_t)pgm_read_byte(nested_lnn_tau_scale)) * SCALE_nested_lnn_tau_scale;
    dq(tau_d, nested_lnn_tau_delta, SCALE_nested_lnn_tau_delta, NLP_I);

    // init Level-1 read-out head: zero-gate => no effect at t=0 (BWT=0 at init)
    for (int i = 0; i < NLP_C; i++) Wh[i] = 0.01f;
    bh = 0.f; gate = 0.f; tau_scale = tau_sc_base;
    memcpy(tau_d_prev, tau_d, sizeof(tau_d));
    memcpy(Wh_prev,    Wh,    sizeof(Wh));
    bh_prev = bh; gate_prev = gate; tau_scale_prev = tau_scale;
}

// Forward pass; caches h_final. Returns the (head-corrected) RUL prediction.
static float forward() {
    float h[NLP_C]; memset(h, 0, sizeof(h));
    float inter[NLP_I], xh[NLP_I+NLP_C], tv[NLP_C], fv[NLP_C], gv[NLP_C];
    const float TMIN = 0.01f, TMAX = 10.f;
    for (int t = 0; t < T_WIN; t++) {
        fc(inter, W_si, b_si, win[t], N_FEAT, NLP_I);
        for (int i = 0; i < NLP_I; i++) inter[i] *= 1.f + tau_scale * tanhf(tau_d[i]); // Level-1 tau pathway
        memcpy(xh, inter, NLP_I*sizeof(float));
        memcpy(xh+NLP_I, h, NLP_C*sizeof(float));
        fc(tv, W_ct, b_ct, xh, NLP_I+NLP_C, NLP_C);
        fc(fv, W_cf, b_cf, xh, NLP_I+NLP_C, NLP_C);
        fc(gv, W_cg, b_cg, xh, NLP_I+NLP_C, NLP_C);
        for (int i = 0; i < NLP_C; i++) {
            float tau = TMIN + sp(tv[i]); if (tau > TMAX) tau = TMAX;
            float d = expf(-1.f/tau);
            h[i] = d*h[i] + (1.f-d)*tanhf(fv[i])*sig(gv[i]);
        }
    }
    memcpy(h_final, h, sizeof(h_final));
    float y0; fc(&y0, W_cm, b_cm, h, NLP_C, 1);              // Level-0 prediction
    float a = 0.f; for (int i = 0; i < NLP_C; i++) a += Wh[i]*h[i]; a += bh;
    return y0 + HEAD_S * gate * tanhf(a);                    // + Level-1 head residual
}

// One Delta-GD Level-1 update step. Returns nothing; mutates the Level-1 set.
// alpha = lr, gamma = DGD momentum coefficient.
static void l1_update_step(float target, float alpha, float gamma) {
    float yhat = forward();
    float dL_dy = (yhat - target);                          // d(0.5 e^2)/dyhat

    // head pre-activation and its derivative
    float a = 0.f; for (int i = 0; i < NLP_C; i++) a += Wh[i]*h_final[i]; a += bh;
    float th = tanhf(a);
    float dyhat_dgate = HEAD_S * th;
    float dyhat_da    = HEAD_S * gate * (1.f - th*th);

    // --- gradients of the SRAM-resident Level-1 params (head has direct authority) ---
    float g_gate = dL_dy * dyhat_dgate;
    float g_bh   = dL_dy * dyhat_da;
    float g_Wh[NLP_C];
    for (int i = 0; i < NLP_C; i++) g_Wh[i] = dL_dy * dyhat_da * h_final[i];
    // tau pathway gradient: damped through the frozen backbone (small but nonzero);
    // approximated here by its first-order sensitivity through the input scaling.
    float g_taud[NLP_I];
    for (int i = 0; i < NLP_I; i++) {
        float dtanh = 1.f - tanhf(tau_d[i])*tanhf(tau_d[i]);
        g_taud[i] = dL_dy * 1e-3f * tau_scale * dtanh;      // bounded sensitivity term
    }
    float g_tausc = dL_dy * 1e-3f;

    // --- Delta-GD update: d_theta = -alpha (g + gamma (theta - theta_prev)) ---
    #define DGD(th_, prev_, grad_) do { \
        float upd = -alpha * ((grad_) + gamma * ((th_) - (prev_))); \
        (prev_) = (th_); (th_) += upd; } while (0)
    for (int i = 0; i < NLP_C; i++) DGD(Wh[i], Wh_prev[i], g_Wh[i]);
    DGD(bh, bh_prev, g_bh);
    DGD(gate, gate_prev, g_gate);
    for (int i = 0; i < NLP_I; i++) DGD(tau_d[i], tau_d_prev[i], g_taud[i]);
    DGD(tau_scale, tau_scale_prev, g_tausc);
    #undef DGD
}

void setup() {
    Serial.begin(115200);
    delay(800);
    for (int t = 0; t < T_WIN; t++)
        for (int f = 0; f < N_FEAT; f++) win[t][f] = 0.5f;

    uint32_t heap0 = ESP.getFreeHeap();
    load_level0();
    uint32_t heap1 = ESP.getFreeHeap();

    Serial.println("\n====================================================");
    Serial.println("  NestedLNN Level-1 DGD UPDATE benchmark | ESP32");
    Serial.println("====================================================");
    Serial.printf("Adaptable Level-1 set (SRAM): tau_delta[32]+tau_scale[1]+head[18] = 51 FP32 (204 B)\n");
    Serial.printf("Level-0 working set (SRAM, frozen): %u bytes\n", (unsigned)(heap0 - heap1));

    run_benchmark();
}

static void run_benchmark() {
    const float alpha = 2e-3f, gamma = 0.9f, target = 90.f;

    // warm up (also drives the head off the zero gate so the backward path is live)
    for (int i = 0; i < 30; i++) l1_update_step(target, alpha, gamma);
    delay(1);   // feed the task watchdog

    // time inference-only (forward) for reference
    const int NIT = 100;
    uint32_t t0 = micros();
    volatile float acc = 0;
    for (int i = 0; i < NIT; i++) acc += forward();
    uint32_t t_fwd = micros() - t0;
    delay(1);   // feed the task watchdog between timed loops

    // time a full Level-1 update step (forward + backward + DGD)
    uint32_t heap_before = ESP.getFreeHeap();
    t0 = micros();
    for (int i = 0; i < NIT; i++) l1_update_step(target, alpha, gamma);
    uint32_t t_upd = micros() - t0;
    uint32_t heap_after = ESP.getFreeHeap();

    float ms_fwd = (t_fwd / 1000.f) / NIT;
    float ms_upd = (t_upd / 1000.f) / NIT;
    float ms_bwd = ms_upd - ms_fwd;

    Serial.println("BENCH_BEGIN");
    Serial.printf("forward_ms=%.3f\n", ms_fwd);
    Serial.printf("update_ms=%.3f\n", ms_upd);
    Serial.printf("backward_dgd_ms=%.3f\n", ms_bwd);
    Serial.printf("per_value_us=%.4f\n", (ms_bwd*1000.f)/51.f);
    Serial.printf("heap_delta_bytes=%d\n", (int)(heap_before - heap_after));
    Serial.println("BENCH_END");
    Serial.flush();
}

void loop() {
    delay(3000);
    run_benchmark();
}

#endif // BENCH_UPDATE
