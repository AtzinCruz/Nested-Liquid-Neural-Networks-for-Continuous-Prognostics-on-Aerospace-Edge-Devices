/*
 * ESP32 inference benchmark — all 4 C-MAPSS RUL models
 *
 * Runs a single test window (30 timesteps x 17 features) through each model,
 * prints RUL prediction and inference time over Serial at 115200 baud.
 *
 * Memory strategy: one global workspace buffer (300 KB) shared across all
 * inference functions via a bump allocator. Only one model runs at a time, so
 * we reuse the same SRAM for every model's weight buffers.
 *
 * All weights live in Flash (PROGMEM) and are dequantized into the workspace
 * at inference time. Total Flash usage: ~142 KB INT8 across all 4 models.
 */

#include <Arduino.h>
#include <math.h>
#include <string.h>

#include "nested_lnn/weights_int8.h"
#include "nested_lnn/model_info.h"
#include "cfc/weights_int8.h"
#include "cfc/model_info.h"
#include "lstm/weights_int8.h"
#include "lstm/model_info.h"
#include "cnn_lstm/weights_int8.h"
#include "cnn_lstm/model_info.h"

// ============================================================================
// Shared heap workspace — allocated once at startup via malloc.
// All per-model weight buffers are suballocated from here (bump allocator).
// Only one model runs at a time, so all models share the same pool.
// CNN-LSTM is the largest: ~131 KB weights + activations. 160 KB is safe.
// ============================================================================
#define WS_BYTES (75 * 1024)  // peak: CfC needs ~70 KB
static uint8_t *ws;
static size_t   ws_ptr;

static float *wa(int n) {
    if (!ws) {  // re-allocate if freed by LSTM/CNN-LSTM
        ws = (uint8_t *)malloc(WS_BYTES);
        if (!ws) { Serial.println("OOM: re-alloc workspace"); while(1){} }
        ws_ptr = 0;
    }
    float *p = (float *)(ws + ws_ptr);
    ws_ptr += (size_t)n * sizeof(float);
    if (ws_ptr > WS_BYTES) {
        Serial.printf("ERROR: workspace overflow at %u bytes (need %u)\n",
                      (unsigned)WS_BYTES, (unsigned)ws_ptr);
        while (1) {}
    }
    return p;
}
static void ws_reset() { ws_ptr = 0; }

// ============================================================================
// Math helpers
// ============================================================================
static inline float relu(float x)     { return x > 0.f ? x : 0.f; }
static inline float sig(float x)      { return 1.f / (1.f + expf(-x)); }
static inline float sp(float x)       { return logf(1.f + expf(x)); }

// Dequantize PROGMEM INT8 -> float
static void dq(float *dst, const int8_t *src, float scale, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = (float)((int8_t)pgm_read_byte(&src[i])) * scale;
}

// row-major linear: W[out x in] @ x + b -> y
static void fc(float *y, const float *W, const float *b, const float *x, int in, int out) {
    for (int o = 0; o < out; o++) {
        float acc = b[o];
        const float *row = W + (size_t)o * in;
        for (int i = 0; i < in; i++) acc += row[i] * x[i];
        y[o] = acc;
    }
}

// ============================================================================
// Test window: 30 x 17  (0.5 = mid-scale sensor values in min-max)
// ============================================================================
#define T_WIN  30
#define N_FEAT 17
static float win[T_WIN][N_FEAT];

// ============================================================================
// 1. NestedLNN
//    Sensory(17) -NCP-> Inter(32) -CfC-> Command(16) -NCP-> Motor(1)
// ============================================================================
#define NLP_I  32
#define NLP_C  16

float run_nested_lnn() {
    ws_reset();
    float *W_si  = wa(NLP_I * N_FEAT);
    float *b_si  = wa(NLP_I);
    float *msk_si= wa(NLP_I * N_FEAT);
    float *W_cf  = wa(NLP_C * (NLP_I + NLP_C));
    float *b_cf  = wa(NLP_C);
    float *W_ct  = wa(NLP_C * (NLP_I + NLP_C));
    float *b_ct  = wa(NLP_C);
    float *W_cg  = wa(NLP_C * (NLP_I + NLP_C));
    float *b_cg  = wa(NLP_C);
    float *W_cm  = wa(NLP_C);
    float *b_cm  = wa(1);
    float *msk_cm= wa(NLP_C);
    float *tau_d = wa(NLP_I);
    float *h     = wa(NLP_C);
    float *inter = wa(NLP_I);
    float *xh    = wa(NLP_I + NLP_C);
    float *tau_v = wa(NLP_C);
    float *f_v   = wa(NLP_C);
    float *g_v   = wa(NLP_C);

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

    float tau_sc = (float)((int8_t)pgm_read_byte(nested_lnn_tau_scale)) * SCALE_nested_lnn_tau_scale;
    dq(tau_d, nested_lnn_tau_delta, SCALE_nested_lnn_tau_delta, NLP_I);

    memset(h, 0, NLP_C * sizeof(float));
    const float TMIN=0.01f, TMAX=10.f;

    for (int t = 0; t < T_WIN; t++) {
        fc(inter, W_si, b_si, win[t], N_FEAT, NLP_I);
        for (int i = 0; i < NLP_I; i++) inter[i] *= 1.f + tau_sc * tanhf(tau_d[i]);
        memcpy(xh, inter, NLP_I*sizeof(float));
        memcpy(xh+NLP_I, h, NLP_C*sizeof(float));
        fc(tau_v, W_ct, b_ct, xh, NLP_I+NLP_C, NLP_C);
        fc(f_v,   W_cf, b_cf, xh, NLP_I+NLP_C, NLP_C);
        fc(g_v,   W_cg, b_cg, xh, NLP_I+NLP_C, NLP_C);
        for (int i = 0; i < NLP_C; i++) {
            float tau = TMIN + sp(tau_v[i]); if (tau>TMAX) tau=TMAX;
            float d = expf(-1.f/tau);
            h[i] = d*h[i] + (1.f-d)*tanhf(f_v[i])*sig(g_v[i]);
        }
    }
    float out; fc(&out, W_cm, b_cm, h, NLP_C, 1);
    return 125.f * out;  // constant output scale (= RUL clip); see models/nested_lnn.py
}

// ============================================================================
// 2. CfC baseline
//    Linear(17->48) -> CfC(48) -> Linear(48->32)->ReLU->Linear(32->1)
// ============================================================================
#define CFC_H 48

float run_cfc() {
    ws_reset();
    float *W_ip = wa(CFC_H*N_FEAT);   float *b_ip = wa(CFC_H);
    float *W_f  = wa(CFC_H*(CFC_H+CFC_H)); float *b_f  = wa(CFC_H);
    float *W_t  = wa(CFC_H*(CFC_H+CFC_H)); float *b_t  = wa(CFC_H);
    float *W_g  = wa(CFC_H*(CFC_H+CFC_H)); float *b_g  = wa(CFC_H);
    float *W_h0 = wa(32*CFC_H); float *b_h0 = wa(32);
    float *W_h1 = wa(32);       float *b_h1 = wa(1);
    float *h    = wa(CFC_H);
    float *xp   = wa(CFC_H);
    float *xh   = wa(CFC_H+CFC_H);
    float *tv   = wa(CFC_H); float *fv = wa(CFC_H); float *gv = wa(CFC_H);
    float *mid  = wa(32);

    dq(W_ip,cfc_input_proj_weight,  SCALE_cfc_input_proj_weight,  CFC_H*N_FEAT);
    dq(b_ip,cfc_input_proj_bias,    SCALE_cfc_input_proj_bias,    CFC_H);
    dq(W_f, cfc_cfc_W_f_weight,     SCALE_cfc_cfc_W_f_weight,     CFC_H*(CFC_H+CFC_H));
    dq(b_f, cfc_cfc_W_f_bias,       SCALE_cfc_cfc_W_f_bias,       CFC_H);
    dq(W_t, cfc_cfc_W_tau_weight,   SCALE_cfc_cfc_W_tau_weight,   CFC_H*(CFC_H+CFC_H));
    dq(b_t, cfc_cfc_W_tau_bias,     SCALE_cfc_cfc_W_tau_bias,     CFC_H);
    dq(W_g, cfc_cfc_W_gate_weight,  SCALE_cfc_cfc_W_gate_weight,  CFC_H*(CFC_H+CFC_H));
    dq(b_g, cfc_cfc_W_gate_bias,    SCALE_cfc_cfc_W_gate_bias,    CFC_H);
    dq(W_h0,cfc_head_0_weight,      SCALE_cfc_head_0_weight,      32*CFC_H);
    dq(b_h0,cfc_head_0_bias,        SCALE_cfc_head_0_bias,        32);
    dq(W_h1,cfc_head_2_weight,      SCALE_cfc_head_2_weight,      32);
    dq(b_h1,cfc_head_2_bias,        SCALE_cfc_head_2_bias,        1);

    memset(h, 0, CFC_H*sizeof(float));
    const float TMIN=0.01f, TMAX=10.f;

    for (int t = 0; t < T_WIN; t++) {
        fc(xp, W_ip, b_ip, win[t], N_FEAT, CFC_H);
        memcpy(xh, xp, CFC_H*sizeof(float));
        memcpy(xh+CFC_H, h, CFC_H*sizeof(float));
        fc(tv, W_t, b_t, xh, CFC_H+CFC_H, CFC_H);
        fc(fv, W_f, b_f, xh, CFC_H+CFC_H, CFC_H);
        fc(gv, W_g, b_g, xh, CFC_H+CFC_H, CFC_H);
        for (int i = 0; i < CFC_H; i++) {
            float tau = TMIN + sp(tv[i]); if (tau>TMAX) tau=TMAX;
            float d = expf(-1.f/tau);
            h[i] = d*h[i] + (1.f-d)*tanhf(fv[i])*sig(gv[i]);
        }
    }
    float out;
    fc(mid, W_h0, b_h0, h, CFC_H, 32);
    for (int i=0;i<32;i++) mid[i]=relu(mid[i]);
    fc(&out, W_h1, b_h1, mid, 32, 1);
    return out;
}

// ============================================================================
// 3. LSTM baseline   input=17, hidden=64, 2 layers
// ============================================================================
#define LSTM_IN 17
#define LSTM_H  64

static void lstm_cell(float *hn, float *cn, const float *x, const float *h, const float *c,
                      const float *wih, const float *whh, const float *bih, const float *bhh,
                      int in_sz, int hid, float *gates) {
    for (int g = 0; g < 4*hid; g++) {
        float acc = bih[g]+bhh[g];
        for (int i=0;i<in_sz;i++) acc += wih[(size_t)g*in_sz+i]*x[i];
        for (int i=0;i<hid;  i++) acc += whh[(size_t)g*hid +i]*h[i];
        gates[g] = acc;
    }
    for (int i=0;i<hid;i++) {
        float ig=sig(gates[i]), fg=sig(gates[hid+i]);
        float gg=tanhf(gates[2*hid+i]), og=sig(gates[3*hid+i]);
        cn[i] = fg*c[i]+ig*gg;
        hn[i] = og*tanhf(cn[i]);
    }
}

// Helpers: malloc a float array and dequantize into it, then free when done.
// This lets large models run with only one layer in SRAM at a time.
static float *mq(const int8_t *pgm, float scale, int n) {
    float *p = (float *)malloc((size_t)n * sizeof(float));
    if (!p) { Serial.printf("OOM: need %u bytes\n",(unsigned)n*4); while(1){} }
    dq(p, pgm, scale, n);
    return p;
}

float run_lstm() {
    // Release the bump workspace so malloc has max contiguous heap for large matrices
    free(ws); ws = nullptr; ws_ptr = 0;

    float h0[LSTM_H]={}, c0[LSTM_H]={}, h1[LSTM_H]={}, c1[LSTM_H]={};
    float h0n[LSTM_H], c0n[LSTM_H], h1n[LSTM_H], c1n[LSTM_H];
    float gates[4*LSTM_H];

    // Layer 0 weights: malloc, run all T steps, free
    {
        float *wih0 = mq(lstm_lstm_weight_ih_l0,SCALE_lstm_lstm_weight_ih_l0,4*LSTM_H*LSTM_IN);
        float *whh0 = mq(lstm_lstm_weight_hh_l0,SCALE_lstm_lstm_weight_hh_l0,4*LSTM_H*LSTM_H);
        float *bih0 = mq(lstm_lstm_bias_ih_l0,  SCALE_lstm_lstm_bias_ih_l0,  4*LSTM_H);
        float *bhh0 = mq(lstm_lstm_bias_hh_l0,  SCALE_lstm_lstm_bias_hh_l0,  4*LSTM_H);
        // store layer-0 outputs for layer-1 input
        static float l0out[T_WIN][LSTM_H];
        for (int t=0;t<T_WIN;t++) {
            lstm_cell(h0n,c0n,win[t],h0,c0,wih0,whh0,bih0,bhh0,LSTM_IN,LSTM_H,gates);
            memcpy(h0,h0n,LSTM_H*4); memcpy(c0,c0n,LSTM_H*4);
            memcpy(l0out[t],h0,LSTM_H*4);
        }
        free(wih0); free(whh0); free(bih0); free(bhh0);

        // Layer 1 weights
        float *wih1 = mq(lstm_lstm_weight_ih_l1,SCALE_lstm_lstm_weight_ih_l1,4*LSTM_H*LSTM_H);
        float *whh1 = mq(lstm_lstm_weight_hh_l1,SCALE_lstm_lstm_weight_hh_l1,4*LSTM_H*LSTM_H);
        float *bih1 = mq(lstm_lstm_bias_ih_l1,  SCALE_lstm_lstm_bias_ih_l1,  4*LSTM_H);
        float *bhh1 = mq(lstm_lstm_bias_hh_l1,  SCALE_lstm_lstm_bias_hh_l1,  4*LSTM_H);
        for (int t=0;t<T_WIN;t++) {
            lstm_cell(h1n,c1n,l0out[t],h1,c1,wih1,whh1,bih1,bhh1,LSTM_H,LSTM_H,gates);
            memcpy(h1,h1n,LSTM_H*4); memcpy(c1,c1n,LSTM_H*4);
        }
        free(wih1); free(whh1); free(bih1); free(bhh1);
    }

    // Head
    float *W_h0 = mq(lstm_head_0_weight,SCALE_lstm_head_0_weight,32*LSTM_H);
    float *b_h0 = mq(lstm_head_0_bias,  SCALE_lstm_head_0_bias,  32);
    float mid[32];
    fc(mid, W_h0, b_h0, h1, LSTM_H, 32);
    free(W_h0); free(b_h0);
    for (int i=0;i<32;i++) mid[i]=relu(mid[i]);

    float *W_h1 = mq(lstm_head_2_weight,SCALE_lstm_head_2_weight,32);
    float *b_h1 = mq(lstm_head_2_bias,  SCALE_lstm_head_2_bias,  1);
    float out; fc(&out, W_h1, b_h1, mid, 32, 1);
    free(W_h1); free(b_h1);
    return out;
}

// ============================================================================
// 4. CNN-LSTM   Conv1d(17->32,k=3) x2 -> 2-layer LSTM(32->64) -> Head
// ============================================================================
#define CNN_IN 17
#define CNN_CH 32
#define CNN_K  3
#define CNN_H  64

float run_cnn_lstm() {
    // Ensure workspace is freed before large mallocs
    if (ws) { free(ws); ws = nullptr; ws_ptr = 0; }

    // Conv output buffers — static to avoid stack pressure
    static float cv0[T_WIN][CNN_CH], cv1[T_WIN][CNN_CH];

    // Conv1: weights malloc'd, used, freed
    {
        float *W_c0 = mq(cnn_lstm_conv_0_weight,SCALE_cnn_lstm_conv_0_weight,CNN_CH*CNN_IN*CNN_K);
        float *b_c0 = mq(cnn_lstm_conv_0_bias,  SCALE_cnn_lstm_conv_0_bias,  CNN_CH);
        for (int t=0;t<T_WIN;t++)
            for (int oc=0;oc<CNN_CH;oc++) {
                float acc=b_c0[oc];
                for (int ic=0;ic<CNN_IN;ic++)
                    for (int k=0;k<CNN_K;k++) {
                        int ti=t+k-1;
                        float v=(ti>=0&&ti<T_WIN)?win[ti][ic]:0.f;
                        acc+=W_c0[(oc*CNN_IN+ic)*CNN_K+k]*v;
                    }
                cv0[t][oc]=relu(acc);
            }
        free(W_c0); free(b_c0);
    }
    // Conv2
    {
        float *W_c1 = mq(cnn_lstm_conv_2_weight,SCALE_cnn_lstm_conv_2_weight,CNN_CH*CNN_CH*CNN_K);
        float *b_c1 = mq(cnn_lstm_conv_2_bias,  SCALE_cnn_lstm_conv_2_bias,  CNN_CH);
        for (int t=0;t<T_WIN;t++)
            for (int oc=0;oc<CNN_CH;oc++) {
                float acc=b_c1[oc];
                for (int ic=0;ic<CNN_CH;ic++)
                    for (int k=0;k<CNN_K;k++) {
                        int ti=t+k-1;
                        float v=(ti>=0&&ti<T_WIN)?cv0[ti][ic]:0.f;
                        acc+=W_c1[(oc*CNN_CH+ic)*CNN_K+k]*v;
                    }
                cv1[t][oc]=relu(acc);
            }
        free(W_c1); free(b_c1);
    }

    float h0[CNN_H]={}, c0[CNN_H]={}, h1[CNN_H]={}, c1[CNN_H]={};
    float h0n[CNN_H], c0n[CNN_H], h1n[CNN_H], c1n[CNN_H];
    float gates[4*CNN_H];

    // LSTM layer 0 (input=CNN_CH)
    {
        static float l0out[T_WIN][CNN_H];
        float *wih0 = mq(cnn_lstm_lstm_weight_ih_l0,SCALE_cnn_lstm_lstm_weight_ih_l0,4*CNN_H*CNN_CH);
        float *whh0 = mq(cnn_lstm_lstm_weight_hh_l0,SCALE_cnn_lstm_lstm_weight_hh_l0,4*CNN_H*CNN_H);
        float *bih0 = mq(cnn_lstm_lstm_bias_ih_l0,  SCALE_cnn_lstm_lstm_bias_ih_l0,  4*CNN_H);
        float *bhh0 = mq(cnn_lstm_lstm_bias_hh_l0,  SCALE_cnn_lstm_lstm_bias_hh_l0,  4*CNN_H);
        for (int t=0;t<T_WIN;t++) {
            lstm_cell(h0n,c0n,cv1[t],h0,c0,wih0,whh0,bih0,bhh0,CNN_CH,CNN_H,gates);
            memcpy(h0,h0n,CNN_H*4); memcpy(c0,c0n,CNN_H*4);
            memcpy(l0out[t],h0,CNN_H*4);
        }
        free(wih0); free(whh0); free(bih0); free(bhh0);

        // LSTM layer 1
        float *wih1 = mq(cnn_lstm_lstm_weight_ih_l1,SCALE_cnn_lstm_lstm_weight_ih_l1,4*CNN_H*CNN_H);
        float *whh1 = mq(cnn_lstm_lstm_weight_hh_l1,SCALE_cnn_lstm_lstm_weight_hh_l1,4*CNN_H*CNN_H);
        float *bih1 = mq(cnn_lstm_lstm_bias_ih_l1,  SCALE_cnn_lstm_lstm_bias_ih_l1,  4*CNN_H);
        float *bhh1 = mq(cnn_lstm_lstm_bias_hh_l1,  SCALE_cnn_lstm_lstm_bias_hh_l1,  4*CNN_H);
        for (int t=0;t<T_WIN;t++) {
            lstm_cell(h1n,c1n,l0out[t],h1,c1,wih1,whh1,bih1,bhh1,CNN_H,CNN_H,gates);
            memcpy(h1,h1n,CNN_H*4); memcpy(c1,c1n,CNN_H*4);
        }
        free(wih1); free(whh1); free(bih1); free(bhh1);
    }

    // Head
    float *W_h0 = mq(cnn_lstm_head_0_weight,SCALE_cnn_lstm_head_0_weight,32*CNN_H);
    float *b_h0 = mq(cnn_lstm_head_0_bias,  SCALE_cnn_lstm_head_0_bias,  32);
    float mid[32];
    fc(mid, W_h0, b_h0, h1, CNN_H, 32);
    free(W_h0); free(b_h0);
    for (int i=0;i<32;i++) mid[i]=relu(mid[i]);

    float *W_h1 = mq(cnn_lstm_head_2_weight,SCALE_cnn_lstm_head_2_weight,32);
    float *b_h1 = mq(cnn_lstm_head_2_bias,  SCALE_cnn_lstm_head_2_bias,  1);
    float out; fc(&out, W_h1, b_h1, mid, 32, 1);
    free(W_h1); free(b_h1);
    return out;
}

// ============================================================================
// Arduino
// ============================================================================
typedef float (*InferenceFn)();
static const struct { const char *name; InferenceFn fn; } MODELS[] = {
    {"NestedLNN", run_nested_lnn},
    {"CfC      ", run_cfc},
    {"LSTM     ", run_lstm},
    {"CNN-LSTM ", run_cnn_lstm},
};

static void run_all() {
    Serial.printf("%-12s  %12s  %10s\n", "Model", "RUL (cycles)", "Time (ms)");
    Serial.println("--------------------------------------------------");
    for (int m = 0; m < 4; m++) {
        uint32_t t0 = micros();
        float rul = MODELS[m].fn();
        float ms  = (micros()-t0)/1000.f;
        Serial.printf("%-12s  %12.2f  %10.3f\n", MODELS[m].name, rul, ms);
    }
    Serial.printf("Workspace peak: %u / %u bytes\n", (unsigned)ws_ptr, (unsigned)WS_BYTES);
}

void setup() {
    Serial.begin(115200);
    delay(800);

    Serial.printf("Free heap: %u  Max block: %u\n",
                  ESP.getFreeHeap(), ESP.getMaxAllocHeap());
    ws = (uint8_t *)malloc(WS_BYTES);
    if (!ws) {
        // Try ps_malloc (PSRAM) if available, else shrink
        Serial.printf("FATAL: malloc %u bytes failed (max block=%u)\n",
                      (unsigned)WS_BYTES, ESP.getMaxAllocHeap());
        while (1) {}
    }
    Serial.printf("Workspace: %u bytes OK\n", (unsigned)WS_BYTES);

    for (int t=0;t<T_WIN;t++)
        for (int f=0;f<N_FEAT;f++)
            win[t][f]=0.5f;

    Serial.println("\n====================================================");
    Serial.println("  C-MAPSS RUL Inference Benchmark  |  ESP32  |  INT8");
    Serial.println("====================================================\n");
    run_all();
    Serial.println("\nRepeating every 5 s ...");
}

void loop() {
    delay(5000);
    Serial.println();
    run_all();
}
