// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ZX
//
// ZOE streamed-execution bridge.
//
// This shim executes Qwen2 transformer layers with the pinned llama.cpp ggml
// CPU kernels while the weight bytes are owned and supplied by ZOE. It never
// maps or loads the model weights itself:
//
//   * a vocab-only llama_model is loaded to reuse the exact tokenizer, chat
//     template and end-of-generation tokens of the GGUF file;
//   * every weight tensor is created with `no_alloc = true` and its `data`
//     pointer is set into the caller-provided group buffer;
//   * activations, the attention mask and the graph live in a bounded step
//     arena; the KV cache and the hidden state are owned by this handle;
//   * all execution is synchronous, so the caller may release a group buffer
//     as soon as the layer call returns.
//
// No value is fabricated: logits come from ggml graph execution and tokens
// come from llama_tokenize / llama_token_to_piece.

#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
#endif

#if defined(_MSC_VER)
#define ZOE_ALIGNED_ALLOC(size, align) _aligned_malloc((size), (align))
#define ZOE_ALIGNED_FREE(ptr) _aligned_free((ptr))
#else
static void *zoe_aligned_alloc_impl(size_t size, size_t align) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) {
        return NULL;
    }
    return p;
}
#define ZOE_ALIGNED_ALLOC(size, align) zoe_aligned_alloc_impl((size), (align))
#define ZOE_ALIGNED_FREE(ptr) free((ptr))
#endif

#define ZOE_STREAM_ALIGN 64
#define ZOE_STREAM_META_BYTES (2u * 1024u * 1024u)
#define ZOE_STREAM_ARENA_BASE (24u * 1024u * 1024u)

enum {
    ZOE_ROLE_UNKNOWN = 0,
    ZOE_ROLE_ATTN_NORM = 1,
    ZOE_ROLE_Q = 2,
    ZOE_ROLE_Q_BIAS = 3,
    ZOE_ROLE_K = 4,
    ZOE_ROLE_K_BIAS = 5,
    ZOE_ROLE_V = 6,
    ZOE_ROLE_V_BIAS = 7,
    ZOE_ROLE_O = 8,
    ZOE_ROLE_FFN_NORM = 9,
    ZOE_ROLE_GATE = 10,
    ZOE_ROLE_UP = 11,
    ZOE_ROLE_DOWN = 12,
    ZOE_ROLE_FINAL_NORM = 13,
    ZOE_ROLE_OUTPUT = 14,
    ZOE_ROLE_OUTPUT_BIAS = 15,
    ZOE_ROLE_TOKEN_EMBED = 16,
    ZOE_ROLE_COUNT = 17
};

typedef struct zoe_stream_tensor {
    int32_t role;
    int32_t type;
    int32_t n_dims;
    int64_t ne[4];
    uint64_t data_offset;
} zoe_stream_tensor;

typedef struct zoe_stream {
    struct llama_model *model;
    const struct llama_vocab *vocab;

    int32_t n_ctx;
    int32_t n_ctx_train;
    int32_t n_threads;
    int32_t n_embd;
    int32_t n_layer;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t n_ff;
    int32_t n_vocab;
    int32_t head_dim;
    int32_t n_embd_kv;
    int32_t rope_type;
    int32_t max_chunk;
    float rope_theta;
    float rms_eps;

    void *step_mem;
    size_t step_mem_size;
    struct ggml_context *step_ctx;
    struct ggml_context *meta_ctx;

    float *hidden;
    size_t hidden_bytes;

    // Read-back of the current step's rotary-embedded queries. The graph that
    // produces K/V must finish before the attention graph can read the cache,
    // so queries are copied here and re-bound as an input of the second graph.
    float *q_buf;
    size_t q_buf_bytes;

    // K cache: per layer [n_embd_kv, n_ctx] (one contiguous row per token).
    // V cache: per layer [n_head_kv, head_dim, n_ctx] (one contiguous run of
    // positions per head element) because the attention product reduces over
    // positions, which must be the innermost dimension of the V operand.
    void *kv_k;
    void *kv_v;
    size_t kv_layer_bytes;
    size_t kv_bytes;

    char error[512];
} zoe_stream;

static void zoe_stream_set_error(zoe_stream *s, char *err, int32_t err_len,
                                 const char *message) {
    if (s != NULL && message != NULL) {
        snprintf(s->error, sizeof(s->error), "%s", message);
    }
    if (err != NULL && err_len > 0) {
        snprintf(err, (size_t)err_len, "%s",
                 message != NULL ? message : "unknown stream error");
    }
}

static int zoe_stream_fail(zoe_stream *s, char *err, int32_t err_len,
                           const char *message) {
    zoe_stream_set_error(s, err, err_len, message);
    return -1;
}

static int32_t zoe_stream_compute_chunk(int32_t n_ctx, int32_t n_head) {
    const int64_t budget = 16LL * 1024LL * 1024LL;
    int64_t per_token = (int64_t)n_ctx * (int64_t)n_head * 4LL;
    if (per_token <= 0) {
        return 1;
    }
    int64_t chunk = budget / per_token;
    if (chunk > 32) {
        chunk = 32;
    }
    if (chunk < 1) {
        chunk = 1;
    }
    return (int32_t)chunk;
}

static int zoe_stream_backend_ready = 0;

int32_t zoe_stream_backend_init(void) {
    if (!zoe_stream_backend_ready) {
        llama_backend_init();
        zoe_stream_backend_ready = 1;
    }
    return 0;
}

static int zoe_stream_validate_desc(const zoe_stream_tensor *d,
                                    const uint8_t *base, size_t group_len,
                                    char *err, int32_t err_len) {
    if (d == NULL || base == NULL) {
        snprintf(err, (size_t)err_len, "null tensor descriptor or group buffer");
        return -1;
    }
    if (d->n_dims < 1 || d->n_dims > 4) {
        snprintf(err, (size_t)err_len, "tensor has invalid rank %d", d->n_dims);
        return -1;
    }
    if (d->type < 0 || d->type >= (int32_t)GGML_TYPE_COUNT) {
        snprintf(err, (size_t)err_len, "tensor has invalid ggml type %d", d->type);
        return -1;
    }
    for (int32_t i = 0; i < d->n_dims; i++) {
        if (d->ne[i] <= 0) {
            snprintf(err, (size_t)err_len, "tensor has non-positive dimension");
            return -1;
        }
    }
    return 0;
}

// Creates a tensor descriptor in the metadata context and points its data at
// the corresponding bytes of the caller-owned group buffer. The metadata
// context has `no_alloc = true`, so only the descriptor itself is allocated.
static struct ggml_tensor *zoe_stream_bind_tensor(struct ggml_context *meta,
                                                  const zoe_stream_tensor *d,
                                                  const uint8_t *base,
                                                  size_t group_len,
                                                  char *err, int32_t err_len) {
    if (zoe_stream_validate_desc(d, base, group_len, err, err_len) != 0) {
        return NULL;
    }
    struct ggml_tensor *t = ggml_new_tensor(meta, (enum ggml_type)d->type,
                                            (int)d->n_dims, d->ne);
    if (t == NULL) {
        snprintf(err, (size_t)err_len, "ggml_new_tensor returned null");
        return NULL;
    }
    const size_t bytes = ggml_nbytes(t);
    if (d->data_offset > group_len || bytes > group_len - (size_t)d->data_offset) {
        snprintf(err, (size_t)err_len,
                 "tensor bytes [%llu, %llu) exceed group length %llu",
                 (unsigned long long)d->data_offset,
                 (unsigned long long)(d->data_offset + bytes),
                 (unsigned long long)group_len);
        return NULL;
    }
    t->data = (void *)(base + (size_t)d->data_offset);
    return t;
}

static struct ggml_tensor *zoe_stream_lookup(struct ggml_tensor **slots,
                                             int32_t role) {
    if (role <= ZOE_ROLE_UNKNOWN || role >= ZOE_ROLE_COUNT) {
        return NULL;
    }
    return slots[role];
}

static int zoe_stream_check_shape(struct ggml_tensor *t, int32_t role,
                                  int32_t n_embd, int32_t n_ff,
                                  int32_t n_head, int32_t n_head_kv,
                                  int32_t head_dim, int32_t n_vocab,
                                  char *err, int32_t err_len) {
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t expected1 = -1;
    int64_t want0 = 0;
    int64_t want1 = -1;

    switch (role) {
        case ZOE_ROLE_ATTN_NORM:
        case ZOE_ROLE_FFN_NORM:
        case ZOE_ROLE_FINAL_NORM:
            want0 = n_embd;
            want1 = 1;
            break;
        case ZOE_ROLE_Q:
            want0 = n_embd;
            want1 = n_embd;
            break;
        case ZOE_ROLE_K:
        case ZOE_ROLE_V:
            want0 = n_embd;
            want1 = (int64_t)head_dim * n_head_kv;
            break;
        case ZOE_ROLE_O:
            want0 = n_embd;
            want1 = n_embd;
            break;
        case ZOE_ROLE_GATE:
        case ZOE_ROLE_UP:
            want0 = n_embd;
            want1 = n_ff;
            break;
        case ZOE_ROLE_DOWN:
            want0 = n_ff;
            want1 = n_embd;
            break;
        case ZOE_ROLE_OUTPUT:
            want0 = n_embd;
            want1 = n_vocab;
            break;
        case ZOE_ROLE_Q_BIAS:
            want0 = n_embd;
            want1 = 1;
            break;
        case ZOE_ROLE_K_BIAS:
        case ZOE_ROLE_V_BIAS:
            want0 = (int64_t)head_dim * n_head_kv;
            want1 = 1;
            break;
        case ZOE_ROLE_OUTPUT_BIAS:
            want0 = n_vocab;
            want1 = 1;
            break;
        default:
            return 0;
    }

    if (ne0 != want0 || (want1 >= 0 && ne1 != want1)) {
        snprintf(err, (size_t)err_len,
                 "tensor role %d has shape [%lld, %lld], expected [%lld, %lld]",
                 role, (long long)ne0, (long long)ne1,
                 (long long)want0, (long long)want1);
        return -1;
    }
    (void)expected1;
    return 0;
}

int32_t zoe_stream_create(const char *path, int32_t n_ctx, int32_t n_ctx_train,
                          int32_t n_threads, int32_t n_embd, int32_t n_layer,
                          int32_t n_head, int32_t n_head_kv, int32_t n_ff,
                          int32_t n_vocab, int32_t head_dim, float rope_theta,
                          float rms_eps, zoe_stream **out, char *err,
                          int32_t err_len) {
    if (out == NULL) {
        return -1;
    }
    *out = NULL;
    if (path == NULL || n_ctx <= 0 || n_threads <= 0 || n_embd <= 0 ||
        n_layer <= 0 || n_head <= 0 || n_head_kv <= 0 || n_ff <= 0 ||
        n_vocab <= 0 || head_dim <= 0) {
        if (err != NULL && err_len > 0) {
            snprintf(err, (size_t)err_len, "invalid stream parameters");
        }
        return -1;
    }
    if ((int64_t)n_head * head_dim != (int64_t)n_embd) {
        if (err != NULL && err_len > 0) {
            snprintf(err, (size_t)err_len,
                     "head_dim*n_head does not equal n_embd");
        }
        return -1;
    }

    zoe_stream_backend_init();

    zoe_stream *s = (zoe_stream *)calloc(1, sizeof(zoe_stream));
    if (s == NULL) {
        if (err != NULL && err_len > 0) {
            snprintf(err, (size_t)err_len, "out of memory allocating stream handle");
        }
        return -1;
    }
    s->n_ctx = n_ctx;
    s->n_threads = n_threads;
    s->n_embd = n_embd;
    s->n_layer = n_layer;
    s->n_head = n_head;
    s->n_head_kv = n_head_kv;
    s->n_ff = n_ff;
    s->n_vocab = n_vocab;
    s->head_dim = head_dim;
    s->rope_theta = rope_theta;
    s->rms_eps = rms_eps;

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.use_mmap = true;
    mparams.use_mlock = false;
    mparams.vocab_only = true;
    mparams.use_extra_bufts = false;

    s->model = llama_model_load_from_file(path, mparams);
    if (s->model == NULL) {
        zoe_stream_fail(s, err, err_len,
                        "vocab-only llama_model_load_from_file failed");
        free(s);
        return -1;
    }
    s->vocab = llama_model_get_vocab(s->model);
    if (s->vocab == NULL) {
        llama_model_free(s->model);
        free(s);
        if (err != NULL && err_len > 0) {
            snprintf(err, (size_t)err_len, "llama_model_get_vocab failed");
        }
        return -1;
    }
    s->n_ctx_train = llama_model_n_ctx_train(s->model);
    if (n_ctx_train > 0) {
        // The vocab-only handle does not always recover the training context,
        // and RoPE scaling must use the value declared by the GGUF metadata.
        s->n_ctx_train = n_ctx_train;
    }
    if (s->n_ctx_train <= 0) {
        zoe_stream_fail(s, err, err_len,
                        "training context length is unknown");
        llama_model_free(s->model);
        free(s);
        return -1;
    }
    // The RoPE variant is a property of the architecture, not of the caller.
    // Querying the loaded model keeps ZOE from silently using the wrong layout.
    s->rope_type = (int32_t)llama_model_rope_type(s->model);
    if (s->rope_type < 0) {
        zoe_stream_fail(s, err, err_len,
                        "model reports an unsupported RoPE type");
        llama_model_free(s->model);
        free(s);
        return -1;
    }
    const int32_t vocab_tokens = llama_vocab_n_tokens(s->vocab);
    if (vocab_tokens != n_vocab) {
        char message[256];
        snprintf(message, sizeof(message),
                 "vocab size mismatch: shim %d, GGUF %d", n_vocab, vocab_tokens);
        zoe_stream_fail(s, err, err_len, message);
        llama_model_free(s->model);
        free(s);
        return -1;
    }

    s->max_chunk = zoe_stream_compute_chunk(n_ctx, n_head);
    s->n_embd_kv = head_dim * n_head_kv;

    const int64_t attn_bytes = 4LL * (int64_t)n_ctx * (int64_t)s->max_chunk *
                               (int64_t)n_head * 4LL;
    const int64_t act_bytes = 12LL * (int64_t)s->max_chunk *
                              ((int64_t)n_embd + (int64_t)n_ff) * 4LL;
    int64_t arena_bytes = (int64_t)ZOE_STREAM_ARENA_BASE + attn_bytes + act_bytes;
    if (arena_bytes < 0 || arena_bytes > (int64_t)(1024LL * 1024LL * 1024LL)) {
        zoe_stream_fail(s, err, err_len,
                        "streaming step arena would exceed 1 GiB");
        llama_model_free(s->model);
        free(s);
        return -1;
    }
    arena_bytes = (arena_bytes + 1024LL * 1024LL - 1) & ~(1024LL * 1024LL - 1);
    s->step_mem_size = (size_t)arena_bytes;
    s->step_mem = ZOE_ALIGNED_ALLOC(s->step_mem_size, ZOE_STREAM_ALIGN);
    if (s->step_mem == NULL) {
        zoe_stream_fail(s, err, err_len, "out of memory allocating step arena");
        llama_model_free(s->model);
        free(s);
        return -1;
    }

    struct ggml_init_params step_params = {
        /*.mem_size   =*/ s->step_mem_size,
        /*.mem_buffer =*/ s->step_mem,
        /*.no_alloc   =*/ false,
    };
    s->step_ctx = ggml_init(step_params);
    if (s->step_ctx == NULL) {
        zoe_stream_fail(s, err, err_len, "ggml_init(step) failed");
        ZOE_ALIGNED_FREE(s->step_mem);
        llama_model_free(s->model);
        free(s);
        return -1;
    }

    struct ggml_init_params meta_params = {
        /*.mem_size   =*/ ZOE_STREAM_META_BYTES,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    s->meta_ctx = ggml_init(meta_params);
    if (s->meta_ctx == NULL) {
        zoe_stream_fail(s, err, err_len, "ggml_init(meta) failed");
        ggml_free(s->step_ctx);
        ZOE_ALIGNED_FREE(s->step_mem);
        llama_model_free(s->model);
        free(s);
        return -1;
    }

    s->hidden_bytes = (size_t)n_embd * (size_t)s->max_chunk * sizeof(float);
    s->hidden = (float *)ZOE_ALIGNED_ALLOC(s->hidden_bytes, ZOE_STREAM_ALIGN);
    if (s->hidden == NULL) {
        zoe_stream_fail(s, err, err_len, "out of memory allocating hidden state");
        ggml_free(s->meta_ctx);
        ggml_free(s->step_ctx);
        ZOE_ALIGNED_FREE(s->step_mem);
        llama_model_free(s->model);
        free(s);
        return -1;
    }

    s->q_buf_bytes = s->hidden_bytes;
    s->q_buf = (float *)ZOE_ALIGNED_ALLOC(s->q_buf_bytes, ZOE_STREAM_ALIGN);
    if (s->q_buf == NULL) {
        zoe_stream_fail(s, err, err_len, "out of memory allocating query buffer");
        ZOE_ALIGNED_FREE(s->hidden);
        ggml_free(s->meta_ctx);
        ggml_free(s->step_ctx);
        ZOE_ALIGNED_FREE(s->step_mem);
        llama_model_free(s->model);
        free(s);
        return -1;
    }

    const uint64_t kv_layer = (uint64_t)head_dim * (uint64_t)n_ctx *
                              (uint64_t)n_head_kv * sizeof(float);
    const uint64_t kv_total = kv_layer * (uint64_t)n_layer * 2u;
    if (kv_total == 0 || kv_total > (uint64_t)SIZE_MAX) {
        zoe_stream_fail(s, err, err_len, "KV cache size overflows");
        ZOE_ALIGNED_FREE(s->q_buf);
        ZOE_ALIGNED_FREE(s->hidden);
        ggml_free(s->meta_ctx);
        ggml_free(s->step_ctx);
        ZOE_ALIGNED_FREE(s->step_mem);
        llama_model_free(s->model);
        free(s);
        return -1;
    }
    s->kv_layer_bytes = (size_t)kv_layer;
    s->kv_bytes = (size_t)kv_total;
    s->kv_k = ZOE_ALIGNED_ALLOC(s->kv_bytes, ZOE_STREAM_ALIGN);
    s->kv_v = ZOE_ALIGNED_ALLOC(s->kv_bytes, ZOE_STREAM_ALIGN);
    if (s->kv_k == NULL || s->kv_v == NULL) {
        zoe_stream_fail(s, err, err_len, "out of memory allocating KV cache");
        ZOE_ALIGNED_FREE(s->kv_v);
        ZOE_ALIGNED_FREE(s->kv_k);
        ZOE_ALIGNED_FREE(s->q_buf);
        ZOE_ALIGNED_FREE(s->hidden);
        ggml_free(s->meta_ctx);
        ggml_free(s->step_ctx);
        ZOE_ALIGNED_FREE(s->step_mem);
        llama_model_free(s->model);
        free(s);
        return -1;
    }
    memset(s->kv_k, 0, s->kv_bytes);
    memset(s->kv_v, 0, s->kv_bytes);

    *out = s;
    return 0;
}

void zoe_stream_free(zoe_stream *s) {
    if (s == NULL) {
        return;
    }
    ZOE_ALIGNED_FREE(s->kv_v);
    ZOE_ALIGNED_FREE(s->kv_k);
    ZOE_ALIGNED_FREE(s->q_buf);
    ZOE_ALIGNED_FREE(s->hidden);
    if (s->meta_ctx != NULL) {
        ggml_free(s->meta_ctx);
    }
    if (s->step_ctx != NULL) {
        ggml_free(s->step_ctx);
    }
    if (s->step_mem != NULL) {
        ZOE_ALIGNED_FREE(s->step_mem);
    }
    if (s->model != NULL) {
        llama_model_free(s->model);
    }
    free(s);
}

int32_t zoe_stream_info(zoe_stream *s, int32_t *n_vocab, int32_t *n_ctx_train,
                        int32_t *max_chunk, uint64_t *kv_bytes,
                        uint64_t *arena_bytes, int32_t *rope_type) {
    if (s == NULL) {
        return -1;
    }
    if (n_vocab != NULL) {
        *n_vocab = s->n_vocab;
    }
    if (n_ctx_train != NULL) {
        *n_ctx_train = s->n_ctx_train;
    }
    if (max_chunk != NULL) {
        *max_chunk = s->max_chunk;
    }
    if (kv_bytes != NULL) {
        *kv_bytes = (uint64_t)s->kv_bytes;
    }
    if (arena_bytes != NULL) {
        *arena_bytes = (uint64_t)s->step_mem_size;
    }
    if (rope_type != NULL) {
        *rope_type = s->rope_type;
    }
    return 0;
}

int32_t zoe_stream_tokenize(zoe_stream *s, const char *text, int32_t text_len,
                            int32_t add_special, int32_t parse_special,
                            int32_t *out, int32_t out_cap) {
    if (s == NULL || s->vocab == NULL || text == NULL || text_len < 0) {
        return -1;
    }
    int32_t needed = llama_tokenize(s->vocab, text, text_len, NULL, 0,
                                    add_special != 0, parse_special != 0);
    if (needed < 0) {
        needed = -needed;
    }
    if (out == NULL || out_cap < needed) {
        return -needed;
    }
    int32_t n = llama_tokenize(s->vocab, text, text_len, out, out_cap,
                               add_special != 0, parse_special != 0);
    if (n < 0) {
        return -1;
    }
    return n;
}

int32_t zoe_stream_token_piece(zoe_stream *s, int32_t token, char *out,
                               int32_t out_cap) {
    if (s == NULL || s->vocab == NULL || out == NULL || out_cap <= 0) {
        return -1;
    }
    return llama_token_to_piece(s->vocab, token, out, out_cap, 0, false);
}

int32_t zoe_stream_is_eog(zoe_stream *s, int32_t token) {
    if (s == NULL || s->vocab == NULL) {
        return 0;
    }
    return llama_vocab_is_eog(s->vocab, token) ? 1 : 0;
}

int32_t zoe_stream_format_chat(zoe_stream *s, const char **roles,
                               const char **contents, int32_t n_msg, char *out,
                               int32_t out_len, char *err, int32_t err_len) {
    if (s == NULL || s->model == NULL || roles == NULL || contents == NULL ||
        n_msg <= 0 || out == NULL || out_len <= 0) {
        return zoe_stream_fail(s, err, err_len,
                               "invalid chat formatting arguments");
    }
    struct llama_chat_message *msgs =
        (struct llama_chat_message *)calloc((size_t)n_msg, sizeof(*msgs));
    if (msgs == NULL) {
        return zoe_stream_fail(s, err, err_len,
                               "out of memory allocating chat messages");
    }
    for (int32_t i = 0; i < n_msg; i++) {
        msgs[i].role = roles[i];
        msgs[i].content = contents[i];
    }
    const char *tmpl = llama_model_chat_template(s->model, NULL);
    int32_t n = -1;
    if (tmpl != NULL) {
        n = llama_chat_apply_template(tmpl, msgs, (size_t)n_msg, true, out,
                                      out_len);
    }
    free(msgs);
    if (tmpl == NULL || n < 0) {
        // Same ChatML fallback used by the reference shim when the GGUF has no
        // embedded template.
        int32_t used = 0;
        for (int32_t i = 0; i < n_msg; i++) {
            int32_t wrote = snprintf(out + used, (size_t)(out_len - used),
                                     "<|im_start|>%s\n%s<|im_end|>\n",
                                     roles[i], contents[i]);
            if (wrote < 0 || wrote >= out_len - used) {
                return zoe_stream_fail(s, err, err_len,
                                       "chat template output buffer too small");
            }
            used += wrote;
        }
        if (used + 13 >= out_len) {
            return zoe_stream_fail(s, err, err_len,
                                   "chat template output buffer too small");
        }
        memcpy(out + used, "<|im_start|>assistant\n", 22);
        used += 22;
        out[used] = '\0';
        n = used;
    }
    return n;
}

static int32_t zoe_stream_begin_step(zoe_stream *s, char *err, int32_t err_len) {
    if (s == NULL) {
        return zoe_stream_fail(NULL, err, err_len, "null stream handle");
    }
    if (s->step_ctx == NULL || s->meta_ctx == NULL) {
        return zoe_stream_fail(s, err, err_len, "stream contexts are not initialized");
    }
    ggml_reset(s->step_ctx);
    ggml_reset(s->meta_ctx);
    return 0;
}

static int32_t zoe_stream_compute(zoe_stream *s, struct ggml_cgraph *graph,
                                  char *err, int32_t err_len) {
    const enum ggml_status status =
        ggml_graph_compute_with_ctx(s->step_ctx, graph, s->n_threads);
    if (status != GGML_STATUS_SUCCESS) {
        char message[128];
        snprintf(message, sizeof(message), "ggml graph compute failed with status %d",
                 (int)status);
        return zoe_stream_fail(s, err, err_len, message);
    }
    return 0;
}

int32_t zoe_stream_embed(zoe_stream *s, const void *rows, uint64_t rows_len,
                         int32_t embd_type, int32_t n_tokens, char *err,
                         int32_t err_len) {
    if (zoe_stream_begin_step(s, err, err_len) != 0) {
        return -1;
    }
    if (rows == NULL || n_tokens <= 0 || n_tokens > s->max_chunk) {
        return zoe_stream_fail(s, err, err_len, "invalid embedding arguments");
    }
    if (embd_type < 0 || embd_type >= (int32_t)GGML_TYPE_COUNT) {
        return zoe_stream_fail(s, err, err_len, "invalid embedding type");
    }
    const size_t row_size = ggml_row_size((enum ggml_type)embd_type, s->n_embd);
    if (row_size == 0 || (uint64_t)row_size * (uint64_t)n_tokens != rows_len) {
        return zoe_stream_fail(s, err, err_len,
                               "embedding row bytes do not match tensor shape");
    }

    const int64_t ne[2] = {s->n_embd, n_tokens};
    struct ggml_tensor *table =
        ggml_new_tensor(s->meta_ctx, (enum ggml_type)embd_type, 2, ne);
    if (table == NULL) {
        return zoe_stream_fail(s, err, err_len, "embedding tensor creation failed");
    }
    table->data = (void *)rows;

    struct ggml_tensor *ids =
        ggml_new_tensor_1d(s->step_ctx, GGML_TYPE_I32, n_tokens);
    if (ids == NULL) {
        return zoe_stream_fail(s, err, err_len, "token id tensor creation failed");
    }
    int32_t *ids_data = (int32_t *)ids->data;
    for (int32_t i = 0; i < n_tokens; i++) {
        ids_data[i] = i;
    }

    struct ggml_tensor *embd = ggml_get_rows(s->step_ctx, table, ids);
    if (embd == NULL) {
        return zoe_stream_fail(s, err, err_len, "ggml_get_rows failed");
    }
    struct ggml_cgraph *graph = ggml_new_graph(s->step_ctx);
    if (graph == NULL) {
        return zoe_stream_fail(s, err, err_len, "graph creation failed");
    }
    ggml_build_forward_expand(graph, embd);
    if (zoe_stream_compute(s, graph, err, err_len) != 0) {
        return -1;
    }
    const size_t bytes = (size_t)s->n_embd * (size_t)n_tokens * sizeof(float);
    memcpy(s->hidden, embd->data, bytes);
    return 0;
}

int32_t zoe_stream_layer(zoe_stream *s, int32_t layer_index,
                         const zoe_stream_tensor *tensors, int32_t n_tensors,
                         const void *group_data, uint64_t group_len,
                         int32_t n_tokens, int32_t pos0, char *err,
                         int32_t err_len) {
    if (zoe_stream_begin_step(s, err, err_len) != 0) {
        return -1;
    }
    if (tensors == NULL || n_tensors <= 0 || group_data == NULL) {
        return zoe_stream_fail(s, err, err_len, "invalid layer arguments");
    }
    if (layer_index < 0 || layer_index >= s->n_layer) {
        return zoe_stream_fail(s, err, err_len, "layer index out of range");
    }
    if (n_tokens <= 0 || n_tokens > s->max_chunk || pos0 < 0 ||
        pos0 > s->n_ctx - n_tokens) {
        return zoe_stream_fail(s, err, err_len,
                               "layer token range exceeds the context window");
    }

    struct ggml_tensor *slots[ZOE_ROLE_COUNT] = {0};
    const uint8_t *base = (const uint8_t *)group_data;
    for (int32_t i = 0; i < n_tensors; i++) {
        const zoe_stream_tensor *d = &tensors[i];
        if (d->role <= ZOE_ROLE_UNKNOWN || d->role >= ZOE_ROLE_COUNT) {
            return zoe_stream_fail(s, err, err_len,
                                   "tensor has an unknown execution role");
        }
        if (slots[d->role] != NULL) {
            return zoe_stream_fail(s, err, err_len,
                                   "duplicate tensor role in layer group");
        }
        struct ggml_tensor *t = zoe_stream_bind_tensor(
            s->meta_ctx, d, base, (size_t)group_len, err, err_len);
        if (t == NULL) {
            return -1;
        }
        if (zoe_stream_check_shape(t, d->role, s->n_embd, s->n_ff, s->n_head,
                                   s->n_head_kv, s->head_dim, s->n_vocab,
                                   err, err_len) != 0) {
            return -1;
        }
        slots[d->role] = t;
    }

    struct ggml_tensor *attn_norm = slots[ZOE_ROLE_ATTN_NORM];
    struct ggml_tensor *wq = slots[ZOE_ROLE_Q];
    struct ggml_tensor *wk = slots[ZOE_ROLE_K];
    struct ggml_tensor *wv = slots[ZOE_ROLE_V];
    struct ggml_tensor *wo = slots[ZOE_ROLE_O];
    struct ggml_tensor *ffn_norm = slots[ZOE_ROLE_FFN_NORM];
    struct ggml_tensor *wgate = slots[ZOE_ROLE_GATE];
    struct ggml_tensor *wup = slots[ZOE_ROLE_UP];
    struct ggml_tensor *wdown = slots[ZOE_ROLE_DOWN];
    if (attn_norm == NULL || wq == NULL || wk == NULL || wv == NULL ||
        wo == NULL || ffn_norm == NULL || wgate == NULL || wup == NULL ||
        wdown == NULL) {
        return zoe_stream_fail(s, err, err_len,
                               "layer group is missing a required tensor");
    }

    struct ggml_context *ctx = s->step_ctx;
    const size_t layer_offset = (size_t)layer_index * s->kv_layer_bytes;
    const int64_t kv_len = (int64_t)pos0 + n_tokens;
    const float scale = 1.0f / sqrtf((float)s->head_dim);

    struct ggml_tensor *positions =
        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    if (positions == NULL) {
        return zoe_stream_fail(s, err, err_len, "position tensor creation failed");
    }
    int32_t *pos_data = (int32_t *)positions->data;
    for (int32_t i = 0; i < n_tokens; i++) {
        pos_data[i] = pos0 + i;
    }

    // ------------------------------------------------------------------
    // Pass 1: attention projections and RoPE.
    //
    // The KV cache is updated from host memory between the two graphs: the
    // attention graph then reads a cache that is guaranteed to contain the
    // current tokens, with no dependency ambiguity between a cache store and
    // a cache read inside one graph.
    // ------------------------------------------------------------------
    struct ggml_tensor *inp =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s->n_embd, n_tokens);
    if (inp == NULL) {
        return zoe_stream_fail(s, err, err_len, "hidden input creation failed");
    }
    inp->data = s->hidden;

    struct ggml_tensor *cur =
        ggml_mul(ctx, ggml_rms_norm(ctx, inp, s->rms_eps), attn_norm);

    struct ggml_tensor *q = ggml_mul_mat(ctx, wq, cur);
    struct ggml_tensor *k = ggml_mul_mat(ctx, wk, cur);
    struct ggml_tensor *v = ggml_mul_mat(ctx, wv, cur);
    if (slots[ZOE_ROLE_Q_BIAS] != NULL) {
        q = ggml_add(ctx, q, slots[ZOE_ROLE_Q_BIAS]);
    }
    if (slots[ZOE_ROLE_K_BIAS] != NULL) {
        k = ggml_add(ctx, k, slots[ZOE_ROLE_K_BIAS]);
    }
    if (slots[ZOE_ROLE_V_BIAS] != NULL) {
        v = ggml_add(ctx, v, slots[ZOE_ROLE_V_BIAS]);
    }

    // [head_dim, n_head, n_tokens], contiguous: the layout of the ZOE caches.
    struct ggml_tensor *q3 = ggml_reshape_3d(ctx, q, s->head_dim, s->n_head, n_tokens);
    struct ggml_tensor *k3 = ggml_reshape_3d(ctx, k, s->head_dim, s->n_head_kv, n_tokens);
    struct ggml_tensor *v3 = ggml_reshape_3d(ctx, v, s->head_dim, s->n_head_kv, n_tokens);
    if (q3 == NULL || k3 == NULL || v3 == NULL) {
        return zoe_stream_fail(s, err, err_len, "attention projection reshape failed");
    }

    q3 = ggml_rope_ext(ctx, q3, positions, NULL, s->head_dim, s->rope_type,
                       s->n_ctx_train, s->rope_theta, 1.0f, 0.0f, 1.0f, 32.0f,
                       1.0f);
    k3 = ggml_rope_ext(ctx, k3, positions, NULL, s->head_dim, s->rope_type,
                       s->n_ctx_train, s->rope_theta, 1.0f, 0.0f, 1.0f, 32.0f,
                       1.0f);

    struct ggml_cgraph *proj_graph = ggml_new_graph(ctx);
    if (proj_graph == NULL) {
        return zoe_stream_fail(s, err, err_len, "projection graph creation failed");
    }
    ggml_build_forward_expand(proj_graph, q3);
    ggml_build_forward_expand(proj_graph, k3);
    ggml_build_forward_expand(proj_graph, v3);
    if (zoe_stream_compute(s, proj_graph, err, err_len) != 0) {
        return -1;
    }

    const size_t q_bytes = (size_t)s->n_embd * (size_t)n_tokens * sizeof(float);
    const size_t kv_step_bytes =
        (size_t)s->n_embd_kv * (size_t)n_tokens * sizeof(float);
    memcpy(s->q_buf, q3->data, q_bytes);

    // K cache is token-major: one contiguous row of n_embd_kv floats per
    // token, which is exactly the order produced by reshape_3d above.
    memcpy((uint8_t *)s->kv_k + layer_offset +
               (size_t)pos0 * (size_t)s->n_embd_kv * sizeof(float),
           k3->data, kv_step_bytes);

    // V cache is position-minor per head element so that the attention
    // product can reduce over positions with a unit stride.
    {
        const float *v_src = (const float *)v3->data;
        float *v_dst = (float *)((uint8_t *)s->kv_v + layer_offset);
        for (int32_t h = 0; h < s->n_head_kv; h++) {
            for (int32_t d = 0; d < s->head_dim; d++) {
                const float *src = v_src + (size_t)h * (size_t)s->head_dim + (size_t)d;
                float *dst = v_dst +
                             ((size_t)h * (size_t)s->head_dim + (size_t)d) *
                                 (size_t)s->n_ctx +
                             (size_t)pos0;
                for (int32_t t = 0; t < n_tokens; t++) {
                    dst[t] = src[(size_t)t * (size_t)s->n_embd_kv];
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Pass 2: attention over the updated cache, output projection and MLP.
    // The step arena is reused; weight descriptors stay in the metadata
    // context and are bound to the same caller-owned group buffer.
    // ------------------------------------------------------------------
    ggml_reset(ctx);

    struct ggml_tensor *hidden_in =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s->n_embd, n_tokens);
    struct ggml_tensor *q_src = ggml_new_tensor_1d(
        ctx, GGML_TYPE_F32, (int64_t)s->n_embd * (int64_t)n_tokens);
    struct ggml_tensor *k_base = ggml_new_tensor_1d(
        ctx, GGML_TYPE_F32, (int64_t)s->n_embd_kv * (int64_t)s->n_ctx);
    struct ggml_tensor *v_base = ggml_new_tensor_1d(
        ctx, GGML_TYPE_F32, (int64_t)s->n_embd_kv * (int64_t)s->n_ctx);
    if (hidden_in == NULL || q_src == NULL || k_base == NULL || v_base == NULL) {
        return zoe_stream_fail(s, err, err_len, "attention input creation failed");
    }
    hidden_in->data = s->hidden;
    q_src->data = s->q_buf;
    k_base->data = (uint8_t *)s->kv_k + layer_offset;
    v_base->data = (uint8_t *)s->kv_v + layer_offset;

    struct ggml_tensor *q_attn = ggml_view_3d(
        ctx, q_src, s->head_dim, n_tokens, s->n_head,
        (size_t)s->n_embd * sizeof(float), (size_t)s->head_dim * sizeof(float),
        0);
    struct ggml_tensor *k_view = ggml_view_3d(
        ctx, k_base, s->head_dim, kv_len, s->n_head_kv,
        (size_t)s->n_embd_kv * sizeof(float), (size_t)s->head_dim * sizeof(float),
        0);
    struct ggml_tensor *v_view = ggml_view_3d(
        ctx, v_base, kv_len, s->head_dim, s->n_head_kv,
        (size_t)s->n_ctx * sizeof(float),
        (size_t)s->head_dim * (size_t)s->n_ctx * sizeof(float), 0);
    if (q_attn == NULL || k_view == NULL || v_view == NULL) {
        return zoe_stream_fail(s, err, err_len, "attention view creation failed");
    }

    struct ggml_tensor *kq = ggml_mul_mat(ctx, k_view, q_attn);
    if (kq == NULL) {
        return zoe_stream_fail(s, err, err_len, "attention score creation failed");
    }
    struct ggml_tensor *mask =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_len, n_tokens);
    if (mask == NULL) {
        return zoe_stream_fail(s, err, err_len, "attention mask creation failed");
    }
    {
        float *mask_data = (float *)mask->data;
        for (int32_t t = 0; t < n_tokens; t++) {
            for (int64_t j = 0; j < kv_len; j++) {
                mask_data[t * kv_len + j] =
                    (j <= (int64_t)pos0 + t) ? 0.0f : -INFINITY;
            }
        }
    }
    kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
    struct ggml_tensor *kqv = ggml_mul_mat(ctx, v_view, kq);
    kqv = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), s->n_embd,
                       n_tokens);

    struct ggml_tensor *attn_out = ggml_mul_mat(ctx, wo, kqv);
    struct ggml_tensor *ffn_inp = ggml_add(ctx, attn_out, hidden_in);

    struct ggml_tensor *norm =
        ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, s->rms_eps), ffn_norm);
    struct ggml_tensor *gate = ggml_mul_mat(ctx, wgate, norm);
    struct ggml_tensor *up = ggml_mul_mat(ctx, wup, norm);
    struct ggml_tensor *act = ggml_mul(ctx, ggml_silu(ctx, gate), up);
    struct ggml_tensor *down = ggml_mul_mat(ctx, wdown, act);
    struct ggml_tensor *out = ggml_add(ctx, down, ffn_inp);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    if (graph == NULL) {
        return zoe_stream_fail(s, err, err_len, "graph creation failed");
    }
    ggml_build_forward_expand(graph, out);
    if (zoe_stream_compute(s, graph, err, err_len) != 0) {
        return -1;
    }

    memcpy(s->hidden, out->data, q_bytes);
    return 0;
}

int32_t zoe_stream_head(zoe_stream *s, const zoe_stream_tensor *tensors,
                        int32_t n_tensors, const void *group_data,
                        uint64_t group_len, int32_t n_tokens, float *logits,
                        int32_t logits_cap, char *err, int32_t err_len) {
    if (zoe_stream_begin_step(s, err, err_len) != 0) {
        return -1;
    }
    if (tensors == NULL || n_tensors <= 0 || group_data == NULL ||
        logits == NULL || logits_cap < s->n_vocab) {
        return zoe_stream_fail(s, err, err_len, "invalid head arguments");
    }
    if (n_tokens <= 0 || n_tokens > s->max_chunk) {
        return zoe_stream_fail(s, err, err_len, "invalid head token count");
    }

    struct ggml_tensor *slots[ZOE_ROLE_COUNT] = {0};
    const uint8_t *base = (const uint8_t *)group_data;
    for (int32_t i = 0; i < n_tensors; i++) {
        const zoe_stream_tensor *d = &tensors[i];
        if (d->role <= ZOE_ROLE_UNKNOWN || d->role >= ZOE_ROLE_COUNT) {
            return zoe_stream_fail(s, err, err_len,
                                   "head tensor has an unknown role");
        }
        if (slots[d->role] != NULL) {
            return zoe_stream_fail(s, err, err_len,
                                   "duplicate tensor role in head group");
        }
        struct ggml_tensor *t = zoe_stream_bind_tensor(
            s->meta_ctx, d, base, (size_t)group_len, err, err_len);
        if (t == NULL) {
            return -1;
        }
        if (zoe_stream_check_shape(t, d->role, s->n_embd, s->n_ff, s->n_head,
                                   s->n_head_kv, s->head_dim, s->n_vocab,
                                   err, err_len) != 0) {
            return -1;
        }
        slots[d->role] = t;
    }
    struct ggml_tensor *final_norm = slots[ZOE_ROLE_FINAL_NORM];
    struct ggml_tensor *output = slots[ZOE_ROLE_OUTPUT];
    if (final_norm == NULL || output == NULL) {
        return zoe_stream_fail(s, err, err_len,
                               "head group is missing norm or output weight");
    }

    struct ggml_context *ctx = s->step_ctx;
    struct ggml_tensor *last = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s->n_embd, 1);
    if (last == NULL) {
        return zoe_stream_fail(s, err, err_len, "head input creation failed");
    }
    last->data = s->hidden + (size_t)(n_tokens - 1) * (size_t)s->n_embd;

    struct ggml_tensor *cur =
        ggml_mul(ctx, ggml_rms_norm(ctx, last, s->rms_eps), final_norm);
    struct ggml_tensor *logits_tensor = ggml_mul_mat(ctx, output, cur);
    if (slots[ZOE_ROLE_OUTPUT_BIAS] != NULL) {
        logits_tensor = ggml_add(ctx, logits_tensor, slots[ZOE_ROLE_OUTPUT_BIAS]);
    }

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    if (graph == NULL) {
        return zoe_stream_fail(s, err, err_len, "graph creation failed");
    }
    ggml_build_forward_expand(graph, logits_tensor);
    if (zoe_stream_compute(s, graph, err, err_len) != 0) {
        return -1;
    }
    memcpy(logits, logits_tensor->data,
           (size_t)s->n_vocab * sizeof(float));
    return 0;
}
