// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ZX
//
// ZOE native llama.cpp bridge.
//
// This shim is intentionally small and C-only. It hides the large C++/C
// parameter structs and exposes an opaque handle plus flat functions that Rust
// can call without reproducing llama.cpp struct layouts.
//
// The shim does not fabricate output: every string returned to Rust comes from
// llama_token_to_piece() for a token produced by llama_sampler_sample().

#include "llama.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct zoe_llama {
    struct llama_model *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    int32_t n_ctx;
    int32_t n_threads;
    char error[512];
} zoe_llama;

static void zoe_set_error(char *dst, int32_t dst_len, const char *msg) {
    if (dst == NULL || dst_len <= 0) {
        return;
    }
    if (msg == NULL) {
        msg = "unknown native error";
    }
    snprintf(dst, (size_t)dst_len, "%s", msg);
}

void zoe_llama_backend_init(void) {
    llama_backend_init();
}

void zoe_llama_backend_free(void) {
    llama_backend_free();
}

// Returns a malloc'ed handle, or NULL on failure. `err` receives a message.
zoe_llama *zoe_llama_load(const char *path, int32_t n_ctx, int32_t n_threads,
                          char *err, int32_t err_len) {
    if (path == NULL || n_ctx <= 0 || n_threads <= 0) {
        zoe_set_error(err, err_len, "invalid load arguments");
        return NULL;
    }

    zoe_llama *h = (zoe_llama *)calloc(1, sizeof(zoe_llama));
    if (h == NULL) {
        zoe_set_error(err, err_len, "out of memory allocating native handle");
        return NULL;
    }
    h->n_ctx = n_ctx;
    h->n_threads = n_threads;

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.use_mmap = true;
    mparams.use_mlock = false;
    mparams.use_extra_bufts = false;

    h->model = llama_model_load_from_file(path, mparams);
    if (h->model == NULL) {
        zoe_set_error(err, err_len, "llama_model_load_from_file failed");
        free(h);
        return NULL;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)(n_ctx < 512 ? n_ctx : 512);
    cparams.n_ubatch = cparams.n_batch;
    cparams.n_seq_max = 1;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.offload_kqv = false;
    cparams.op_offload = false;
    cparams.no_perf = true;

    h->ctx = llama_init_from_model(h->model, cparams);
    if (h->ctx == NULL) {
        zoe_set_error(err, err_len, "llama_init_from_model failed");
        llama_model_free(h->model);
        free(h);
        return NULL;
    }

    h->vocab = llama_model_get_vocab(h->model);
    if (h->vocab == NULL) {
        zoe_set_error(err, err_len, "llama_model_get_vocab failed");
        llama_free(h->ctx);
        llama_model_free(h->model);
        free(h);
        return NULL;
    }

    return h;
}

void zoe_llama_free(zoe_llama *h) {
    if (h == NULL) {
        return;
    }
    if (h->ctx != NULL) {
        llama_free(h->ctx);
    }
    if (h->model != NULL) {
        llama_model_free(h->model);
    }
    free(h);
}

int32_t zoe_llama_info(zoe_llama *h, uint64_t *n_params, int32_t *n_ctx_train,
                       int32_t *n_embd, int32_t *n_layer, int32_t *n_head,
                       int32_t *n_head_kv, char *desc, int32_t desc_len,
                       char *arch, int32_t arch_len) {
    if (h == NULL || h->model == NULL) {
        return -1;
    }
    if (n_params != NULL) {
        *n_params = llama_model_n_params(h->model);
    }
    if (n_ctx_train != NULL) {
        *n_ctx_train = llama_model_n_ctx_train(h->model);
    }
    if (n_embd != NULL) {
        *n_embd = llama_model_n_embd(h->model);
    }
    if (n_layer != NULL) {
        *n_layer = llama_model_n_layer(h->model);
    }
    if (n_head != NULL) {
        *n_head = llama_model_n_head(h->model);
    }
    if (n_head_kv != NULL) {
        *n_head_kv = llama_model_n_head_kv(h->model);
    }
    if (desc != NULL && desc_len > 0) {
        llama_model_desc(h->model, desc, (size_t)desc_len);
    }
    if (arch != NULL && arch_len > 0) {
        int32_t n = llama_model_meta_val_str(h->model, "general.architecture", arch,
                                            (size_t)arch_len);
        if (n < 0) {
            arch[0] = '\0';
        }
    }
    return 0;
}

int32_t zoe_llama_n_ctx(zoe_llama *h) {
    return h == NULL ? 0 : h->n_ctx;
}

// Report the bytes llama.cpp actually allocated for the mapped model and for
// the context state (KV cache + recurrent state). These are native values, not
// estimates derived from the GGUF metadata.
int32_t zoe_llama_sizes(zoe_llama *h, uint64_t *model_size, uint64_t *state_size) {
    if (h == NULL || h->model == NULL || h->ctx == NULL) {
        return -1;
    }
    if (model_size != NULL) {
        *model_size = llama_model_size(h->model);
    }
    if (state_size != NULL) {
        *state_size = (uint64_t)llama_state_get_size(h->ctx);
    }
    return 0;
}

// Format a multi-message chat prompt using the model template.
// `roles` and `contents` are arrays of `n_msg` NUL-terminated strings.
// Returns the number of bytes written (excluding the NUL), or a negative value.
int32_t zoe_llama_format_chat_multi(zoe_llama *h, const char **roles,
                                    const char **contents, int32_t n_msg,
                                    char *out, int32_t out_len, char *err,
                                    int32_t err_len) {
    if (h == NULL || h->model == NULL || roles == NULL || contents == NULL ||
        n_msg <= 0 || out == NULL || out_len <= 0) {
        zoe_set_error(err, err_len, "invalid chat formatting arguments");
        return -1;
    }

    struct llama_chat_message *msgs =
        (struct llama_chat_message *)calloc((size_t)n_msg, sizeof(struct llama_chat_message));
    if (msgs == NULL) {
        zoe_set_error(err, err_len, "out of memory formatting chat prompt");
        return -1;
    }
    for (int32_t i = 0; i < n_msg; i++) {
        msgs[i].role = roles[i];
        msgs[i].content = contents[i];
    }

    const char *tmpl = llama_model_chat_template(h->model, NULL);
    int32_t n = 0;
    if (tmpl != NULL) {
        n = llama_chat_apply_template(tmpl, msgs, (size_t)n_msg, true, out, out_len);
    }
    free(msgs);

    if (tmpl == NULL || n < 0) {
        // ChatML fallback used by Qwen2/Qwen2.5 when no template is embedded.
        int32_t used = 0;
        for (int32_t i = 0; i < n_msg; i++) {
            int32_t wrote = snprintf(out + used, (size_t)(out_len - used),
                                     "<|im_start|>%s\n%s<|im_end|>\n", roles[i],
                                     contents[i]);
            if (wrote < 0 || wrote >= out_len - used) {
                zoe_set_error(err, err_len, "chat prompt does not fit in output buffer");
                return -1;
            }
            used += wrote;
        }
        int32_t wrote = snprintf(out + used, (size_t)(out_len - used),
                                 "<|im_start|>assistant\n");
        if (wrote < 0 || wrote >= out_len - used) {
            zoe_set_error(err, err_len, "chat prompt does not fit in output buffer");
            return -1;
        }
        used += wrote;
        n = used;
    }
    return n;
}

// Tokenize `text` into a malloc'ed array. Returns token count, or -1.
static int32_t zoe_tokenize(const struct llama_vocab *vocab, const char *text,
                            llama_token **out_tokens) {
    int32_t n = llama_tokenize(vocab, text, (int32_t)strlen(text), NULL, 0, true, true);
    if (n < 0) {
        n = -n;
    }
    if (n == 0) {
        *out_tokens = NULL;
        return 0;
    }
    llama_token *tokens = (llama_token *)malloc((size_t)n * sizeof(llama_token));
    if (tokens == NULL) {
        return -1;
    }
    int32_t n2 = llama_tokenize(vocab, text, (int32_t)strlen(text), tokens, n, true, true);
    if (n2 < 0) {
        free(tokens);
        return -1;
    }
    *out_tokens = tokens;
    return n2;
}

// Generate a completion. The output is always produced by the native sampler.
// Returns 0 on success, 1 when the output buffer filled, negative on failure.
//
// `cancel` may be NULL. When non-NULL, generation stops cooperatively as soon
// as the pointed-to value becomes non-zero. The caller owns the flag; this
// function only reads it.
static int32_t zoe_llama_generate_internal(zoe_llama *h, const char *prompt, int32_t max_tokens,
                                           float temperature, int32_t top_k, float top_p,
                                           uint32_t seed, const int32_t *cancel, char *out,
                                           int32_t out_len, int32_t *out_written,
                                           int32_t *prompt_tokens, int32_t *generated_tokens,
                                           char *err, int32_t err_len) {
    if (h == NULL || h->ctx == NULL || h->vocab == NULL || prompt == NULL ||
        out == NULL || out_len <= 0 || max_tokens < 0) {
        zoe_set_error(err, err_len, "invalid generation arguments");
        return -1;
    }
    if (out_written != NULL) {
        *out_written = 0;
    }
    if (prompt_tokens != NULL) {
        *prompt_tokens = 0;
    }
    if (generated_tokens != NULL) {
        *generated_tokens = 0;
    }

    // Each request is an independent conversation. Reset the sequence metadata
    // so llama.cpp assigns positions starting at 0 instead of appending to the
    // previous request's context. The data buffers do not need clearing: cells
    // that are not part of the new sequence are never attended to, and every
    // cell used by the new sequence is overwritten before it is read.
    llama_memory_t memory = llama_get_memory(h->ctx);
    if (memory == NULL) {
        zoe_set_error(err, err_len, "llama_get_memory returned NULL");
        return -9;
    }
    llama_memory_clear(memory, false);

    llama_token *tokens = NULL;
    int32_t n_prompt = zoe_tokenize(h->vocab, prompt, &tokens);
    if (n_prompt < 0) {
        zoe_set_error(err, err_len, "tokenization failed");
        return -2;
    }
    if (n_prompt == 0) {
        free(tokens);
        zoe_set_error(err, err_len, "prompt produced zero tokens");
        return -3;
    }
    if (prompt_tokens != NULL) {
        *prompt_tokens = n_prompt;
    }

    if (n_prompt >= h->n_ctx) {
        free(tokens);
        zoe_set_error(err, err_len, "prompt exceeds context length");
        return -4;
    }

    int32_t budget = h->n_ctx - n_prompt;
    if (max_tokens > budget) {
        max_tokens = budget;
    }

    // Decode the prompt in n_batch-sized chunks.
    int32_t n_batch = (int32_t)llama_n_batch(h->ctx);
    if (n_batch <= 0) {
        n_batch = 512;
    }
    int32_t offset = 0;
    while (offset < n_prompt) {
        if (cancel != NULL && *cancel != 0) {
            free(tokens);
            zoe_set_error(err, err_len, "generation cancelled");
            return -10;
        }
        int32_t chunk = n_prompt - offset;
        if (chunk > n_batch) {
            chunk = n_batch;
        }
        struct llama_batch batch = llama_batch_get_one(tokens + offset, chunk);
        int32_t rc = llama_decode(h->ctx, batch);
        if (rc != 0) {
            free(tokens);
            zoe_set_error(err, err_len, "llama_decode failed while processing prompt");
            return -5;
        }
        offset += chunk;
    }
    free(tokens);

    struct llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    struct llama_sampler *smpl = llama_sampler_chain_init(sparams);
    if (smpl == NULL) {
        zoe_set_error(err, err_len, "llama_sampler_chain_init failed");
        return -6;
    }

    if (temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        if (top_k > 0) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        }
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    }

    int32_t written = 0;
    int32_t produced = 0;
    int32_t rc = 0;

    for (int32_t i = 0; i < max_tokens; i++) {
        if (cancel != NULL && *cancel != 0) {
            rc = -10;
            break;
        }

        llama_token id = llama_sampler_sample(smpl, h->ctx, -1);
        llama_sampler_accept(smpl, id);

        if (llama_vocab_is_eog(h->vocab, id)) {
            break;
        }

        char piece[256];
        int32_t n_piece = llama_token_to_piece(h->vocab, id, piece, (int32_t)sizeof(piece), 0, false);
        if (n_piece < 0) {
            rc = -7;
            break;
        }
        if (written + n_piece >= out_len) {
            // No room for the piece plus the terminating NUL.
            rc = 1; // output limit reached
            break;
        }
        memcpy(out + written, piece, (size_t)n_piece);
        written += n_piece;
        produced++;

        struct llama_batch next = llama_batch_get_one(&id, 1);
        if (llama_decode(h->ctx, next) != 0) {
            rc = -8;
            break;
        }
    }

    out[written] = '\0';
    if (out_written != NULL) {
        *out_written = written;
    }
    if (generated_tokens != NULL) {
        *generated_tokens = produced;
    }
    llama_sampler_free(smpl);

    if (rc < 0) {
        zoe_set_error(err, err_len,
                      rc == -10 ? "generation cancelled"
                                : "generation failed during sampling/decoding");
        return rc;
    }
    return rc; // 0 = EOG/max_tokens, 1 = output buffer limit
}

int32_t zoe_llama_generate(zoe_llama *h, const char *prompt, int32_t max_tokens,
                           float temperature, int32_t top_k, float top_p,
                           uint32_t seed, char *out, int32_t out_len,
                           int32_t *out_written, int32_t *prompt_tokens,
                           int32_t *generated_tokens, char *err, int32_t err_len) {
    return zoe_llama_generate_internal(h, prompt, max_tokens, temperature, top_k, top_p,
                                       seed, NULL, out, out_len, out_written, prompt_tokens,
                                       generated_tokens, err, err_len);
}

int32_t zoe_llama_generate_cancelable(zoe_llama *h, const char *prompt, int32_t max_tokens,
                                      float temperature, int32_t top_k, float top_p,
                                      uint32_t seed, const int32_t *cancel, char *out,
                                      int32_t out_len, int32_t *out_written,
                                      int32_t *prompt_tokens, int32_t *generated_tokens,
                                      char *err, int32_t err_len) {
    return zoe_llama_generate_internal(h, prompt, max_tokens, temperature, top_k, top_p,
                                       seed, cancel, out, out_len, out_written, prompt_tokens,
                                       generated_tokens, err, err_len);
}
