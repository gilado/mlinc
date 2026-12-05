/* Copyright (c) 2026 Gilad Odinak */
/* Bidirectional transformer encoder data structure and functions */
#ifndef ENCODER_H
#define ENCODER_H
#include "arraytypes.h"
#include "lmemb.h"
#include "layer.h"

/* A stack of bidirectional transformer layers followed by masked mean pooling.
 *
 *   token ids [B][T] -> LMEMB [BT][E] -> TRANSFORMER x N [BT][E]
 *                    -> masked mean pooling [B][E]
 *
 * The encoder has no task-specific output head or loss function. Independent
 * instances may encode questions, contexts, or question-context pairs.
 * RoPE within MHA provides positional information.
 */
typedef struct encoder_s {
    int V;              /* Vocabulary size                      */
    int E;              /* Embedding and model dimension        */
    int T;              /* Sequence length                      */
    int B;              /* Batch size                           */
    int N;              /* Number of transformer layers         */
    int H;              /* Number of attention heads            */
    int Dff;            /* FFN hidden dimension                 */
    int BT;             /* B * T                                */
    int padinx;         /* Pad token index, -1 if not used      */
    int training;       /* 1 if training, 0 if inference        */
    char optimizer;     /* (l)inear or (a)damw                  */

    LMEMB* emb;         /* Token embedding layer                */
    LAYER* tr;          /* N transformer LAYERs                 */
    fArr2D* acts;       /* N+1 activation buffers [BT][E]       */
    fArr2D h;           /* Pooled output [B][E]                 */
    fArr2D dcur;        /* Gradient scratch [BT][E]             */
    fArr2D dnext;       /* Gradient scratch [BT][E]             */
    iVec ids;           /* Current token indices [BT], host     */
    iVec pad_mask;      /* 1 real / 0 pad [BT], host            */
    iVec nn_pad_mask;   /* Backend-resident padding mask [BT]   */
} ENCODER;

#ifdef __cplusplus
extern "C" {
#endif

/* Allocates an ENCODER and records its structural parameters.
 *
 * Parameters:
 *   heads     - Number of attention heads H
 *   steps     - Sequence length T
 *   model_dim - Embedding and model dimension E
 *   ffn_dim   - FFN hidden dimension Dff (typically 4 * model_dim)
 *   layers    - Number of bidirectional transformer layers N
 *   padinx    - Pad token index, -1 if not used
 *
 * Returns:
 *   Pointer to an ENCODER. Call encoder_init() before use.
 *
 * Note: model_dim must be a multiple of heads, and model_dim / heads
 *       must be even because RoPE rotates pairs of vector elements.
 */
ENCODER* encoder_create(int heads, int steps, int model_dim,
                        int ffn_dim, int layers, int padinx);

/* Initializes an encoder created by encoder_create().
 *
 * Parameters:
 *   l            - Pointer to the ENCODER
 *   vocab_size   - Number of vocabulary tokens V
 *   batch_size   - Number of sequences processed simultaneously B
 *   training     - Non-zero to allocate backward/optimizer buffers
 *   dropout_rate - Fraction of sub-layer outputs to zero (0 = no dropout)
 *   optimizer    - (l)inear or (a)damw for transformer layers
 *
 * Notes:
 *   - Call once. Batch and sequence sizes remain fixed thereafter.
 *   - In inference mode the caller must load trained weights before use
 *     (LMEMB does not initialize embedding weights in inference mode).
 *   - Embeddings own their weights and use the existing sparse SGD update.
 */
void encoder_init(ENCODER* l, int vocab_size, int batch_size,
                  int training, float dropout_rate, char optimizer);

/* Frees the memory allocated by encoder_create() / encoder_init(). */
void encoder_free(ENCODER* l);

/* Performs the encoder's forward pass.
 *
 * Parameters:
 *   l        - Pointer to the initialized ENCODER
 *   training - Non-zero to enable training-time dropout
 *
 * Returns:
 *   Pointer to the pooled output h[B][E], in backend memory.
 *
 * Notes:
 *   - Each sequence is padded on the right. An all-padding sequence
 *     produces a zero vector and must not contribute to a task loss.
 *   - All non-padding tokens, including special tokens, are pooled.
 *   - The returned array is owned by the encoder and is overwritten by
 *     the next forward pass. No L2 normalization is applied.
 */
fArr2D encoder_forward(ENCODER* l, int training);

/* Performs the encoder's backward pass.
 *
 * Parameters:
 *   l  - Pointer to the ENCODER, after a training forward pass
 *   dy - Gradient of the loss w.r.t. h [B][E], in backend memory
 *
 * Reverses pooling, the transformer stack, and token embedding. Gradients
 * are overwritten, not accumulated across batches. The task-specific loss
 * determines their scaling. The input gradient dy is not modified.
 */
void encoder_backward(ENCODER* l, const fArr2D dy);

/* Updates encoder weights after encoder_backward().
 *
 * Parameters:
 *   l             - Pointer to the ENCODER
 *   learning_rate - Learning rate
 *   weight_decay  - Weight decay for transformer layers
 *   update_cnt    - Optimizer update step (starts at 1)
 *
 * Embeddings use sparse SGD without weight decay, as in lm_update().
 */
void encoder_update(ENCODER* l, float learning_rate, float weight_decay,
                    int update_cnt);

#ifdef __cplusplus
}
#endif

#endif
