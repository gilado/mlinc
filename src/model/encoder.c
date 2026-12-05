/* Copyright (c) 2026 Gilad Odinak */
/* Bidirectional transformer encoder implementation */
#include <stdio.h>
#include <stdlib.h>
#include "mem.h"
#include "float.h"
#include "lmemb.h"
#include "transformer.h"
#include "layer.h"
#include "encoder.h"
#include "pooling.h"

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
                        int ffn_dim, int layers, int padinx)
{
    ENCODER* l = allocmem(1,1,ENCODER);
    l->H = heads;
    l->T = steps;
    l->E = model_dim;
    l->Dff = ffn_dim;
    l->N = layers;
    l->padinx = padinx;
    return l;
}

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
                  int training, float dropout_rate, char optimizer)
{
    int BT = batch_size * l->T;
    l->V = vocab_size;
    l->B = batch_size;
    l->BT = BT;
    l->training = training ? 1 : 0;
    l->optimizer = optimizer;

    /* Embedding: owns its weights (untied). */
    l->emb = lmemb_create(l->E,l->T,l->padinx);
    lmemb_init(l->emb,l->V,l->B,l->training,0);

    /* Shared padding mask; its address is fixed for the life of the stack. */
    l->ids = allocmem(l->BT,1,int);
    l->pad_mask = allocmem(l->BT,1,int);
    l->nn_pad_mask = (iVec) nnallocmem(l->BT,1,int);

    /* Each transformer uses unrestricted, bidirectional self-attention. */
    l->tr = allocmem(l->N,1,LAYER);
    for (int i = 0; i < l->N; i++) {
        TRANSFORMER* t = transformer_create(l->H,l->T,l->E,l->Dff,-1);
        transformer_init(t,l->B,l->training,dropout_rate);
        transformer_set_pad_mask(t,l->nn_pad_mask);
        l->tr[i].type = 't';
        l->tr[i].transformer = t;
        if (l->training)
            layer_alloc_opt_state(&l->tr[i],optimizer);
    }

    l->acts = allocmem(l->N + 1,1,fArr2D);
    for (int i = 0; i <= l->N; i++)
        l->acts[i] = nnallocmem(l->BT,l->E,float);
    l->h = nnallocmem(l->B,l->E,float);

    if (!l->training) return;
    l->dcur = nnallocmem(l->BT,l->E,float);
    l->dnext = nnallocmem(l->BT,l->E,float);
}

/* Releases all memory owned by the ENCODER. */
void encoder_free(ENCODER* l)
{
    if (l == NULL) return;
    if (l->emb != NULL)
        lmemb_free(l->emb);
    if (l->tr != NULL) {
        for (int i = 0; i < l->N; i++) {
            transformer_free(l->tr[i].transformer);
            layer_free_opt_state(&l->tr[i]);
        }
        freemem(l->tr);
    }
    if (l->acts != NULL) {
        for (int i = 0; i <= l->N; i++)
            nnfreemem(l->acts[i]);
        freemem(l->acts);
    }
    nnfreemem(l->h);
    nnfreemem(l->dcur);
    nnfreemem(l->dnext);
    freemem(l->ids);
    freemem(l->pad_mask);
    nnfreemem(l->nn_pad_mask);
    freemem(l);
}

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
fArr2D encoder_forward(ENCODER* l, int training)
{
    for (int b = 0; b < l->B; b++) {
        int padded = 0;
        for (int t = 0; t < l->T; t++) {
            int r = b * l->T + t;
            int id = l->ids[r];
            int real = (id != l->padinx);
            if (id < 0 || id >= l->V || (padded && real)) {
                fprintf(stderr,"encoder_forward: invalid token or padding at %d\n",r);
                exit(-1);
            }
            l->pad_mask[r] = real;
            if (!real)
                padded = 1;
        }
    }
    nnmemcpy(l->nn_pad_mask,l->pad_mask,l->BT * sizeof(int));

    fArr2D h = lmemb_forward(l->emb,l->ids,0);
    nnfltcpy(l->acts[0],h,l->BT * l->E);
    for (int i = 0; i < l->N; i++) {
        TRANSFORMER* t = l->tr[i].transformer;
        transformer_forward(t,l->acts[i],training,l->acts[i + 1],i);
    }

    /* One vector per sequence: mean of the non-padding token vectors */
    masked_mean_pool(l->acts[l->N],l->nn_pad_mask,l->h,l->B,l->T,l->E);
    return l->h;
}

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
void encoder_backward(ENCODER* l, const fArr2D dy)
{
    fArr2D dcur = l->dcur;
    fArr2D dnext = l->dnext;
    d_masked_mean_pool(dy,l->nn_pad_mask,dcur,l->B,l->T,l->E);

    for (int i = l->N - 1; i >= 0; i--) {
        transformer_backward(l->tr[i].transformer,dcur,l->acts[i],dnext,i);
        fArr2D tmp = dcur;
        dcur = dnext;
        dnext = tmp;
    }
    lmemb_backward(l->emb,dcur,0);
}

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
                    int update_cnt)
{
    for (int i = 0; i < l->N; i++)
        layer_update(&l->tr[i],l->optimizer,learning_rate,weight_decay,update_cnt);
    lmemb_update(l->emb,learning_rate);
}
