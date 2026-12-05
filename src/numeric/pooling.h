/* Copyright (c) 2026 Gilad Odinak */
/* Masked sequence pooling operations */
#ifndef POOLING_H
#define POOLING_H
#include "arraytypes.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mean pooling over the non-padding tokens of each sequence.
 *
 * Parameters:
 *   X        - Input token vectors [B*T][D]
 *   pad_mask - Mask [B*T], 1 for real tokens, 0 for padding
 *              (NULL means all tokens are real)
 *   Y        - Output pooled vectors [B][D]
 *   B        - Batch size
 *   T        - Sequence length
 *   D        - Vector dimension
 *
 *   Y[b][d] = sum_t(mask[b][t] * X[b*T+t][d]) / sum_t(mask[b][t])
 *
 * An all-padding sequence produces a zero vector. The arrays must not overlap.
 */
void masked_mean_pool(const fArr2D restrict X_,
                      const iVec restrict pad_mask,
                      fArr2D restrict Y_, int B, int T, int D);

/* Gradient of masked mean pooling.
 *
 * Parameters:
 *   dY       - Output gradient [B][D]
 *   pad_mask - Same mask as in the forward pass [B*T], or NULL
 *   dX       - Input gradient [B*T][D] (overwritten)
 *   B, T, D  - Same dimensions as in the forward pass
 *
 *   dX[b*T+t][d] = mask[b][t] * dY[b][d] / sum_t(mask[b][t])
 *
 * Padding positions (including all-padding sequences) receive zero.
 * The input and output arrays must not overlap.
 */
void d_masked_mean_pool(const fArr2D restrict dY_,
                        const iVec restrict pad_mask,
                        fArr2D restrict dX_, int B, int T, int D);
#ifdef __cplusplus
}
#endif

#endif
