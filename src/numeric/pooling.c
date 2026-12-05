/* Copyright (c) 2026 Gilad Odinak    */
/* Masked sequence pooling operations */
#include "float.h"
#include "pooling.h"

/* Mean pooling over the non-padding tokens of each sequence.
 *
 * Reference:M. Iyyer et al.
 * Deep Unordered Composition Rivals Syntactic Methods for Text Classification
 * ACL 2015, Section 3.1, Equations (7)-(8)
 * https://aclanthology.org/P15-1162.pdf
 *
 * This implementation uses a padding mask instead of a word dropout mask.
 */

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
                      fArr2D restrict Y_, int B, int T, int D)
{
    typedef float (*ArrBD)[D];
    typedef float (*ArrBTD)[D];
    const ArrBTD X = (const ArrBTD) X_;
    ArrBD Y = (ArrBD) Y_;

    for (int b = 0; b < B; b++) {
        int cnt = 0;
        fltclr(Y[b],D);
        for (int t = 0; t < T; t++) {
            int r = b * T + t;
            if (pad_mask != NULL && !pad_mask[r])
                continue;
            for (int d = 0; d < D; d++)
                Y[b][d] += X[r][d];
            cnt++;
        }
        if (cnt > 0)
            for (int d = 0; d < D; d++)
                Y[b][d] /= cnt;
    }
}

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
                        fArr2D restrict dX_, int B, int T, int D)
{
    typedef float (*ArrBD)[D];
    typedef float (*ArrBTD)[D];
    const ArrBD dY = (const ArrBD) dY_;
    ArrBTD dX = (ArrBTD) dX_;

    for (int b = 0; b < B; b++) {
        int cnt = 0;
        for (int t = 0; t < T; t++)
            if (pad_mask == NULL || pad_mask[b * T + t])
                cnt++;

        for (int t = 0; t < T; t++) {
            int r = b * T + t;
            if (cnt == 0 || (pad_mask != NULL && !pad_mask[r]))
                fltclr(dX[r],D);
            else
                for (int d = 0; d < D; d++)
                    dX[r][d] = dY[b][d] / cnt;
        }
    }
}
