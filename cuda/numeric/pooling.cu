/* Copyright (c) 2026 Gilad Odinak         */
/* CUDA masked sequence pooling operations */
#include "cuctx.h"
#include "pooling.h"

#define THDCNT 256

/* One thread per pooled vector element. Each thread sums the token
 * values in increasing token order, as in the CPU implementation.
 * Adjacent threads access adjacent dimensions.
 */
static __global__ void masked_mean_pool_kernel(
                        const float* __restrict__ X,
                        const int* __restrict__ pad_mask,
                        float* __restrict__ Y, int B, int T, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * D) return;
    int b = i / D;
    int d = i % D;
    int cnt = 0;
    float sum = 0.0f;
    for (int t = 0; t < T; t++) {
        int r = b * T + t;
        if (pad_mask != NULL && !pad_mask[r])
            continue;
        sum += X[r * D + d];
        cnt++;
    }
    Y[i] = cnt > 0 ? sum / cnt : 0.0f;
}

/* One thread per pooled gradient element. Each thread writes that
 * element's gradient to every token position in the sequence.
 * No atomics or intermediate reduction buffers are needed.
 */
static __global__ void d_masked_mean_pool_kernel(
                        const float* __restrict__ dY,
                        const int* __restrict__ pad_mask,
                        float* __restrict__ dX, int B, int T, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * D) return;
    int b = i / D;
    int d = i % D;
    int cnt = 0;
    for (int t = 0; t < T; t++)
        if (pad_mask == NULL || pad_mask[b * T + t])
            cnt++;
    float g = cnt > 0 ? dY[i] / cnt : 0.0f;
    for (int t = 0; t < T; t++) {
        int r = b * T + t;
        dX[r * D + d] = (pad_mask == NULL || pad_mask[r]) ? g : 0.0f;
    }
}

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
 * All arrays are in device memory.
 */
void masked_mean_pool(const fArr2D restrict X,
                      const iVec restrict pad_mask,
                      fArr2D restrict Y, int B, int T, int D)
{
    int n = B * D;
    if (n <= 0) return;
    int blocks = (n - 1) / THDCNT + 1;
    masked_mean_pool_kernel<<<blocks,THDCNT,0,cuda_stream()>>>(
                   (const float*) X,(const int*) pad_mask,(float*) Y,B,T,D);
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
 * All arrays are in device memory.
 */
void d_masked_mean_pool(const fArr2D restrict dY,
                        const iVec restrict pad_mask,
                        fArr2D restrict dX, int B, int T, int D)
{
    int n = B * D;
    if (n <= 0) return;
    int blocks = (n - 1) / THDCNT + 1;
    d_masked_mean_pool_kernel<<<blocks,THDCNT,0,cuda_stream()>>>(
                   (const float*) dY,(const int*) pad_mask,(float*) dX,B,T,D);
}
