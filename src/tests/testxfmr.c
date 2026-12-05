
/* Tests for the transformer layer */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mem.h"
#include "float.h"
#include "etime.h"
#include "random.h"
#include "array.h"
#include "loss.h"
#include "linear.h"
#include "transformer.h"
#include "dense.h"

static int failures = 0;

/* Runs transformer forward using host input/output arrays */
static void transformer_forward_host(TRANSFORMER* l,
                                     const fArr2D X,
                                     fArr2D Y,int BT,int D)
{
    /* GPU memory when forward executes on GPU, CPU memory otherwise */
    fArr2D Xnn = nnallocmem(BT,D,float);
    fArr2D Ynn = nnallocmem(BT,D,float);
    nnfltcpy(Xnn,X,BT * D);
    transformer_forward(l,Xnn,0,Ynn,0);
    nnfltcpy(Y,Ynn,BT * D);
    nnfreemem(Xnn);
    nnfreemem(Ynn);
}

/* Loss is L = sum(dY * Y) */
static double transformer_loss(TRANSFORMER* l,
                              float* X_flat,
                              const float* dY_flat,
                              fArr2D Xnn,fArr2D Ynn,
                              int BT,int D)
{
    float Y[BT][D];
    nnfltcpy(Xnn,X_flat,BT * D);
    transformer_forward(l,Xnn,0,Ynn,0);
    nnfltcpy(Y,Ynn,BT * D);

    double L = 0;
    for (int i = 0; i < BT; i++)
        for (int j = 0; j < D; j++)
            L += (double)dY_flat[i * D + j] * Y[i][j];
    return L;
}

/* Compute numerical gradient for a single host input element */
static inline float numerical_grad_input(float* w,TRANSFORMER* l,
                                         float* X,
                                         const float* dY,
                                         fArr2D Xnn,fArr2D Ynn,
                                         int BT,int D)
{
    const float EPS = 1e-3f;
    float old = *w;
    *w = old + EPS;
    double Lp = transformer_loss(l,X,dY,Xnn,Ynn,BT,D);
    *w = old - EPS;
    double Ln = transformer_loss(l,X,dY,Xnn,Ynn,BT,D);
    *w = old;
    return (Lp - Ln) / ((double)(old + EPS) - (old - EPS));
}

/* Check all elements of a weight matrix against their analytical gradients */
static int check_weight(fArr2D W,fArr2D gW,int rows,int cols,
                        const char* name,TRANSFORMER* l,float* X,
                        const float* dY,fArr2D Xnn,fArr2D Ynn,
                        int BT,int D,float TOL)
{
    const float EPS = 1e-3f;
    const int n = rows * cols;
    float w[n];
    float gw[n];

    /* Keep host copies for finite-difference perturbations/comparisons. */
    nnfltcpy(w,W,n);
    nnfltcpy(gw,gW,n);

    int failed = 0;
    float maxerr = 0;
    for (int k = 0; k < n; k++) {
        float old = w[k];
        w[k] = old + EPS;
        nnfltcpy(W,w,n);
        double Lp = transformer_loss(l,X,dY,Xnn,Ynn,BT,D);
        w[k] = old - EPS;
        nnfltcpy(W,w,n);
        double Ln = transformer_loss(l,X,dY,Xnn,Ynn,BT,D);
        w[k] = old;
        nnfltcpy(W,w,n);

        float num = (Lp - Ln) / ((double)(old + EPS) - (old - EPS));
        float grad = gw[k];
        float err = fabsf(num - grad);
        if (err > maxerr) maxerr = err;
        if (!isfinite(num) || !isfinite(grad) || err > TOL + 0.02f*fabsf(num)) {
            printf("FAIL %s[%d][%d]: expected=%g calculated=%g\n",
                   name,k / cols,k % cols,num,grad);
            failed = 1;
        }
    }
    if (failed) failures++;
    printf("%s: %s, max absolute error %g\n",name,failed ? "FAIL" : "PASS",maxerr);
    return failed;
}

/* Test 1: zero forward
 * Zero input + zero weights -> zero output.
 */
void test_transformer_zero_forward(TRANSFORMER* l)
{
    printf("Test: transformer zero forward\n");
    int before = failures;

    const int BT = l->BT;
    const int D  = l->D;

    float X[BT][D];
    float Y[BT][D];

    fltclr(X,BT * D);
    fltclr(Y,BT * D);

    nnfltclr(l->mha->Wq,D * D);
    nnfltclr(l->mha->Wk,D * D);
    nnfltclr(l->mha->Wv,D * D);
    nnfltclr(l->mha->Wo,D * D);
    nnfltclr(l->ffn1->Wx,D * l->Dff);
    nnfltclr(l->ffn2->Wx,l->Dff * D);

    transformer_forward_host(l,(fArr2D) X,(fArr2D) Y,BT,D);

    for (int i = 0; i < BT; i++) {
        for (int j = 0; j < D; j++) {
            if (!isfinite(Y[i][j]) || fabsf(Y[i][j]) > 1e-6f) {
                printf("FAIL: Y[%d][%d] = %g,expected 0\n",i,j,Y[i][j]);
                failures++;
            }
        }
    }
    if (failures == before) printf("PASS\n");
}

/* Test 2: finite difference gradient check
 * Validates dX and all weight gradients from transformer_backward.
 *
 * Loss is L = sum(dY * Y) so the numerical and analytical gradients are
 * checking the same objective (see transformer_loss above).
 *
 * Numerical forward passes run after backward and do not write weight gradients.
 * Input and parameter gradients are copied to host arrays before comparison.
 */
void test_transformer_finite_diff(TRANSFORMER* l)
{
    printf("Test: transformer finite-difference gradients\n");

    const float TOL = 0.01;
    const int BT  = l->BT;
    const int D   = l->D;
    const int Dff = l->Dff;

    float X[BT][D];
    float dX[BT][D];
    float dY[BT][D];

    for (int i = 0; i < BT; i++) {
        for (int j = 0; j < D; j++) {
            X[i][j]  = urand(-1,1);
            dY[i][j] = urand(-1,1);
            dX[i][j] = 0;
        }
    }

    fArr2D Xnn  = nnallocmem(BT,D,float);
    fArr2D Ynn  = nnallocmem(BT,D,float);
    fArr2D dXnn = nnallocmem(BT,D,float);
    fArr2D dYnn = nnallocmem(BT,D,float);
    nnfltcpy(Xnn,X,BT * D);
    nnfltcpy(dYnn,dY,BT * D);
    transformer_forward(l,Xnn,1,Ynn,0);
    transformer_backward(l,dYnn,Xnn,dXnn,0);
    nnfltcpy(dX,dXnn,BT * D);
    nnfreemem(dXnn);
    nnfreemem(dYnn);

    float* x_flat  = (float*) X;
    float* dy_flat = (float*) dY;
    float* dx_flat = (float*) dX;
    float maxerr = 0;

    int failed = 0;

    /* Check dX */
    for (int k = 0; k < BT * D; k++) {
        float num = numerical_grad_input(&x_flat[k],l,x_flat,dy_flat,Xnn,Ynn,BT,D);
        float err = fabsf(num - dx_flat[k]);
        if (err > maxerr) maxerr = err;
        if (!isfinite(num) || !isfinite(dx_flat[k]) ||
                err > TOL + 0.02f*fabsf(num)) {
            printf("FAIL dX[%d][%d]: expected=%g calculated=%g\n",
                   k / D,k % D,num,dx_flat[k]);
            failures++;
            failed = 1;
        }
    }

    printf("dX: %s, max absolute error %g\n",failed ? "FAIL" : "PASS",maxerr);

    /* Check weight gradients */
    failed |= check_weight(l->mha->Wq, l->mha->gWq,D,D, "gWq",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight(l->mha->Wk, l->mha->gWk,D,D, "gWk",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight(l->mha->Wv, l->mha->gWv,D,D, "gWv",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight(l->mha->Wo, l->mha->gWo,D,D, "gWo",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight(l->ffn1->Wx,l->ffn1->gWx, D, Dff,"gWx1",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight(l->ffn2->Wx,l->ffn2->gWx, Dff,D, "gWx2",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);

    failed |= check_weight((fArr2D) l->norm1->gamma,(fArr2D) l->dg1,1,D,"dg1",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight((fArr2D) l->norm1->beta, (fArr2D) l->db1,1,D,"db1",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight((fArr2D) l->norm2->gamma,(fArr2D) l->dg2,1,D,"dg2",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);
    failed |= check_weight((fArr2D) l->norm2->beta, (fArr2D) l->db2,1,D,"db2",l,x_flat,dy_flat,Xnn,Ynn,BT,D,TOL);

    nnfreemem(Xnn);
    nnfreemem(Ynn);

    if (!failed) printf("PASS\n");
}

/* Tests the effect of a future token and batch independence. */
void test_transformer_attention(TRANSFORMER* l)
{
    printf("Test: transformer attention, lookahead %d\n",l->mha->lookahead);

    const int BT = l->BT;
    const int T  = l->T;
    const int D  = l->D;

    float X[BT][D];
    float Y1[BT][D];
    float Y2[BT][D];

    for (int i = 0; i < BT; i++)
        for (int j = 0; j < D; j++)
            X[i][j] = urand(-1.0f,1.0f);

    fltclr(Y1,BT * D);
    transformer_forward_host(l,(fArr2D) X,(fArr2D) Y1,BT,D);

    /* Perturb the last token of the first batch item */
    int last = T - 1;
    for (int j = 0; j < D; j++)
        X[last][j] += urand(-1.0f,1.0f);

    fltclr(Y2,BT * D);
    transformer_forward_host(l,(fArr2D) X,(fArr2D) Y2,BT,D);

    float past = 0;
    for (int j = 0; j < D; j++)
        past += fabsf(Y1[0][j] - Y2[0][j]);
    if (!isfinite(past) || (l->mha->lookahead == 0 ? past > 1e-5f : past <= 1e-5f)) {
        printf("FAIL: future token effect %g\n",past);
        failures++;
        return;
    }
    for (int i = T; i < BT; i++)
        for (int j = 0; j < D; j++)
            if (!isfinite(Y1[i][j]) || !isfinite(Y2[i][j]) ||
                    fabsf(Y1[i][j] - Y2[i][j]) > 1e-5f) {
                printf("FAIL: batch independence\n");
                failures++;
                return;
            }

    /* Output at position last must have changed */
    float diff = 0;
    for (int j = 0; j < D; j++)
        diff += fabsf(Y1[last][j] - Y2[last][j]);
    if (!isfinite(diff) || diff < 1e-6f) {
        printf("FAIL causal mask: perturbing token %d had no effect on its own output\n",last);
        failures++;
        return;
    }

    printf("PASS\n");
}

/* Test 4: dropout
 * With training=1 and dropout_rate>0,two forward passes should differ.
 * With training=0 (inference),two passes should be identical.
 */
void test_transformer_dropout(TRANSFORMER* l_train,TRANSFORMER* l_infer)
{
    printf("Test: transformer dropout\n");

    const int BT = l_train->BT;
    const int D  = l_train->D;

    /* CPU memory (see below) */
    float X[BT][D];
    float Y1[BT][D];
    float Y2[BT][D];

    for (int i = 0; i < BT; i++)
        for (int j = 0; j < D; j++)
            X[i][j] = urand(-1.0f,1.0f);

    /* Either CPU or GPU memory */
    fArr2D Xnn  = nnallocmem(BT,D,float);
    fArr2D Y1nn = nnallocmem(BT,D,float);
    fArr2D Y2nn = nnallocmem(BT,D,float);
    nnfltcpy(Xnn,X,BT * D);

    /* Training: two passes should differ */
    nnfltclr(Y1nn,BT * D);
    transformer_forward(l_train,Xnn,1,Y1nn,0);
    nnfltcpy(Y1,Y1nn,BT * D);
    nnfltclr(Y2nn,BT * D);
    transformer_forward(l_train,Xnn,1,Y2nn,0);
    nnfltcpy(Y2,Y2nn,BT * D);

    float diff = 0;
    for (int i = 0; i < BT; i++)
        for (int j = 0; j < D; j++)
            diff += fabsf(Y1[i][j] - Y2[i][j]);
    if (!isfinite(diff) || diff < 1e-6f) {
        printf("FAIL dropout: training passes produced identical outputs\n");
        failures++;
        goto Exit;
    }

    /* Inference: two passes must be identical */
    nnfltclr(Y1nn,BT * D);
    transformer_forward(l_infer,Xnn,0,Y1nn,0);
    nnfltcpy(Y1,Y1nn,BT * D);
    nnfltclr(Y2nn,BT * D);
    transformer_forward(l_infer,Xnn,0,Y2nn,0);
    nnfltcpy(Y2,Y2nn,BT * D);

    diff = 0;
    for (int i = 0; i < BT; i++)
        for (int j = 0; j < D; j++)
            diff += fabsf(Y1[i][j] - Y2[i][j]);
    if (!isfinite(diff) || diff > 0.0f) {
        printf("FAIL dropout: inference passes produced different outputs\n");
        failures++;
        goto Exit;
    }

    transformer_forward(l_train,Xnn,0,Y1nn,0);
    nnfltcpy(Y1,Y1nn,BT * D);
    for (int i = 0; i < BT; i++)
        for (int j = 0; j < D; j++)
            if (!isfinite(Y1[i][j]) || fabsf(Y1[i][j] - Y2[i][j]) > 1e-5f) {
                printf("FAIL: inference equivalence\n");
                failures++;
                goto Exit;
            }
    printf("PASS\n");
Exit:
    nnfreemem(Xnn);
    nnfreemem(Y1nn);
    nnfreemem(Y2nn);
}

/* Tests that masked token values do not affect valid token outputs. */
static void test_transformer_padding(TRANSFORMER* l)
{
    printf("Test: transformer padding mask\n");
    const int BT = l->BT;
    const int T = l->T;
    const int D = l->D;
    float X[BT][D], Y1[BT][D], Y2[BT][D];
    for (int i = 0; i < BT; i++)
        for (int j = 0; j < D; j++)
            X[i][j] = urand(-1,1);
    transformer_forward_host(l,(fArr2D)X,(fArr2D)Y1,BT,D);
    for (int i = T - 1; i < BT; i += T)
        for (int j = 0; j < D; j++)
            X[i][j] = urand(-5,5);
    transformer_forward_host(l,(fArr2D)X,(fArr2D)Y2,BT,D);
    for (int i = 0; i < BT; i++) {
        if (i % T == T - 1) continue;
        for (int j = 0; j < D; j++)
            if (!isfinite(Y1[i][j]) || !isfinite(Y2[i][j]) ||
                    fabsf(Y1[i][j] - Y2[i][j]) > 1e-5f) {
                printf("FAIL: padding mask at [%d][%d]\n",i,j);
                failures++;
                return;
            }
    }
    printf("PASS\n");
}

void smoke_test(void)
{
    const int batch_size = 8;
    const int seq_len    = 4;
    const int model_dim  = 12;
    const int ffn_dim    = 36;  /* 3 * model_dim */
    const int num_heads  = 3;

    TRANSFORMER* l;

    /* Test 1: zero forward */
    l = transformer_create(num_heads,seq_len,model_dim,ffn_dim,0);
    transformer_init(l,batch_size,1,0.0);
    test_transformer_zero_forward(l);
    transformer_free(l);

    /* Gradient and attention tests for causal and bidirectional layers. */
    for (int lookahead = 0; lookahead >= -1; lookahead--) {
        l = transformer_create(num_heads,seq_len,model_dim,ffn_dim,lookahead);
        transformer_init(l,batch_size,1,0.0);
        test_transformer_finite_diff(l);
        test_transformer_attention(l);
        transformer_free(l);
    }

    /* Bidirectional attention with right padding. */
    int mask[batch_size * seq_len];
    for (int i = 0; i < batch_size * seq_len; i++)
        mask[i] = i % seq_len != seq_len - 1;
    iVec masknn = nnallocmem(batch_size * seq_len,1,int);
    nnmemcpy(masknn,mask,sizeof(mask));
    l = transformer_create(num_heads,seq_len,model_dim,ffn_dim,-1);
    transformer_init(l,batch_size,1,0.0);
    transformer_set_pad_mask(l,masknn);
    test_transformer_padding(l);
    test_transformer_finite_diff(l);
    transformer_free(l);
    nnfreemem(masknn);

    /* Test 4: dropout */
    TRANSFORMER* l_train = transformer_create(num_heads,seq_len,model_dim,ffn_dim,0);
    transformer_init(l_train,batch_size,1,0.3);

    TRANSFORMER* l_infer = transformer_create(num_heads,seq_len,model_dim,ffn_dim,0);
    transformer_init(l_infer,batch_size,0,0.0);

    /* Copy weights from train to infer so they're comparable */
    nnfltcpy(l_infer->mha->Wq,l_train->mha->Wq,model_dim * model_dim);
    nnfltcpy(l_infer->mha->Wk,l_train->mha->Wk,model_dim * model_dim);
    nnfltcpy(l_infer->mha->Wv,l_train->mha->Wv,model_dim * model_dim);
    nnfltcpy(l_infer->mha->Wo,l_train->mha->Wo,model_dim * model_dim);
    nnfltcpy(l_infer->ffn1->Wx,l_train->ffn1->Wx,model_dim * ffn_dim);
    nnfltcpy(l_infer->ffn2->Wx,l_train->ffn2->Wx,ffn_dim * model_dim);
    nnfltcpy(l_infer->norm1->gamma,l_train->norm1->gamma,model_dim);
    nnfltcpy(l_infer->norm1->beta,l_train->norm1->beta,model_dim);
    nnfltcpy(l_infer->norm2->gamma,l_train->norm2->gamma,model_dim);
    nnfltcpy(l_infer->norm2->beta,l_train->norm2->beta,model_dim);

    test_transformer_dropout(l_train,l_infer);
    transformer_free(l_train);
    transformer_free(l_infer);
}

/* Update all weights in one transformer layer */
static void transformer_update(TRANSFORMER* l,int D,int DFF,float lr)
{
    linear_update(l->mha->Wq,l->mha->gWq,D,D,lr,0);
    linear_update(l->mha->Wk,l->mha->gWk,D,D,lr,0);
    linear_update(l->mha->Wv,l->mha->gWv,D,D,lr,0);
    linear_update(l->mha->Wo,l->mha->gWo,D,D,lr,0);
    linear_update(l->ffn1->Wx,l->ffn1->gWx,D,DFF,lr,0);
    linear_update(l->ffn2->Wx,l->ffn2->gWx,DFF,D,lr,0);
    linear_update((fArr2D) l->norm1->gamma,(fArr2D) l->dg1,1,D,lr,0);
    linear_update((fArr2D) l->norm1->beta, (fArr2D) l->db1,1,D,lr,0);
    linear_update((fArr2D) l->norm2->gamma,(fArr2D) l->dg2,1,D,lr,0);
    linear_update((fArr2D) l->norm2->beta, (fArr2D) l->db2,1,D,lr,0);
}


/* Trains a 3-layer transformer to predict the next token in cyclic
 * sequences of K=32 tokens, in both directions.
 *
 * Token embeddings are random and fixed (not learned). The transformer
 * predicts the next token using attention over context.
 */
void training_test(void)
{
    printf("Test: training multi layer transformer\n");
    const int K = 32;     /* vocabulary size = cycle length    */
    const int T = 1024;   /* sequence length                  */
    const int D = 256;    /* model dimension                   */
    const int DFF = 1024; /* FFN hidden dimension              */
    const int H = 8;      /* attention heads                   */
    const int NLYR = 3;   /* number of transformer layers      */
    const int B = 4;      /* batch size                        */
    const int BT = (B*T); /* flattened batch*seq dimension     */

    const int EPOCHS = 40;
    const float LR = 0.15;

    typedef float (*ArrBTD)[D];
    typedef float (*ArrBTK)[K];

    /* Fixed random token embeddings [K][D] */
    float E[K][D];
    for (int k = 0; k < K; k++)
        for (int d = 0; d < D; d++)
            E[k][d] = urand(-0.1,0.1);

    /* Build B sequences,each of length T. The first half of the batch
     * cycles forward (+1),the second half backward (-1). The successor
     * of a token depends on the sequence direction, which is only
     * inferable from context, so attention is required to solve the task.
     * Input token at position t in batch b: (b + dir*t) % K
     * Target token (next token): (b + dir*(t + 1)) % K
     */
    int tok_in[B][T];
    int tok_tgt[B][T];
    for (int b = 0; b < B; b++) {
        int dir = (b < B/2) ? 1 : K - 1; /* +1 or -1 mod K */
        for (int t = 0; t < T; t++) {
            tok_in[b][t]  = (b + dir * t) % K;
            tok_tgt[b][t] = (b + dir * (t + 1)) % K;
        }
    }

    /* Input embeddings X[BT][D] */
    ArrBTD X = (ArrBTD) allocmem(BT,D,float);
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            fltcpy(X[b*T+t],E[tok_in[b][t]],D);

    /* One-hot targets yt[BT][K] for cross-entropy loss */
    ArrBTK yt = (ArrBTK) allocmem(BT,K,float);
    fltclr(yt,BT * K);
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            yt[b * T + t][tok_tgt[b][t]] = 1.0;

    /* Create 3 transformer layers */
    TRANSFORMER* layers[NLYR];
    for (int i = 0; i < NLYR; i++) {
        layers[i] = transformer_create(H,T,D,DFF,0);
        transformer_init(layers[i],B,1,0.0);
    }

    /* Output projection to vocabulary logits,as a dense softmax layer.
     * Wx has shape [D][K]; forward does matmul + softmax in one call.
     */
    DENSE* out = dense_create(K,"Softmax",0);
    dense_init(out,D,BT,1);

    /* Intermediate activations and gradients */
    fArr2D act[NLYR+1]; /* act[0] = X,act[i] = output of layer i */
    fArr2D dact[NLYR+1];
    for (int i = 0; i <= NLYR; i++) {
        act[i] = nnallocmem(BT,D,float);
        dact[i] = nnallocmem(BT,D,float);
    }
    fArr2D dy_out = nnallocmem(BT,K,float);
    nnfltcpy(act[0],X,BT * D);

    fArr2D ytnn = nnallocmem(BT,K,float);
    nnfltcpy(ytnn,yt,BT * K);
    ArrBTK probs = (ArrBTK) allocmem(BT,K,float);
 
    double start_time = current_time();
    for (int epoch = 0; epoch < EPOCHS; epoch++) {

        /* Forward pass */

        for (int i = 0; i < NLYR; i++)
            transformer_forward(layers[i],act[i],1,act[i + 1],0);

        fArr2D yp = dense_forward(out,act[NLYR],BT,0);

        float loss = cross_entropy_loss(yp,ytnn,BT,K);
        int sec = (int) elapsed_time(start_time);
        printf("epoch %5d  loss %8.4f %3d seconds\r",epoch + 1,loss / BT,sec);
        fflush(stdout);

        /* Backward pass */

        /* Gradient of softmax + cross-entropy: dy = (yp - yt) / BT */
        dLdy_cross_entropy_loss(yp,ytnn,dy_out,BT,K);

        /* Projection gradients via dense layer (softmax backward is skipped;
         * dy_out is (yp - yt) / BT):
         *   out->gWx   = act[NLYR].T @ dy_out
         *   dact[NLYR] = dy_out @ Wx.T
         */
        dense_backward(out,(fArr2D) dy_out,
                       (fArr2D) act[NLYR],(fArr2D) dact[NLYR],BT,0);

        /* Transformer layers backward */
        for (int i = NLYR - 1; i >= 0; i--)
            transformer_backward(layers[i],
                                 (fArr2D) dact[i+1],
                                 (fArr2D) act[i],
                                 (fArr2D) dact[i],
                                 0);

        /* Weight updates */
        linear_update(out->Wx,out->gWx,D,K,LR,0); /* dense update */
        for (int i = 0; i < NLYR; i++)
            transformer_update(layers[i],D,DFF,LR);
    }

    printf("\n");

    /* Evaluate: forward pass with final weights */
    for (int i = 0; i < NLYR; i++)
        transformer_forward(layers[i],act[i],0,act[i + 1],0);
    fArr2D yp = dense_forward(out,act[NLYR],BT,0);

    nnfltcpy(probs,yp,BT * K);

    int correct = 0;
    int counted = 0;
    /* Skip t == 0: with no context the direction is unknowable */
    for (int b = 0; b < B; b++)
    for (int t = 1; t < T; t++) {
        int bt = b * T + t;
        int pred = 0;
        for (int k = 1; k < K; k++)
            if (probs[bt][k] > probs[bt][pred])
                pred = k;
        int tgt = 0;
        for (int k = 0; k < K; k++)
            if (yt[bt][k] > 0.5) { tgt = k; break; }
        int finite = 1;
        for (int k = 0; k < K; k++)
            if (!isfinite(probs[bt][k])) finite = 0;
        if (finite && pred == tgt) correct++;
        counted++;
    }
    float acc = 100.0 * correct / counted;
    printf("Accuracy: %d / %d (%.1f%%)            \n",correct,counted,acc);

    for (int i = 0; i <= NLYR; i++) {
        nnfreemem(act[i]);
        nnfreemem(dact[i]);
    }
    nnfreemem(dy_out);
    for (int i = 0; i < NLYR; i++)
        transformer_free(layers[i]);
    dense_free(out);

    if (acc < 99) {
        printf("FAIL: predicted tokens differ from expected tokens\n");
        failures++;
    }
    else
        printf("PASS\n");
    freemem(X);
    freemem(yt);
    nnfreemem(ytnn);
    freemem(probs);
}

int main(void)
{
//  unsigned int seed = 42; // 1782848145 1550305486
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME,&ts);
    unsigned int seed = (unsigned int)(ts.tv_sec ^ ts.tv_nsec);
    printf("seed %u\n",seed);
    init_lrng(seed);

    failures = 0;
    smoke_test();
    training_test();

    if (failures == 0)
        printf("\nALL TESTS PASSED\n");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
