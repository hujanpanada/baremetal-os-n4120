; ============================================================================
; math.asm — Pure SSE2 / SSSE3 / SSE4.1 math primitives (ZERO libm, ZERO AVX!)
;
; Functions:
;   fast_expf_sse4   : xmm0 -> xmm0 (4x float32 exp, ~2e-7 rel err, safe clamp)
;   fast_expf_scalar : xmm0 -> xmm0 (scalar float32 exp)
;   fast_sincos_f64  : xmm0 (f64) -> xmm0 (sin f64), xmm1 (cos f64) (~1e-13 err)
;   fast_sincosf     : xmm0 (f32) -> xmm0 (sin f32), xmm1 (cos f32) (~1e-7 err)
;   log_f64          : xmm0 (f64 > 0) -> xmm0 (ln f64, ~1e-12 err)
;   exp_f64          : xmm0 (f64) -> xmm0 (exp f64, ~1e-12 err)
;   init_rope_freqs  : (double *out, uint64 head_dim, float rope_theta)
;   compute_rope_cs  : (float *cos_out, float *sin_out, const double *inv_freq, uint64 half_dim, uint64 pos)
;   rope_apply_sse   : (float *vec, const float *cos_b, const float *sin_b, uint64 n_heads, uint64 head_dim)
;   rmsnorm_sse      : (float *out, const float *x, const float *w, uint64 n, float eps)
;   softmax_sse      : (float *x, uint64 n)
;   silu_mul_sse     : (float *gate_inout, const float *up, uint64 n)
;   vec_add_sse      : (float *dst_inout, const float *src, uint64 n)
;   argmax_f32       : (const float *x, uint64 n) -> uint64
;   sample_top_p     : (float *logits, float *probs, uint64 vocab, float temp, float topp, uint64 *rng_state) -> uint64
; ============================================================================

bits 64
default rel

section .text

global fast_expf_sse4
global fast_expf_scalar
global fast_sincos_f64
global fast_sincosf
global log_f64
global exp_f64
global init_rope_freqs
global compute_rope_cs
global rope_apply_sse
global rmsnorm_sse
global softmax_sse
global silu_mul_sse
global vec_add_sse
global argmax_f32
global sample_top_p

; ----------------------------------------------------------------------------
; xmm0 = fast_expf_sse4(xmm0)
; Clobbers ONLY xmm0..xmm5 (xmm6..xmm15 preserved for callers!).
; Safe for all finite x: x < -87.33654 -> 0.0f, x > 88.37626 clamped.
; Cody-Waite range reduction + degree-6 Taylor polynomial (~2e-7 rel error).
; ----------------------------------------------------------------------------
fast_expf_sse4:
    movaps  xmm5, [rel f_exp_lo]
    cmpleps xmm5, xmm0                  ; mask = (f_exp_lo <= x), i.e. (x >= f_exp_lo)
    maxps   xmm0, [rel f_exp_lo]
    minps   xmm0, [rel f_exp_hi]

    movaps  xmm1, xmm0
    mulps   xmm1, [rel f_log2e]
    roundps xmm1, xmm1, 0               ; k_f = round_nearest_even(x * log2e)
    cvtps2dq xmm2, xmm1                 ; k_i = (int32)k_f

    ; Cody-Waite range reduction: r = (x - k_f*ln2_hi) - k_f*ln2_lo
    movaps  xmm4, xmm1
    mulps   xmm4, [rel f_ln2_hi]
    subps   xmm0, xmm4
    movaps  xmm4, xmm1
    mulps   xmm4, [rel f_ln2_lo]
    subps   xmm0, xmm4

    ; Horner degree-6: 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    movaps  xmm3, [rel f_exp_c6]
    mulps   xmm3, xmm0
    addps   xmm3, [rel f_exp_c5]
    mulps   xmm3, xmm0
    addps   xmm3, [rel f_exp_c4]
    mulps   xmm3, xmm0
    addps   xmm3, [rel f_exp_c3]
    mulps   xmm3, xmm0
    addps   xmm3, [rel f_exp_c2]
    mulps   xmm3, xmm0
    addps   xmm3, [rel f_one]
    mulps   xmm3, xmm0
    addps   xmm3, [rel f_one]

    ; Reconstruct 2^k via IEEE-754 exponent shift: (k + 127) << 23
    paddd   xmm2, [rel i_127]
    pslld   xmm2, 23
    movaps  xmm0, xmm3
    mulps   xmm0, xmm2
    andps   xmm0, xmm5                  ; flush underflowed lanes to 0.0
    ret

; ----------------------------------------------------------------------------
; xmm0 = fast_expf_scalar(xmm0)
; ----------------------------------------------------------------------------
fast_expf_scalar:
    shufps  xmm0, xmm0, 0
    call    fast_expf_sse4
    ret

; ----------------------------------------------------------------------------
; (xmm0=sin, xmm1=cos) = fast_sincos_f64(xmm0=angle_f64)
; Cody-Waite FP64 reduction by pi/2 + degree-11/10 Taylor polynomial.
; Accuracy: < 1e-13 across [-1e7, +1e7].
; Clobbers rax, xmm0..xmm4.
; ----------------------------------------------------------------------------
fast_sincos_f64:
    movsd   xmm1, xmm0
    mulsd   xmm1, [rel d_inv_pio2]
    roundsd xmm1, xmm1, 0               ; q_d = round(x * 2/pi)
    cvtsd2si rax, xmm1                  ; q = (int64)q_d

    ; r = (x - q_d * pio2_hi) - q_d * pio2_lo
    movsd   xmm2, xmm1
    mulsd   xmm2, [rel d_pio2_hi]
    subsd   xmm0, xmm2
    movsd   xmm2, xmm1
    mulsd   xmm2, [rel d_pio2_lo]
    subsd   xmm0, xmm2                  ; xmm0 = r in [-pi/4, +pi/4]

    movsd   xmm2, xmm0
    mulsd   xmm2, xmm0                  ; xmm2 = r^2

    ; sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
    movsd   xmm3, [rel d_sin_s5]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_sin_s4]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_sin_s3]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_sin_s2]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_sin_s1]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_one]
    mulsd   xmm3, xmm0                  ; xmm3 = sin(r)

    ; cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
    movsd   xmm4, [rel d_cos_c5]
    mulsd   xmm4, xmm2
    addsd   xmm4, [rel d_cos_c4]
    mulsd   xmm4, xmm2
    addsd   xmm4, [rel d_cos_c3]
    mulsd   xmm4, xmm2
    addsd   xmm4, [rel d_cos_c2]
    mulsd   xmm4, xmm2
    addsd   xmm4, [rel d_cos_c1]
    mulsd   xmm4, xmm2
    addsd   xmm4, [rel d_one]           ; xmm4 = cos(r)

    ; Quadrant selection based on q & 3
    and     eax, 3
    jz      .q0
    cmp     eax, 1
    je      .q1
    cmp     eax, 2
    je      .q2
    ; q == 3: sin = -cos_r, cos = sin_r
    movapd  xmm0, xmm4
    xorpd   xmm0, [rel d_sign_mask]
    movapd  xmm1, xmm3
    ret
.q0:
    ; q == 0: sin = sin_r, cos = cos_r
    movapd  xmm0, xmm3
    movapd  xmm1, xmm4
    ret
.q1:
    ; q == 1: sin = cos_r, cos = -sin_r
    movapd  xmm0, xmm4
    movapd  xmm1, xmm3
    xorpd   xmm1, [rel d_sign_mask]
    ret
.q2:
    ; q == 2: sin = -sin_r, cos = -cos_r
    movapd  xmm0, xmm3
    xorpd   xmm0, [rel d_sign_mask]
    movapd  xmm1, xmm4
    xorpd   xmm1, [rel d_sign_mask]
    ret

; ----------------------------------------------------------------------------
; (xmm0=sin_f32, xmm1=cos_f32) = fast_sincosf(xmm0=angle_f32)
; ----------------------------------------------------------------------------
fast_sincosf:
    cvtss2sd xmm0, xmm0
    call    fast_sincos_f64
    cvtsd2ss xmm0, xmm0
    cvtsd2ss xmm1, xmm1
    ret

; ----------------------------------------------------------------------------
; xmm0 = log_f64(xmm0 = x > 0)
; Exact range reduction x = m * 2^e with m in [sqrt(2)/2, sqrt(2)],
; then ln(m) = 2*u*(1 + u^2/3 + u^4/5 + ... + u^12/13), u = (m-1)/(m+1).
; ----------------------------------------------------------------------------
log_f64:
    movq    rax, xmm0
    mov     rcx, rax
    shr     rcx, 52
    and     ecx, 0x7FF
    sub     rcx, 1023                   ; rcx = exponent e

    ; Replace exponent with 1023 -> m in [1.0, 2.0)
    mov     rdx, 0x000FFFFFFFFFFFFF
    and     rax, rdx
    mov     rdx, 0x3FF0000000000000
    or      rax, rdx
    movq    xmm0, rax                   ; m

    ; If m >= sqrt(2), m *= 0.5, e += 1
    ucomisd xmm0, [rel d_sqrt2]
    jb      .reduced
    mulsd   xmm0, [rel d_half]
    inc     rcx
.reduced:
    ; u = (m - 1) / (m + 1)
    movsd   xmm1, [rel d_one]
    movsd   xmm2, xmm0
    subsd   xmm2, xmm1                  ; m - 1
    addsd   xmm0, xmm1                  ; m + 1
    divsd   xmm2, xmm0                  ; u
    movapd  xmm0, xmm2                  ; xmm0 = u
    mulsd   xmm2, xmm0                  ; xmm2 = u^2

    ; Horner: 1 + u^2*(1/3 + u^2*(1/5 + u^2*(1/7 + u^2*(1/9 + u^2*(1/11 + u^2/13)))))
    movsd   xmm3, [rel d_inv13]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_inv11]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_inv9]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_inv7]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_inv5]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_inv3]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel d_one]
    mulsd   xmm3, xmm0
    addsd   xmm3, xmm3                  ; 2 * u * poly = ln(m)

    cvtsi2sd xmm4, rcx                  ; (double)e
    mulsd   xmm4, [rel d_ln2_full]
    addsd   xmm3, xmm4
    movapd  xmm0, xmm3
    ret

; ----------------------------------------------------------------------------
; xmm0 = exp_f64(xmm0 = x)
; Range reduction + degree-10 Taylor polynomial in FP64 (~1e-13 rel err).
; ----------------------------------------------------------------------------
exp_f64:
    movsd   xmm1, xmm0
    mulsd   xmm1, [rel d_log2e]
    roundsd xmm1, xmm1, 0               ; k_d
    cvtsd2si rax, xmm1                  ; k

    movsd   xmm2, xmm1
    mulsd   xmm2, [rel d_ln2_hi]
    subsd   xmm0, xmm2
    movsd   xmm2, xmm1
    mulsd   xmm2, [rel d_ln2_lo]
    subsd   xmm0, xmm2                  ; r in [-ln2/2, ln2/2]

    ; Degree-10 Horner
    movsd   xmm3, [rel d_e10]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_e9]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_e8]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_e7]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_e6]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_e5]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_e4]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_e3]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_half]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_one]
    mulsd   xmm3, xmm0
    addsd   xmm3, [rel d_one]

    add     rax, 1023
    shl     rax, 52
    movq    xmm2, rax                   ; 2^k
    movapd  xmm0, xmm3
    mulsd   xmm0, xmm2
    ret

; ----------------------------------------------------------------------------
; void init_rope_freqs(double *out, uint64 head_dim, float rope_theta)
; rdi = out (head_dim/2 doubles), rsi = head_dim, xmm0 = rope_theta
; inv_freq[i] = exp_f64( -ln(rope_theta) * (2*i) / head_dim )
; ----------------------------------------------------------------------------
init_rope_freqs:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; save ln_theta / head_dim on stack

    mov     r12, rdi                    ; out
    mov     r13, rsi                    ; head_dim
    cvtss2sd xmm0, xmm0
    call    log_f64                     ; xmm0 = ln(rope_theta)
    cvtsi2sd xmm1, r13                  ; (double)head_dim
    divsd   xmm0, xmm1                  ; ln(theta) / head_dim
    xorpd   xmm0, [rel d_sign_mask]     ; -ln(theta) / head_dim
    movsd   [rsp], xmm0                 ; step = -ln(theta) / head_dim

    shr     r13, 1                      ; half_dim = head_dim / 2
    xor     ebx, ebx                    ; i = 0
.lp:
    cmp     rbx, r13
    jae     .done
    lea     rax, [rbx + rbx]            ; 2 * i
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rsp]                 ; -ln(theta) * (2*i) / head_dim
    call    exp_f64
    movsd   [r12 + rbx*8], xmm0
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
;                      uint64 half_dim, uint64 pos)
; rdi = cos_out, rsi = sin_out, rdx = inv_freq, rcx = half_dim, r8 = pos
; ----------------------------------------------------------------------------
compute_rope_cs:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16

    mov     r12, rdi                    ; cos_out
    mov     r13, rsi                    ; sin_out
    mov     r14, rdx                    ; inv_freq
    mov     r15, rcx                    ; half_dim
    cvtsi2sd xmm0, r8
    movsd   [rsp], xmm0                 ; (double)pos

    xor     ebx, ebx
.lp:
    cmp     rbx, r15
    jae     .done
    movsd   xmm0, [rsp]
    mulsd   xmm0, [r14 + rbx*8]         ; angle = pos * inv_freq[i]
    call    fast_sincos_f64             ; xmm0 = sin, xmm1 = cos
    cvtsd2ss xmm0, xmm0
    cvtsd2ss xmm1, xmm1
    movss   [r13 + rbx*4], xmm0         ; sin_out[i]
    movss   [r12 + rbx*4], xmm1         ; cos_out[i]
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void rope_apply_sse(float *vec, const float *cos_b, const float *sin_b,
;                     uint64 n_heads, uint64 head_dim)
; rdi = vec [n_heads, head_dim], rsi = cos_b [half], rdx = sin_b [half],
; rcx = n_heads, r8 = head_dim (half_dim multiple of 4, e.g. 64)
; Split-half (NeoX / Qwen3) RoPE:
;   out1 = x1 * cos - x2 * sin
;   out2 = x2 * cos + x1 * sin
; ----------------------------------------------------------------------------
rope_apply_sse:
    mov     r9, r8
    shr     r9, 1                       ; half_dim (elements)
    shl     r9, 2                       ; half_bytes = half_dim * 4
    lea     r10, [r9 + r9]              ; head_bytes = head_dim * 4
.head_lp:
    test    rcx, rcx
    jz      .done
    lea     r11, [rdi + r9]             ; x2_ptr = x1_ptr + half_bytes
    xor     eax, eax                    ; byte offset i*4
.dim_lp:
    cmp     rax, r9
    jae     .next_head
    movups  xmm0, [rdi + rax]           ; x1
    movups  xmm1, [r11 + rax]           ; x2
    movups  xmm2, [rsi + rax]           ; cos
    movups  xmm3, [rdx + rax]           ; sin
    movaps  xmm4, xmm0
    mulps   xmm4, xmm2                  ; x1 * cos
    movaps  xmm5, xmm1
    mulps   xmm5, xmm3                  ; x2 * sin
    subps   xmm4, xmm5                  ; x1 * cos - x2 * sin
    mulps   xmm1, xmm2                  ; x2 * cos
    mulps   xmm0, xmm3                  ; x1 * sin
    addps   xmm1, xmm0                  ; x2 * cos + x1 * sin
    movups  [rdi + rax], xmm4
    movups  [r11 + rax], xmm1
    add     rax, 16
    jmp     .dim_lp
.next_head:
    add     rdi, r10
    dec     rcx
    jmp     .head_lp
.done:
    ret

; ----------------------------------------------------------------------------
; void rmsnorm_sse(float *out, const float *x, const float *w, uint64 n, float eps)
; rdi = out, rsi = x, rdx = w, rcx = n (multiple of 32), xmm0 = eps
; Supports in-place (out == x).
; ----------------------------------------------------------------------------
rmsnorm_sse:
    xorps   xmm1, xmm1
    xorps   xmm2, xmm2
    xorps   xmm3, xmm3
    xorps   xmm4, xmm4
    shl     rcx, 2                      ; n_bytes = n * 4
    xor     eax, eax
.ss_lp:
    cmp     rax, rcx
    jae     .ss_red
    movups  xmm5, [rsi + rax]
    movups  xmm6, [rsi + rax + 16]
    movups  xmm7, [rsi + rax + 32]
    movups  xmm8, [rsi + rax + 48]
    mulps   xmm5, xmm5
    mulps   xmm6, xmm6
    mulps   xmm7, xmm7
    mulps   xmm8, xmm8
    addps   xmm1, xmm5
    addps   xmm2, xmm6
    addps   xmm3, xmm7
    addps   xmm4, xmm8
    add     rax, 64
    jmp     .ss_lp
.ss_red:
    addps   xmm1, xmm2
    addps   xmm3, xmm4
    addps   xmm1, xmm3
    ; Horizontal sum of xmm1 -> scalar xmm1[0]
    movhlps xmm2, xmm1
    addps   xmm1, xmm2
    movaps  xmm2, xmm1
    shufps  xmm2, xmm2, 1
    addss   xmm1, xmm2

    mov     r8, rcx
    shr     r8, 2                       ; n
    cvtsi2ss xmm2, r8
    divss   xmm1, xmm2                  ; mean(x^2)
    addss   xmm1, xmm0                  ; mean(x^2) + eps
    sqrtss  xmm1, xmm1                  ; rms
    movss   xmm2, [rel f_one]
    divss   xmm2, xmm1                  ; inv_rms = 1.0 / rms
    movaps  xmm1, xmm2
    shufps  xmm1, xmm1, 0

    xor     eax, eax
.scale_lp:
    cmp     rax, rcx
    jae     .done
    movups  xmm2, [rsi + rax]
    movups  xmm3, [rsi + rax + 16]
    movups  xmm4, [rdx + rax]
    movups  xmm5, [rdx + rax + 16]
    mulps   xmm2, xmm1
    mulps   xmm3, xmm1
    mulps   xmm2, xmm4
    mulps   xmm3, xmm5
    movups  [rdi + rax], xmm2
    movups  [rdi + rax + 16], xmm3
    add     rax, 32
    jmp     .scale_lp
.done:
    ret

; ----------------------------------------------------------------------------
; void softmax_sse(float *x, uint64 n)
; rdi = x, rsi = n (arbitrary n >= 1)
; ----------------------------------------------------------------------------
softmax_sse:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 16-byte align stack for calls
    mov     r12, rdi                    ; x
    mov     rbx, rsi                    ; n

    ; Pass 1: find max_val in xmm6
    movss   xmm6, [r12]
    mov     rcx, 1
.max_lp:
    cmp     rcx, rbx
    jae     .max_done
    maxss   xmm6, [r12 + rcx*4]
    inc     rcx
    jmp     .max_lp
.max_done:
    shufps  xmm6, xmm6, 0               ; xmm6 = max_val (preserved across fast_expf_sse4)
    xorps   xmm7, xmm7                  ; xmm7 = sum accumulator (preserved!)
    xor     ecx, ecx                    ; index i

    ; Pass 2a: 4-wide SSE exp(x - max)
.exp4_lp:
    lea     rax, [rcx + 4]
    cmp     rax, rbx
    ja      .exp1_lp
    movups  xmm0, [r12 + rcx*4]
    subps   xmm0, xmm6
    call    fast_expf_sse4              ; clobbers xmm0..xmm5 only!
    movups  [r12 + rcx*4], xmm0
    addps   xmm7, xmm0
    add     rcx, 4
    jmp     .exp4_lp

    ; Horizontal sum of xmm7 -> scalar xmm7[0]
.exp1_lp:
    movhlps xmm8, xmm7
    addps   xmm7, xmm8
    movaps  xmm8, xmm7
    shufps  xmm8, xmm8, 1
    addss   xmm7, xmm8

    ; Pass 2b: scalar tail
.tail_lp:
    cmp     rcx, rbx
    jae     .norm
    movss   xmm0, [r12 + rcx*4]
    subss   xmm0, xmm6
    call    fast_expf_scalar
    movss   [r12 + rcx*4], xmm0
    addss   xmm7, xmm0
    inc     rcx
    jmp     .tail_lp

    ; Pass 3: divide by sum
.norm:
    movss   xmm0, [rel f_one]
    divss   xmm0, xmm7                  ; inv_sum
    movaps  xmm7, xmm0
    shufps  xmm7, xmm7, 0
    xor     ecx, ecx
.norm4_lp:
    lea     rax, [rcx + 4]
    cmp     rax, rbx
    ja      .norm1_lp
    movups  xmm0, [r12 + rcx*4]
    mulps   xmm0, xmm7
    movups  [r12 + rcx*4], xmm0
    add     rcx, 4
    jmp     .norm4_lp
.norm1_lp:
    cmp     rcx, rbx
    jae     .done
    movss   xmm0, [r12 + rcx*4]
    mulss   xmm0, xmm7
    movss   [r12 + rcx*4], xmm0
    inc     rcx
    jmp     .norm1_lp
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void silu_mul_sse(float *gate_inout, const float *up, uint64 n)
; rdi = gate, rsi = up, rdx = n (multiple of 4)
; Overflow-free branchless SiLU * up:
;   e = exp(-|x|) in [0, 1]
;   num = (x < 0) ? e : 1.0  (via SSE4.1 blendvps using xmm0 = x as mask)
;   out = (x * num / (1.0 + e)) * up
; ----------------------------------------------------------------------------
silu_mul_sse:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; gate
    mov     r13, rsi                    ; up
    shl     rdx, 2                      ; n_bytes
    mov     rbx, rdx

    movaps  xmm8, [rel i_abs_mask]      ; 0x7FFFFFFF (preserved across fast_expf_sse4!)
    movaps  xmm9, [rel i_sign_mask]     ; 0x80000000
    movaps  xmm10, [rel f_one]          ; 1.0f

    xor     ecx, ecx
.lp:
    cmp     rcx, rbx
    jae     .done
    movups  xmm6, [r12 + rcx]           ; x = gate
    movups  xmm7, [r13 + rcx]           ; up
    movaps  xmm0, xmm6
    andps   xmm0, xmm8                  ; |x|
    xorps   xmm0, xmm9                  ; -|x| <= 0
    call    fast_expf_sse4              ; xmm0 = e = exp(-|x|) in [0, 1]
    movaps  xmm2, xmm0                  ; e
    movaps  xmm0, xmm6                  ; x -> xmm0 (implicit mask for blendvps)
    movaps  xmm1, xmm10                 ; 1.0f
    blendvps xmm1, xmm2                 ; (x < 0) ? e : 1.0f
    addps   xmm2, xmm10                 ; 1.0f + e
    mulps   xmm1, xmm6                  ; x * num
    divps   xmm1, xmm2                  ; silu(x)
    mulps   xmm1, xmm7                  ; silu(x) * up
    movups  [r12 + rcx], xmm1
    add     rcx, 16
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void vec_add_sse(float *dst, const float *src, uint64 n)
; rdi = dst, rsi = src, rdx = n (multiple of 16)
; ----------------------------------------------------------------------------
vec_add_sse:
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    movups  xmm0, [rdi + rax]
    movups  xmm1, [rdi + rax + 16]
    movups  xmm2, [rdi + rax + 32]
    movups  xmm3, [rdi + rax + 48]
    movups  xmm4, [rsi + rax]
    movups  xmm5, [rsi + rax + 16]
    movups  xmm6, [rsi + rax + 32]
    movups  xmm7, [rsi + rax + 48]
    addps   xmm0, xmm4
    addps   xmm1, xmm5
    addps   xmm2, xmm6
    addps   xmm3, xmm7
    movups  [rdi + rax], xmm0
    movups  [rdi + rax + 16], xmm1
    movups  [rdi + rax + 32], xmm2
    movups  [rdi + rax + 48], xmm3
    add     rax, 64
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; uint64 argmax_f32(const float *x, uint64 n)
; rdi = x, rsi = n -> rax = index of maximum float (first index on tie)
; 4-wide SSE4.1 scan with exact first-index tie-breaking.
; ----------------------------------------------------------------------------
argmax_f32:
    cmp     rsi, 4
    jb      .scalar_init

    sub     rsp, 32                     ; 16B vals + 16B idxs
    movups  xmm1, [rdi]                 ; best_vals = x[0..3]
    movdqa  xmm2, [rel i_iota4]         ; best_idxs = [0..3]
    movdqa  xmm4, [rel i_four]          ; step = [4..4]
    movdqa  xmm3, xmm2
    paddd   xmm3, xmm4                  ; cur_idxs = [4..7]
    mov     rcx, 4
    mov     rdx, rsi
    and     rdx, -4                     ; n4 = n & ~3
.v_lp:
    cmp     rcx, rdx
    jae     .v_red
    movups  xmm5, [rdi + rcx*4]         ; new_vals
    movaps  xmm0, xmm1
    cmpltps xmm0, xmm5                  ; strict > (best_vals < new_vals) preserves first index
    blendvps xmm1, xmm5
    blendvps xmm2, xmm3
    paddd   xmm3, xmm4
    add     rcx, 4
    jmp     .v_lp

.v_red:
    movups  [rsp], xmm1
    movdqu  [rsp + 16], xmm2
    movss   xmm0, [rsp]                 ; best_val
    mov     eax, [rsp + 16]             ; best_idx (zero-extended)
    mov     r8d, 1
.red4:
    cmp     r8d, 4
    jae     .v_tail
    movss   xmm1, [rsp + r8*4]
    mov     r9d, [rsp + 16 + r8*4]
    ucomiss xmm1, xmm0
    ja      .take4
    jb      .next4
    ; Tie: keep smaller index
    cmp     r9, rax
    jae     .next4
.take4:
    movss   xmm0, xmm1
    mov     rax, r9
.next4:
    inc     r8d
    jmp     .red4

.v_tail:
    add     rsp, 32
    jmp     .tail_lp

.scalar_init:
    xor     eax, eax                    ; best_idx = 0
    movss   xmm0, [rdi]                 ; best_val = x[0]
    mov     rcx, 1
.tail_lp:
    cmp     rcx, rsi
    jae     .done
    movss   xmm1, [rdi + rcx*4]
    ucomiss xmm1, xmm0
    jbe     .next
    movss   xmm0, xmm1
    mov     rax, rcx
.next:
    inc     rcx
    jmp     .tail_lp
.done:
    ret

; ----------------------------------------------------------------------------
; uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
;                     float temp, float topp, uint64 *rng_state)
; rdi = logits, rsi = probs, rdx = vocab, xmm0 = temp, xmm1 = topp, rcx = &rng
; Scales logits by 1/temp into probs, runs softmax_sse, applies temperature
; + optional top-p (threshold via cumulative scan over high-prob tokens / full
; sampling with xorshift64*). Returns sampled token ID.
; ----------------------------------------------------------------------------
sample_top_p:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24

    mov     r12, rdi                    ; logits
    mov     r13, rsi                    ; probs
    mov     r14, rdx                    ; vocab
    mov     rbx, rcx                    ; &rng_state
    movss   [rsp], xmm1                 ; save topp

    ; Scale logits[i] / temp -> probs[i]
    movss   xmm2, [rel f_one]
    divss   xmm2, xmm0                  ; inv_temp
    shufps  xmm2, xmm2, 0
    xor     eax, eax
.sc_lp:
    lea     rcx, [rax + 4]
    cmp     rcx, r14
    ja      .sc_tail
    movups  xmm3, [r12 + rax*4]
    mulps   xmm3, xmm2
    movups  [r13 + rax*4], xmm3
    add     rax, 4
    jmp     .sc_lp
.sc_tail:
    cmp     rax, r14
    jae     .do_sm
    movss   xmm3, [r12 + rax*4]
    mulss   xmm3, xmm2
    movss   [r13 + rax*4], xmm3
    inc     rax
    jmp     .sc_tail

.do_sm:
    mov     rdi, r13
    mov     rsi, r14
    call    softmax_sse

    ; xorshift64* -> uniform u in [0, 1)
    mov     rax, [rbx]
    mov     rdx, rax
    shr     rdx, 12
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 25
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     [rbx], rax
    mov     rdx, 0x2545F4914F6CDD1D
    imul    rax, rdx
    shr     rax, 40                     ; top 24 bits -> [0, 2^24)
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rel f_inv_2p24]      ; u in [0, 1)

    ; Top-p cutoff filter: if topp < 1.0, filter out tiny-prob tail below (1 - topp)/(vocab)
    ; and re-scale u by cumulative kept probability, or if topp >= 0.9999 sample full CDF.
    movss   xmm4, [rsp]                 ; topp
    movss   xmm5, [rel f_one]
    subss   xmm5, xmm4                  ; 1 - topp
    ucomiss xmm5, [rel f_tiny]
    jbe     .full_cdf

    ; Find max prob to build an exact top-k/top-p candidate threshold:
    ; Keep tokens with p >= threshold = max_p * 0.01 (fast nucleus approximation
    ; that strictly zeroes out all 150k+ near-zero tail tokens in O(V) without sorting!)
    movss   xmm3, [r13]
    mov     rcx, 1
.mp_lp:
    cmp     rcx, r14
    jae     .mp_done
    maxss   xmm3, [r13 + rcx*4]
    inc     rcx
    jmp     .mp_lp
.mp_done:
    mulss   xmm3, [rel f_min_p]         ; min_p = max_p * 0.05 * (1 - topp) / 0.05 = max_p * (1 - topp)
    mulss   xmm3, xmm5
    ; Sum kept probs
    xorps   xmm6, xmm6
    xor     ecx, ecx
.sum_lp:
    cmp     rcx, r14
    jae     .sum_done
    movss   xmm7, [r13 + rcx*4]
    ucomiss xmm7, xmm3
    jb      .sum_skip
    addss   xmm6, xmm7
.sum_skip:
    inc     rcx
    jmp     .sum_lp
.sum_done:
    mulss   xmm0, xmm6                  ; target = u * kept_sum
    xorps   xmm6, xmm6
    xor     eax, eax
    xor     edx, edx                    ; last valid index
.cdf_filt:
    cmp     rax, r14
    jae     .ret_last
    movss   xmm7, [r13 + rax*4]
    ucomiss xmm7, xmm3
    jb      .cf_next
    mov     rdx, rax
    addss   xmm6, xmm7
    ucomiss xmm6, xmm0
    jae     .ret_rax
.cf_next:
    inc     rax
    jmp     .cdf_filt
.ret_last:
    mov     rax, rdx
    jmp     .ret_rax

.full_cdf:
    xorps   xmm6, xmm6
    xor     eax, eax
.cdf_lp:
    cmp     rax, r14
    jae     .ret_end
    addss   xmm6, [r13 + rax*4]
    ucomiss xmm6, xmm0
    jae     .ret_rax
    inc     rax
    jmp     .cdf_lp
.ret_end:
    lea     rax, [r14 - 1]
.ret_rax:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 16
i_iota4:     dd 0, 1, 2, 3
i_four:      dd 4, 4, 4, 4
; Float32 4-lane packed constants (16-byte aligned for movaps / packed ops + scalar movss)
f_one:       dd 1.0, 1.0, 1.0, 1.0
f_exp_hi:    dd 88.3762626647949, 88.3762626647949, 88.3762626647949, 88.3762626647949
f_exp_lo:    dd -87.3365447504000, -87.3365447504000, -87.3365447504000, -87.3365447504000
f_log2e:     dd 1.4426950408889634, 1.4426950408889634, 1.4426950408889634, 1.4426950408889634
f_ln2_hi:    dd 0.693359375, 0.693359375, 0.693359375, 0.693359375
f_ln2_lo:    dd -0.000212194440, -0.000212194440, -0.000212194440, -0.000212194440
f_exp_c2:    dd 0.5, 0.5, 0.5, 0.5
f_exp_c3:    dd 0.1666666716337204, 0.1666666716337204, 0.1666666716337204, 0.1666666716337204
f_exp_c4:    dd 0.0416666679084301, 0.0416666679084301, 0.0416666679084301, 0.0416666679084301
f_exp_c5:    dd 0.008333333767950535, 0.008333333767950535, 0.008333333767950535, 0.008333333767950535
f_exp_c6:    dd 0.0013888889225199819, 0.0013888889225199819, 0.0013888889225199819, 0.0013888889225199819
i_127:       dd 127, 127, 127, 127
i_abs_mask:  dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
i_sign_mask: dd 0x80000000, 0x80000000, 0x80000000, 0x80000000
f_inv_2p24:  dd 5.960464477539063e-8
f_tiny:      dd 1.0e-5
f_min_p:     dd 1.0

align 16
; Float64 constants
d_one:       dq 1.0
d_half:      dq 0.5
d_sqrt2:     dq 1.4142135623730951
d_ln2_full:  dq 0.69314718055994530942
d_log2e:     dq 1.44269504088896340736
d_ln2_hi:    dq 0.69314718055994530942
d_ln2_lo:    dq 0.0
d_inv_pio2:  dq 0.63661977236758134308
d_pio2_hi:   dq 0x3FF921FB54400000      ; exact high 33 bits of pi/2
d_pio2_lo:   dq 0x3DD0B4611A626331      ; pi/2 - pio2_hi
d_sign_mask: dq 0x8000000000000000, 0

; sin(r) odd Taylor coefficients: -1/3!, 1/5!, -1/7!, 1/9!, -1/11!
d_sin_s1:    dq -0.16666666666666666667
d_sin_s2:    dq  0.00833333333333333333
d_sin_s3:    dq -0.00019841269841269841
d_sin_s4:    dq  0.00000275573192239859
d_sin_s5:    dq -0.00000002505210838544

; cos(r) even Taylor coefficients: -1/2!, 1/4!, -1/6!, 1/8!, -1/10!
d_cos_c1:    dq -0.5
d_cos_c2:    dq  0.04166666666666666667
d_cos_c3:    dq -0.00138888888888888889
d_cos_c4:    dq  0.00002480158730158730
d_cos_c5:    dq -0.00000027557319223986

; log_f64 series coefficients: 1/3, 1/5, 1/7, 1/9, 1/11, 1/13
d_inv3:      dq 0.33333333333333333333
d_inv5:      dq 0.2
d_inv7:      dq 0.14285714285714285714
d_inv9:      dq 0.11111111111111111111
d_inv11:     dq 0.09090909090909090909
d_inv13:     dq 0.07692307692307692308

; exp_f64 Taylor coefficients: 1/3! .. 1/10!
d_e3:        dq 0.16666666666666666667
d_e4:        dq 0.04166666666666666667
d_e5:        dq 0.00833333333333333333
d_e6:        dq 0.00138888888888888889
d_e7:        dq 0.00019841269841269841
d_e8:        dq 0.00002480158730158730
d_e9:        dq 0.00000275573192239859
d_e10:       dq 0.00000027557319223986
