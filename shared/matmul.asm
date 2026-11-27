; ============================================================================
; matmul.asm — High-throughput SSE2 + SSSE3 + SSE4.1 Q8_0 matmul kernels (zero libc)
;
; Target ISA: x86-64 + SSE2 + SSSE3 + SSE4.1 (Intel Celeron N4120 / Goldmont Plus)
; Zero AVX / VEX / FMA / F16C / XSAVE instructions.
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 SSSE3 (pabsb + psignb +
;                        pmaddubsw + pmaddwd + cvtdq2ps + mulps + addps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 SSE4.1 exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_sse       : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_sse     : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global dot_f32_sse
global saxpy_f32_sse

; ----------------------------------------------------------------------------
; uint32 fp16_to_fp32_eax(uint16 h in ax) -> eax = IEEE-754 fp32 bits
; Software IEEE-754 binary16 -> binary32 converter (no F16C).
; Handles normal, subnormal, +-0.0, +-Inf, NaN.
; Clobbers ONLY eax, ecx, edx (and flags). Preserves all other GPRs & XMMs.
; ----------------------------------------------------------------------------
fp16_to_fp32_eax:
    movzx   eax, ax
    mov     edx, eax
    and     edx, 0x8000
    shl     edx, 16                     ; edx = sign = (h & 0x8000) << 16
    mov     ecx, eax
    shr     ecx, 10
    and     ecx, 0x1F                   ; ecx = exp = (h >> 10) & 0x1F
    and     eax, 0x03FF                 ; eax = mant = h & 0x03FF
    test    ecx, ecx
    jz      .f16_exp0
    cmp     ecx, 31
    je      .f16_inf_nan
    ; Normal: sign | ((exp + 112) << 23) | (mant << 13)
    add     ecx, 112
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    ret
.f16_exp0:
    test    eax, eax
    jz      .f16_zero
    ; Subnormal (mant != 0): bsr ecx, eax -> b in 0..9; shift = 23 - b; exp = 103 + b = 126 - shift
    bsr     ecx, eax
    neg     ecx
    add     ecx, 23
    shl     eax, cl
    and     eax, 0x007FE000             ; mask off implicit bit at bit 23
    neg     ecx
    add     ecx, 126
    shl     ecx, 23
    or      eax, ecx
    or      eax, edx
    ret
.f16_zero:
    mov     eax, edx
    ret
.f16_inf_nan:
    shl     eax, 13
    or      eax, 0x7F800000
    or      eax, edx
    ret

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     r10, rdx
    shr     r10, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     r9d, r9d                    ; b = 0
.lp:
    cmp     r9, r10
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    movss   xmm4, [r8 + r9*4]           ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   eax, word [r8 + r9*2]       ; v2 fp16 scale[b]
    call    fp16_to_fp32_eax            ; clobbers eax, ecx, edx only
    movd    xmm4, eax
.sc_ok:
    shufps  xmm4, xmm4, 0               ; broadcast scale across 4 lanes
    mov     rax, r9
    shl     rax, 5                      ; q_off = b * 32
    mov     rdx, r9
    shl     rdx, 7                      ; out_off = b * 128

    ; First 16 elements (+0..+15 -> out +0..+63)
    pmovsxbd xmm0, dword [rdi + rax]
    pmovsxbd xmm1, dword [rdi + rax + 4]
    pmovsxbd xmm2, dword [rdi + rax + 8]
    pmovsxbd xmm3, dword [rdi + rax + 12]
    cvtdq2ps xmm0, xmm0
    cvtdq2ps xmm1, xmm1
    cvtdq2ps xmm2, xmm2
    cvtdq2ps xmm3, xmm3
    mulps   xmm0, xmm4
    mulps   xmm1, xmm4
    mulps   xmm2, xmm4
    mulps   xmm3, xmm4
    movups  [rsi + rdx], xmm0
    movups  [rsi + rdx + 16], xmm1
    movups  [rsi + rdx + 32], xmm2
    movups  [rsi + rdx + 48], xmm3

    ; Second 16 elements (+16..+31 -> out +64..+127)
    pmovsxbd xmm0, dword [rdi + rax + 16]
    pmovsxbd xmm1, dword [rdi + rax + 20]
    pmovsxbd xmm2, dword [rdi + rax + 24]
    pmovsxbd xmm3, dword [rdi + rax + 28]
    cvtdq2ps xmm0, xmm0
    cvtdq2ps xmm1, xmm1
    cvtdq2ps xmm2, xmm2
    cvtdq2ps xmm3, xmm3
    mulps   xmm0, xmm4
    mulps   xmm1, xmm4
    mulps   xmm2, xmm4
    mulps   xmm3, xmm4
    movups  [rsi + rdx + 64], xmm0
    movups  [rsi + rdx + 80], xmm1
    movups  [rsi + rdx + 96], xmm2
    movups  [rsi + rdx + 112], xmm3

    inc     r9
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (64-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32
    lea     r9, [rel q8_xq]
    lea     r10, [rel q8_xs]

    movaps  xmm12, [rel q8_abs_mask_4]
    movss   xmm13, [rel q8_inv_127]
    movss   xmm14, [rel q8_f127]
    xorps   xmm15, xmm15
    movdqa  xmm10, [rel q8_min_i8_16]

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    movups  xmm0, [rdi + r8]
    movups  xmm1, [rdi + r8 + 16]
    movups  xmm2, [rdi + r8 + 32]
    movups  xmm3, [rdi + r8 + 48]
    movups  xmm4, [rdi + r8 + 64]
    movups  xmm5, [rdi + r8 + 80]
    movups  xmm6, [rdi + r8 + 96]
    movups  xmm7, [rdi + r8 + 112]

    movaps  xmm8, xmm0
    andps   xmm8, xmm12
    movaps  xmm9, xmm1
    andps   xmm9, xmm12
    maxps   xmm8, xmm9

    movaps  xmm9, xmm2
    andps   xmm9, xmm12
    movaps  xmm11, xmm3
    andps   xmm11, xmm12
    maxps   xmm9, xmm11
    maxps   xmm8, xmm9

    movaps  xmm9, xmm4
    andps   xmm9, xmm12
    movaps  xmm11, xmm5
    andps   xmm11, xmm12
    maxps   xmm9, xmm11
    maxps   xmm8, xmm9

    movaps  xmm9, xmm6
    andps   xmm9, xmm12
    movaps  xmm11, xmm7
    andps   xmm11, xmm12
    maxps   xmm9, xmm11
    maxps   xmm8, xmm9

    movhlps xmm9, xmm8
    maxps   xmm8, xmm9
    movaps  xmm9, xmm8
    shufps  xmm9, xmm9, 0x01
    maxss   xmm8, xmm9                  ; xmm8[0] = max_abs

    movaps  xmm9, xmm8
    mulss   xmm9, xmm13                 ; scale_x = max_abs / 127.0f
    movss   [r10 + rax*4], xmm9

    xorps   xmm11, xmm11                ; inv_scale = 0.0f if max_abs == 0
    ucomiss xmm8, xmm15
    jbe     .qinv_ok
    movss   xmm11, xmm14
    divss   xmm11, xmm8                 ; inv_scale = 127.0f / max_abs
.qinv_ok:
    shufps  xmm11, xmm11, 0             ; broadcast inv_scale

    mulps   xmm0, xmm11
    mulps   xmm1, xmm11
    mulps   xmm2, xmm11
    mulps   xmm3, xmm11
    mulps   xmm4, xmm11
    mulps   xmm5, xmm11
    mulps   xmm6, xmm11
    mulps   xmm7, xmm11

    cvtps2dq xmm0, xmm0
    cvtps2dq xmm1, xmm1
    cvtps2dq xmm2, xmm2
    cvtps2dq xmm3, xmm3
    cvtps2dq xmm4, xmm4
    cvtps2dq xmm5, xmm5
    cvtps2dq xmm6, xmm6
    cvtps2dq xmm7, xmm7

    packssdw xmm0, xmm1
    packssdw xmm2, xmm3
    packsswb xmm0, xmm2                 ; linear bytes [0..15]

    packssdw xmm4, xmm5
    packssdw xmm6, xmm7
    packsswb xmm4, xmm6                 ; linear bytes [16..31]

    pmaxsb  xmm0, xmm10                 ; clamp >= -127 (prevents -128 overflow)
    pmaxsb  xmm4, xmm10

    movdqa  [r9 + rdx], xmm0
    movdqa  [r9 + rdx + 16], xmm4

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

; Macro: 1-row x 1-block (32 bytes = 2x 16B halves) INT8xINT8 SSSE3 body.
; Args: %1 = weight/xq byte offset (0, 32, 64, 96)
;       %2 = scale lane shuffle imm (0x00, 0x55, 0xAA, 0xFF)
;       %3 = accumulator xmm register (xmm0..xmm3)
; Inputs:
;   rdi = w (current row), r11 = q8_xq, rbx = base byte offset
;   xmm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3]
;   xmm15 = 8x int16(1)
; Clobbers: xmm4..xmm8
%macro INT8_1ROW_1BLK 3
    movdqa    xmm4, [r11 + rbx + %1]
    pabsb     xmm5, xmm4                ; |q_x| (unsigned)
    movdqu    xmm6, [rdi + rbx + %1]
    psignb    xmm6, xmm4                ; q_w * sign(q_x) (signed)
    pmaddubsw xmm5, xmm6                ; 8x int16 partial sums
    pmaddwd   xmm5, xmm15               ; 4x int32

    movdqa    xmm4, [r11 + rbx + %1 + 16]
    pabsb     xmm7, xmm4
    movdqu    xmm6, [rdi + rbx + %1 + 16]
    psignb    xmm6, xmm4
    pmaddubsw xmm7, xmm6
    pmaddwd   xmm7, xmm15

    paddd     xmm5, xmm7                ; 4x int32 sum across all 32 bytes
    cvtdq2ps  xmm5, xmm5
    movaps    xmm8, xmm12
    shufps    xmm8, xmm8, %2
    mulps     xmm5, xmm8
    addps     %3,   xmm5
%endmacro

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 SSSE3 body.
; Preconditions:
;   rdi = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   xmm0..xmm3 = 4 independent f32 accumulators
;   xmm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3]
;   xmm15 = 8x int16(1)
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

    INT8_1ROW_1BLK 0,  0x00, xmm0
    INT8_1ROW_1BLK 32, 0x55, xmm1
    INT8_1ROW_1BLK 64, 0xAA, xmm2
    INT8_1ROW_1BLK 96, 0xFF, xmm3
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled SSE2 + SSSE3
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators hide addps latency
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     r10, [rdx + r8 * 4]         ; r10 = out_ptr = out + r0 * 4
    movdqa  xmm15, [rel q8_one16_8]     ; 8x int16(1)
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; Note: rdi = w_cur, r10 = out_ptr (rax, rcx, rdx free)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rdi, rax                    ; rdi = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rdi + r14]            ; r12 = w_next
    lea     r8,  [rdi + r15]            ; r8  = s_cur (fp32)

    xorps   xmm0, xmm0
    xorps   xmm1, xmm1
    xorps   xmm2, xmm2
    xorps   xmm3, xmm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      .tail_f32

align 16
.blk4_f32:
    movups  xmm12, [r8 + r9]            ; 4x fp32 scale_w
    mulps   xmm12, [rbp + r9]           ; * 4x fp32 scale_x

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32

.tail_f32:
    cmp     rbx, r15
    jae     .red_f32
    movdqa    xmm4, [r11 + rbx]
    pabsb     xmm5, xmm4
    movdqu    xmm6, [rdi + rbx]
    psignb    xmm6, xmm4
    pmaddubsw xmm5, xmm6
    pmaddwd   xmm5, xmm15
    movdqa    xmm4, [r11 + rbx + 16]
    pabsb     xmm7, xmm4
    movdqu    xmm6, [rdi + rbx + 16]
    psignb    xmm6, xmm4
    pmaddubsw xmm7, xmm6
    pmaddwd   xmm7, xmm15
    paddd     xmm5, xmm7
    cvtdq2ps  xmm5, xmm5
    movss     xmm8, [r8 + r9]
    mulss     xmm8, [rbp + r9]
    shufps    xmm8, xmm8, 0
    mulps     xmm5, xmm8
    addps     xmm0, xmm5
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32

.red_f32:
    addps   xmm0, xmm1
    addps   xmm2, xmm3
    addps   xmm0, xmm2
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    movss   [r10], xmm0
    add     r10, 4
    mov     rdi, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; Note: rdi = w_cur, r10 = out_ptr; rax, rcx, rdx are free for fp16_to_fp32_eax
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rdi, rax                    ; rdi = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rdi + r14]            ; r12 = w_next
    lea     r8,  [rdi + r15]            ; r8  = s_cur (fp16)

    xorps   xmm0, xmm0
    xorps   xmm1, xmm1
    xorps   xmm2, xmm2
    xorps   xmm3, xmm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      .tail_f16

align 16
.blk4_f16:
    movzx      eax, word [r8 + r9]
    call       fp16_to_fp32_eax
    movd       xmm12, eax
    movzx      eax, word [r8 + r9 + 2]
    call       fp16_to_fp32_eax
    movd       xmm13, eax
    punpckldq  xmm12, xmm13
    movzx      eax, word [r8 + r9 + 4]
    call       fp16_to_fp32_eax
    movd       xmm14, eax
    movzx      eax, word [r8 + r9 + 6]
    call       fp16_to_fp32_eax
    movd       xmm13, eax
    punpckldq  xmm14, xmm13
    punpcklqdq xmm12, xmm14             ; xmm12 = 4x fp32 scale_w
    mulps      xmm12, [rbp + r9*2]      ; * 4x fp32 scale_x

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16

.tail_f16:
    cmp     rbx, r15
    jae     .red_f16
    movdqa    xmm4, [r11 + rbx]
    pabsb     xmm5, xmm4
    movdqu    xmm6, [rdi + rbx]
    psignb    xmm6, xmm4
    pmaddubsw xmm5, xmm6
    pmaddwd   xmm5, xmm15
    movdqa    xmm4, [r11 + rbx + 16]
    pabsb     xmm7, xmm4
    movdqu    xmm6, [rdi + rbx + 16]
    psignb    xmm6, xmm4
    pmaddubsw xmm7, xmm6
    pmaddwd   xmm7, xmm15
    paddd     xmm5, xmm7
    cvtdq2ps  xmm5, xmm5
    movzx     eax, word [r8 + r9]
    call      fp16_to_fp32_eax
    movd      xmm8, eax
    mulss     xmm8, [rbp + r9*2]
    shufps    xmm8, xmm8, 0
    mulps     xmm5, xmm8
    addps     xmm0, xmm5
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16

.red_f16:
    addps   xmm0, xmm1
    addps   xmm2, xmm3
    addps   xmm0, xmm2
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    movss   [r10], xmm0
    add     r10, 4
    mov     rdi, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%else
; Macro: 4-row x 8-float SSE4.1 body for FAST_Q8=0 legacy path.
; %1 = weight byte offset (0, 8, 16, 24)
; %2 = x byte offset (0, 32, 64, 96)
; %3 = 1 for first sub-step (movaps to init xmm6..xmm9), 0 for accumulate (addps)
%macro LEGACY_4ROW_8F 3
    movups   xmm4, [r11 + r12 + %2]
    movups   xmm5, [r11 + r12 + %2 + 16]

    pmovsxbd xmm10, dword [rax + r13 + %1]
    pmovsxbd xmm11, dword [rax + r13 + %1 + 4]
    cvtdq2ps xmm10, xmm10
    cvtdq2ps xmm11, xmm11
    mulps    xmm10, xmm4
    mulps    xmm11, xmm5
    pmovsxbd xmm12, dword [rcx + r13 + %1]
    pmovsxbd xmm13, dword [rcx + r13 + %1 + 4]
    cvtdq2ps xmm12, xmm12
    cvtdq2ps xmm13, xmm13
    mulps    xmm12, xmm4
    mulps    xmm13, xmm5
%if %3
    movaps   xmm6, xmm10
    addps    xmm6, xmm11
    movaps   xmm7, xmm12
    addps    xmm7, xmm13
%else
    addps    xmm6, xmm10
    addps    xmm6, xmm11
    addps    xmm7, xmm12
    addps    xmm7, xmm13
%endif

    pmovsxbd xmm10, dword [rdx + r13 + %1]
    pmovsxbd xmm11, dword [rdx + r13 + %1 + 4]
    cvtdq2ps xmm10, xmm10
    cvtdq2ps xmm11, xmm11
    mulps    xmm10, xmm4
    mulps    xmm11, xmm5
    pmovsxbd xmm12, dword [rsi + r13 + %1]
    pmovsxbd xmm13, dword [rsi + r13 + %1 + 4]
    cvtdq2ps xmm12, xmm12
    cvtdq2ps xmm13, xmm13
    mulps    xmm12, xmm4
    mulps    xmm13, xmm5
%if %3
    movaps   xmm8, xmm10
    addps    xmm8, xmm11
    movaps   xmm9, xmm12
    addps    xmm9, xmm13
%else
    addps    xmm8, xmm10
    addps    xmm8, xmm11
    addps    xmm9, xmm12
    addps    xmm9, xmm13
%endif
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled SSE4.1 Q8_0 x FP32 matmul.
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes(48) + 56 + ret(8) = 112 (16B aligned)
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    xorps   xmm0, xmm0
    xorps   xmm1, xmm1
    xorps   xmm2, xmm2
    xorps   xmm3, xmm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    LEGACY_4ROW_8F 0,  0,  1
    LEGACY_4ROW_8F 8,  32, 0
    LEGACY_4ROW_8F 16, 64, 0
    LEGACY_4ROW_8F 24, 96, 0

    test    ebp, ebp
    jnz     .s03_f16
    movss   xmm10, dword [rdi + r14*4]
    movss   xmm11, dword [r8  + r14*4]
    movss   xmm12, dword [r9  + r14*4]
    movss   xmm13, dword [r10 + r14*4]
    jmp     .s03_ok
.s03_f16:
    push    rax
    push    rcx
    push    rdx
    movzx   eax, word [rdi + r14*2]
    call    fp16_to_fp32_eax
    movd    xmm10, eax
    movzx   eax, word [r8 + r14*2]
    call    fp16_to_fp32_eax
    movd    xmm11, eax
    movzx   eax, word [r9 + r14*2]
    call    fp16_to_fp32_eax
    movd    xmm12, eax
    movzx   eax, word [r10 + r14*2]
    call    fp16_to_fp32_eax
    movd    xmm13, eax
    pop     rdx
    pop     rcx
    pop     rax
.s03_ok:
    shufps  xmm10, xmm10, 0
    shufps  xmm11, xmm11, 0
    shufps  xmm12, xmm12, 0
    shufps  xmm13, xmm13, 0
    mulps   xmm6, xmm10
    mulps   xmm7, xmm11
    mulps   xmm8, xmm12
    mulps   xmm9, xmm13
    addps   xmm0, xmm6
    addps   xmm1, xmm7
    addps   xmm2, xmm8
    addps   xmm3, xmm9

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    ; 4x4 SSE2 horizontal reduction of xmm0..xmm3 -> [sum0, sum1, sum2, sum3] in xmm0
    movaps   xmm4, xmm0
    unpcklps xmm0, xmm1
    unpckhps xmm4, xmm1
    movaps   xmm5, xmm2
    unpcklps xmm2, xmm3
    unpckhps xmm5, xmm3
    movaps   xmm1, xmm0
    movlhps  xmm0, xmm2
    shufps   xmm1, xmm2, 0xEE
    movaps   xmm3, xmm4
    movlhps  xmm4, xmm5
    shufps   xmm3, xmm5, 0xEE
    addps    xmm0, xmm1
    addps    xmm4, xmm3
    addps    xmm0, xmm4

    mov     rax, [rsp + 0]
    movups  [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rbx, [rsp + 32]             ; w_cur (leaves rax, rcx, rdx free)
    lea     rdi, [rbx + r15]            ; s_cur
    xorps   xmm0, xmm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    pmovsxbd xmm8,  dword [rbx + r13]
    pmovsxbd xmm9,  dword [rbx + r13 + 4]
    pmovsxbd xmm10, dword [rbx + r13 + 8]
    pmovsxbd xmm11, dword [rbx + r13 + 12]
    cvtdq2ps xmm8,  xmm8
    cvtdq2ps xmm9,  xmm9
    cvtdq2ps xmm10, xmm10
    cvtdq2ps xmm11, xmm11
    movups   xmm4,  [r11 + r12]
    movups   xmm5,  [r11 + r12 + 16]
    movups   xmm6,  [r11 + r12 + 32]
    movups   xmm7,  [r11 + r12 + 48]
    mulps    xmm8,  xmm4
    mulps    xmm9,  xmm5
    mulps    xmm10, xmm6
    mulps    xmm11, xmm7
    addps    xmm8,  xmm9
    addps    xmm10, xmm11
    addps    xmm8,  xmm10

    pmovsxbd xmm9,  dword [rbx + r13 + 16]
    pmovsxbd xmm10, dword [rbx + r13 + 20]
    pmovsxbd xmm11, dword [rbx + r13 + 24]
    pmovsxbd xmm12, dword [rbx + r13 + 28]
    cvtdq2ps xmm9,  xmm9
    cvtdq2ps xmm10, xmm10
    cvtdq2ps xmm11, xmm11
    cvtdq2ps xmm12, xmm12
    movups   xmm4,  [r11 + r12 + 64]
    movups   xmm5,  [r11 + r12 + 80]
    movups   xmm6,  [r11 + r12 + 96]
    movups   xmm7,  [r11 + r12 + 112]
    mulps    xmm9,  xmm4
    mulps    xmm10, xmm5
    mulps    xmm11, xmm6
    mulps    xmm12, xmm7
    addps    xmm9,  xmm10
    addps    xmm11, xmm12
    addps    xmm9,  xmm11
    addps    xmm8,  xmm9

    test    ebp, ebp
    jnz     .s1_f16
    movss   xmm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   eax, word [rdi + r14*2]
    call    fp16_to_fp32_eax
    movd    xmm12, eax
.s1_ok:
    shufps  xmm12, xmm12, 0
    mulps   xmm8, xmm12
    addps   xmm0, xmm8

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    mov     rax, [rsp + 0]
    movss   [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_sse(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128; safe for any n)
; ----------------------------------------------------------------------------
dot_f32_sse:
    xorps   xmm0, xmm0
    xorps   xmm1, xmm1
    xorps   xmm2, xmm2
    xorps   xmm3, xmm3
    shl     rdx, 2
    mov     rcx, rdx
    and     rcx, -64
    xor     eax, eax
.lp:
    cmp     rax, rcx
    jae     .red
    movups  xmm4,  [rdi + rax]
    movups  xmm5,  [rdi + rax + 16]
    movups  xmm6,  [rdi + rax + 32]
    movups  xmm7,  [rdi + rax + 48]
    movups  xmm8,  [rsi + rax]
    movups  xmm9,  [rsi + rax + 16]
    movups  xmm10, [rsi + rax + 32]
    movups  xmm11, [rsi + rax + 48]
    mulps   xmm4,  xmm8
    mulps   xmm5,  xmm9
    mulps   xmm6,  xmm10
    mulps   xmm7,  xmm11
    addps   xmm0,  xmm4
    addps   xmm1,  xmm5
    addps   xmm2,  xmm6
    addps   xmm3,  xmm7
    add     rax, 64
    jmp     .lp
.red:
    addps   xmm0, xmm1
    addps   xmm2, xmm3
    addps   xmm0, xmm2
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
.tail:
    cmp     rax, rdx
    jae     .done
    movss   xmm4, [rdi + rax]
    mulss   xmm4, [rsi + rax]
    addss   xmm0, xmm4
    add     rax, 4
    jmp     .tail
.done:
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_sse(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_sse:
    shufps  xmm0, xmm0, 0
    shl     rdx, 2
    mov     rcx, rdx
    and     rcx, -64
    xor     eax, eax
.lp:
    cmp     rax, rcx
    jae     .tail
    movups  xmm1, [rdi + rax]
    movups  xmm2, [rdi + rax + 16]
    movups  xmm3, [rdi + rax + 32]
    movups  xmm4, [rdi + rax + 48]
    movups  xmm5, [rsi + rax]
    movups  xmm6, [rsi + rax + 16]
    movups  xmm7, [rsi + rax + 32]
    movups  xmm8, [rsi + rax + 48]
    mulps   xmm5, xmm0
    mulps   xmm6, xmm0
    mulps   xmm7, xmm0
    mulps   xmm8, xmm0
    addps   xmm1, xmm5
    addps   xmm2, xmm6
    addps   xmm3, xmm7
    addps   xmm4, xmm8
    movups  [rdi + rax], xmm1
    movups  [rdi + rax + 16], xmm2
    movups  [rdi + rax + 32], xmm3
    movups  [rdi + rax + 48], xmm4
    add     rax, 64
    jmp     .lp
.tail:
    cmp     rax, rdx
    jae     .done
    movss   xmm1, [rdi + rax]
    movss   xmm2, [rsi + rax]
    mulss   xmm2, xmm0
    addss   xmm1, xmm2
    movss   [rdi + rax], xmm1
    add     rax, 4
    jmp     .tail
.done:
    ret

%if FAST_Q8
section .rodata
align 16
q8_abs_mask_4: times 4 dd 0x7FFFFFFF
q8_one16_8:    times 8 dw 1
q8_min_i8_16:  times 16 db -127
q8_f127:       dd 127.0
q8_inv_127:    dd 0.007874015748031496       ; 1.0f / 127.0f
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
%endif
