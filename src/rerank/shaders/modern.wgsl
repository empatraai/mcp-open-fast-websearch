// Compute kernels for the ModernBERT cross-encoder forward pass (feature
// `vulkan`). Mirrors the CPU path in `src/rerank.rs` (ModernModel::forward +
// ops::layer_norm / rope_qkv_inplace / modern_attention / gelu_gate) exactly:
//
//   * LayerNorm: two-pass (mean, then variance of deviations), weight-only;
//   * RoPE: rotate-half pairs (j, j + head_dim/2), inv_freq[j] = θ^(-2j/head_dim),
//     position = row % t, position 0 is the identity;
//   * attention: non-causal, `window = u32::MAX` → all j < len, otherwise
//     |i - j| <= window; softmax over the valid range; scale = 1/sqrt(head_dim);
//   * GeGLU: out[i] = gelu_erf(up[i]) * up[i + ffn];
//   * head: pooled (CLS or masked mean) → dense → gelu → LayerNorm → linear.
//
// Parameter blocks are 256-byte slots in one storage buffer, addressed with
// dynamic offsets; every scalar is a u32 (floats via bitcast).

struct GemmP { rows: u32, k: u32, n: u32, pad: u32 }
struct LnP { rows: u32, hidden: u32, eps_bits: u32, pad: u32 }
struct RopeP { rows: u32, t: u32, heads: u32, head_dim: u32 }
struct AttnP {
    b: u32, t: u32, heads: u32, head_dim: u32,
    window: u32, scale_bits: u32, pad0: u32, pad1: u32,
}
struct PoolP { b: u32, t: u32, hidden: u32, mode: u32 }
struct LinP { b: u32, hidden: u32, pad0: u32, pad1: u32 }
struct ElemP { n: u32, ffn: u32, pad0: u32, pad1: u32 }

// ---------------------------------------------------------------------------
// embed: out[r*hidden + j] = dequant(emb[ids[r], j])
// Weights are int4: 8 nibbles per u32 (nibble = q + 8), one f32 scale per 32
// consecutive weights of a row: w = (nibble - 8) * scale.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> embed_ids: array<u32>;
@group(0) @binding(1) var<storage, read> embed_q: array<u32>;
@group(0) @binding(2) var<storage, read_write> embed_out: array<f32>;
@group(0) @binding(3) var<storage, read> embed_p: LnP;
@group(0) @binding(4) var<storage, read> embed_s: array<f32>;

@compute @workgroup_size(256)
fn embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let hidden = embed_p.hidden;
    let total = embed_p.rows * hidden;
    if idx >= total { return; }
    let r = idx / hidden;
    let j = idx % hidden;
    let tok = embed_ids[r];
    let word = embed_q[(tok * hidden + j) >> 3u];
    let nib = (word >> ((j & 7u) * 4u)) & 15u;
    let sc = embed_s[tok * (hidden >> 5u) + (j >> 5u)];
    embed_out[idx] = (f32(nib) - 8.0) * sc;
}

// ---------------------------------------------------------------------------
// layernorm: out[r] = (src[r] - mean) / sqrt(var + eps) * w   (two-pass)
// Workgroup per row; `src` and `out` may be the same buffer.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ln_src: array<f32>;
@group(0) @binding(1) var<storage, read> ln_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> ln_out: array<f32>;
@group(0) @binding(3) var<storage, read> ln_p: LnP;

var<workgroup> ln_red: array<f32, 256>;

@compute @workgroup_size(128)
fn layernorm(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x;
    if r >= ln_p.rows { return; }
    let hidden = ln_p.hidden;
    let eps = bitcast<f32>(ln_p.eps_bits);
    let l = lid.x;
    let base = r * hidden;

    var sum = 0.0;
    for (var j = l; j < hidden; j += 128u) { sum += ln_src[base + j]; }
    ln_red[l] = sum;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if stride < 1u { break; }
        if l < stride { ln_red[l] += ln_red[l + stride]; }
        workgroupBarrier();
        if stride == 1u { break; }
        stride = stride / 2u;
    }
    let mean = ln_red[0] / f32(hidden);
    // All threads must read `ln_red[0]` before the next pass overwrites it.
    workgroupBarrier();

    var sq = 0.0;
    for (var j = l; j < hidden; j += 128u) {
        let d = ln_src[base + j] - mean;
        sq += d * d;
    }
    ln_red[l] = sq;
    workgroupBarrier();
    stride = 64u;
    loop {
        if stride < 1u { break; }
        if l < stride { ln_red[l] += ln_red[l + stride]; }
        workgroupBarrier();
        if stride == 1u { break; }
        stride = stride / 2u;
    }
    let inv = 1.0 / sqrt(ln_red[0] / f32(hidden) + eps);

    for (var j = l; j < hidden; j += 128u) {
        ln_out[base + j] = (ln_src[base + j] - mean) * inv * ln_w[j];
    }
}

// ---------------------------------------------------------------------------
// gemm: out[r*n + c] = Σ_k a[r*k + kk] * w[c*k + kk]   (C = A · Wᵀ)
// 128×128 output tile per workgroup, 16×16 threads, 8×8 register tile per
// thread (16 vec4 accumulators), K step 16. Shared tiles are stored k-major
// `[16][129]`: the odd stride removes bank conflicts both for the coalesced
// load phase and for the compute phase, where thread (tx, ty) reads A rows
// ty + 16·i (broadcast across the 16 tx lanes) and Wᵀ rows tx + 16·j
// (distinct banks per tx). Weights are int4 (like `embed`): each 16-k slice
// of a row is dequantized once into the f32 shared tile and reused 128×.
// Accumulators are vector registers, never arrays → nothing spills to local
// memory.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> gemm_a: array<f32>;
@group(0) @binding(1) var<storage, read> gemm_wq: array<u32>;
@group(0) @binding(2) var<storage, read_write> gemm_out: array<f32>;
@group(0) @binding(3) var<storage, read> gemm_p: GemmP;
@group(0) @binding(4) var<storage, read> gemm_sc: array<f32>;

const GS: u32 = 129u;
var<workgroup> gemm_as: array<f32, 16 * 129>;
var<workgroup> gemm_ws: array<f32, 16 * 129>;

fn gemm_store8(lo: vec4<f32>, hi: vec4<f32>, gr: u32, gc: u32, n: u32) {
    if gr >= gemm_p.rows { return; }
    let base = gr * n + gc;
    if gc < n { gemm_out[base] = lo.x; }
    if gc + 16u < n { gemm_out[base + 16u] = lo.y; }
    if gc + 32u < n { gemm_out[base + 32u] = lo.z; }
    if gc + 48u < n { gemm_out[base + 48u] = lo.w; }
    if gc + 64u < n { gemm_out[base + 64u] = hi.x; }
    if gc + 80u < n { gemm_out[base + 80u] = hi.y; }
    if gc + 96u < n { gemm_out[base + 96u] = hi.z; }
    if gc + 112u < n { gemm_out[base + 112u] = hi.w; }
}

@compute @workgroup_size(16, 16)
fn gemm(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let P = gemm_p;
    let row0 = wg.x * 128u;
    let col0 = wg.y * 128u;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let k_groups = P.k >> 5u;

    // Row ty+16·i of the tile; columns tx+16·j, split into two vec4 halves.
    var c00 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c01 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c10 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c11 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c20 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c21 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c30 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c31 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c40 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c41 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c50 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c51 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c60 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c61 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c70 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c71 = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    var k0 = 0u;
    loop {
        if k0 >= P.k { break; }
        // Cooperative loads: 128 rows × 16 k = 2048 elements / 256 threads.
        for (var m = 0u; m < 8u; m += 1u) {
            let e = m * 256u + tid;
            let row = e / 16u;
            let col = e % 16u;
            let gr = row0 + row;
            let gk = k0 + col;
            var av = 0.0;
            if gr < P.rows && gk < P.k { av = gemm_a[gr * P.k + gk]; }
            gemm_as[col * GS + row] = av;
            let gc = col0 + row;
            var wv = 0.0;
            if gc < P.n && gk < P.k {
                let word = gemm_wq[(gc * P.k + gk) >> 3u];
                let nib = (word >> ((gk & 7u) * 4u)) & 15u;
                let sc = gemm_sc[gc * k_groups + (gk >> 5u)];
                wv = (f32(nib) - 8.0) * sc;
            }
            gemm_ws[col * GS + row] = wv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk += 1u) {
            let ab = kk * GS + ty;
            let bb = kk * GS + tx;
            let a0 = gemm_as[ab];
            let a1 = gemm_as[ab + 16u];
            let a2 = gemm_as[ab + 32u];
            let a3 = gemm_as[ab + 48u];
            let a4 = gemm_as[ab + 64u];
            let a5 = gemm_as[ab + 80u];
            let a6 = gemm_as[ab + 96u];
            let a7 = gemm_as[ab + 112u];
            let b0 = vec4<f32>(gemm_ws[bb], gemm_ws[bb + 16u], gemm_ws[bb + 32u], gemm_ws[bb + 48u]);
            let b1 = vec4<f32>(gemm_ws[bb + 64u], gemm_ws[bb + 80u], gemm_ws[bb + 96u], gemm_ws[bb + 112u]);
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c30 += a3 * b0;
            c31 += a3 * b1;
            c40 += a4 * b0;
            c41 += a4 * b1;
            c50 += a5 * b0;
            c51 += a5 * b1;
            c60 += a6 * b0;
            c61 += a6 * b1;
            c70 += a7 * b0;
            c71 += a7 * b1;
        }
        workgroupBarrier();
        k0 += 16u;
    }

    let gc = col0 + tx;
    gemm_store8(c00, c01, row0 + ty, gc, P.n);
    gemm_store8(c10, c11, row0 + ty + 16u, gc, P.n);
    gemm_store8(c20, c21, row0 + ty + 32u, gc, P.n);
    gemm_store8(c30, c31, row0 + ty + 48u, gc, P.n);
    gemm_store8(c40, c41, row0 + ty + 64u, gc, P.n);
    gemm_store8(c50, c51, row0 + ty + 80u, gc, P.n);
    gemm_store8(c60, c61, row0 + ty + 96u, gc, P.n);
    gemm_store8(c70, c71, row0 + ty + 112u, gc, P.n);
}

// ---------------------------------------------------------------------------
// rope: in-place rotation of q and k inside the fused [rows, 3*hidden] QKV.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> rope_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> rope_cos: array<f32>;
@group(0) @binding(2) var<storage, read> rope_sin: array<f32>;
@group(0) @binding(3) var<storage, read> rope_p: RopeP;

@compute @workgroup_size(256)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let P = rope_p;
    let half = P.head_dim / 2u;
    let idx = gid.x;
    let total = P.rows * P.heads * half;
    if idx >= total { return; }
    let j = idx % half;
    let h = (idx / half) % P.heads;
    let r = idx / (half * P.heads);
    let pos = r % P.t;
    if pos == 0u { return; }
    let c = rope_cos[pos * half + j];
    let s = rope_sin[pos * half + j];
    let hidden = P.heads * P.head_dim;
    let stride = 3u * hidden;
    let base = r * stride + h * P.head_dim + j;
    for (var qk = 0u; qk < 2u; qk += 1u) {
        let o = base + qk * hidden;
        let a = rope_qkv[o];
        let b = rope_qkv[o + half];
        rope_qkv[o] = a * c - b * s;
        rope_qkv[o + half] = b * c + a * s;
    }
}

// ---------------------------------------------------------------------------
// attention: flash-style tiles over the fused QKV buffer.
// Workgroup = (batch, head, query tile of 16). head_dim must be <= 64.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> attn_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> attn_lens: array<u32>;
@group(0) @binding(2) var<storage, read_write> attn_out: array<f32>;
@group(0) @binding(3) var<storage, read> attn_p: AttnP;

var<workgroup> attn_qs: array<f32, 16 * 64>;
var<workgroup> attn_ks: array<f32, 32 * 64>;
var<workgroup> attn_vs: array<f32, 32 * 64>;
var<workgroup> attn_ss: array<f32, 16 * 32>;
var<workgroup> attn_os: array<f32, 16 * 64>;
var<workgroup> attn_ms: array<f32, 16>;
var<workgroup> attn_ls: array<f32, 16>;
var<workgroup> attn_cs: array<f32, 16>;

const ATTN_NEG = -1e30;

@compute @workgroup_size(128)
fn attn(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let P = attn_p;
    let bi = wg.x;
    let h = wg.y;
    let q0 = wg.z * 16u;
    let len = attn_lens[bi];
    if q0 >= len { return; }
    let hd = P.head_dim;
    let hidden = P.heads * hd;
    let t = P.t;
    let tid = lid.x;
    let scale = bitcast<f32>(P.scale_bits);
    let window = P.window;

    // Q tile (rows q0..q0+16, padding rows zeroed).
    for (var e = tid; e < 16u * hd; e += 128u) {
        let i = e / hd;
        let d = e % hd;
        let qrow = q0 + i;
        var v = 0.0;
        if qrow < len { v = attn_qkv[(bi * t + qrow) * 3u * hidden + h * hd + d]; }
        attn_qs[i * 64u + d] = v;
    }
    for (var i = tid; i < 16u; i += 128u) {
        attn_ms[i] = ATTN_NEG;
        attn_ls[i] = 0.0;
    }
    for (var e = tid; e < 16u * 64u; e += 128u) { attn_os[e] = 0.0; }
    workgroupBarrier();

    var j0 = 0u;
    loop {
        if j0 >= len { break; }
        // K/V tile.
        for (var e = tid; e < 32u * hd; e += 128u) {
            let jj = e / hd;
            let d = e % hd;
            let j = j0 + jj;
            var kv = 0.0;
            var vv = 0.0;
            if j < len {
                let row = (bi * t + j) * 3u * hidden + h * hd + d;
                kv = attn_qkv[row + hidden];
                vv = attn_qkv[row + 2u * hidden];
            }
            attn_ks[jj * 64u + d] = kv;
            attn_vs[jj * 64u + d] = vv;
        }
        workgroupBarrier();

        // S = Q·Kᵀ · scale with the window mask.
        for (var e = tid; e < 16u * 32u; e += 128u) {
            let i = e / 32u;
            let jj = e % 32u;
            let iabs = q0 + i;
            let j = j0 + jj;
            var s = 0.0;
            var valid = false;
            if iabs < len && j < len {
                valid = true;
                if window != 0xFFFFFFFFu {
                    let w = window;
                    valid = (j + w >= iabs) && (iabs + w >= j);
                }
                if valid {
                    for (var d = 0u; d < hd; d += 1u) {
                        s += attn_qs[i * 64u + d] * attn_ks[jj * 64u + d];
                    }
                    s *= scale;
                }
            }
            attn_ss[e] = select(ATTN_NEG, s, valid);
        }
        workgroupBarrier();

        // Online softmax merge (one thread per query row).
        for (var i = tid; i < 16u; i += 128u) {
            var mx = ATTN_NEG;
            for (var jj = 0u; jj < 32u; jj += 1u) { mx = max(mx, attn_ss[i * 32u + jj]); }
            let m_old = attn_ms[i];
            let m_new = max(m_old, mx);
            var corr = 1.0;
            if m_old > -1e29 { corr = exp(m_old - m_new); }
            var tsum = 0.0;
            if m_new > -1e29 {
                for (var jj = 0u; jj < 32u; jj += 1u) { tsum += exp(attn_ss[i * 32u + jj] - m_new); }
            }
            attn_ms[i] = m_new;
            attn_ls[i] = attn_ls[i] * corr + tsum;
            attn_cs[i] = corr;
        }
        workgroupBarrier();

        // Rescale the accumulators, then P = exp(S - m).
        for (var e = tid; e < 16u * 64u; e += 128u) {
            let i = e / 64u;
            attn_os[e] *= attn_cs[i];
        }
        for (var e = tid; e < 16u * 32u; e += 128u) {
            let i = e / 32u;
            let v = attn_ss[e];
            attn_ss[e] = select(0.0, exp(v - attn_ms[i]), v > -1e29);
        }
        workgroupBarrier();

        // O += P·V.
        for (var e = tid; e < 16u * hd; e += 128u) {
            let i = e / hd;
            let d = e % hd;
            var acc = 0.0;
            for (var jj = 0u; jj < 32u; jj += 1u) {
                acc += attn_ss[i * 32u + jj] * attn_vs[jj * 64u + d];
            }
            attn_os[i * 64u + d] += acc;
        }
        workgroupBarrier();
        j0 += 32u;
    }

    // Normalize and write the valid query rows.
    for (var e = tid; e < 16u * hd; e += 128u) {
        let i = e / hd;
        let d = e % hd;
        let iabs = q0 + i;
        if iabs < len {
            let l = attn_ls[i];
            var v = 0.0;
            if l > 0.0 { v = attn_os[i * 64u + d] / l; }
            attn_out[(bi * t + iabs) * hidden + h * hd + d] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// gelu helpers (erf via Abramowitz & Stegun 7.1.26, |ε| ≤ 1.5e-7)
// ---------------------------------------------------------------------------
fn erf_approx(x: f32) -> f32 {
    let sgn = select(-1.0, 1.0, x >= 0.0);
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
    return sgn * y;
}

fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865476));
}

// ---------------------------------------------------------------------------
// geglu: out[r*ffn + i] = gelu(up[r*2ffn + i]) * up[r*2ffn + ffn + i]
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> geglu_up: array<f32>;
@group(0) @binding(1) var<storage, read_write> geglu_out: array<f32>;
@group(0) @binding(3) var<storage, read> geglu_p: ElemP;

@compute @workgroup_size(256)
fn geglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= geglu_p.n { return; }
    let r = idx / geglu_p.ffn;
    let i = idx % geglu_p.ffn;
    let base = r * 2u * geglu_p.ffn;
    geglu_out[idx] = gelu(geglu_up[base + i]) * geglu_up[base + geglu_p.ffn + i];
}

// ---------------------------------------------------------------------------
// gelu in place
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> gelu_x: array<f32>;
@group(0) @binding(3) var<storage, read> gelu_p: ElemP;

@compute @workgroup_size(256)
fn gelu_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= gelu_p.n { return; }
    gelu_x[idx] = gelu(gelu_x[idx]);
}

// ---------------------------------------------------------------------------
// add: a[idx] += b[idx] (in place on `a`)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> add_a: array<f32>;
@group(0) @binding(1) var<storage, read> add_b: array<f32>;
@group(0) @binding(3) var<storage, read> add_p: ElemP;

@compute @workgroup_size(256)
fn add_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= add_p.n { return; }
    add_a[idx] += add_b[idx];
}

// ---------------------------------------------------------------------------
// pool: CLS (row 0) or masked mean over the valid tokens.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> pool_x: array<f32>;
@group(0) @binding(1) var<storage, read> pool_lens: array<u32>;
@group(0) @binding(2) var<storage, read_write> pool_out: array<f32>;
@group(0) @binding(3) var<storage, read> pool_p: PoolP;

@compute @workgroup_size(128)
fn pool(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let P = pool_p;
    let bi = wg.x;
    if bi >= P.b { return; }
    let tid = lid.x;
    if P.mode == 0u {
        for (var d = tid; d < P.hidden; d += 128u) {
            pool_out[bi * P.hidden + d] = pool_x[bi * P.t * P.hidden + d];
        }
        return;
    }
    let len = pool_lens[bi];
    for (var d = tid; d < P.hidden; d += 128u) {
        var s = 0.0;
        for (var i = 0u; i < len; i += 1u) {
            s += pool_x[(bi * P.t + i) * P.hidden + d];
        }
        pool_out[bi * P.hidden + d] = s / f32(max(len, 1u));
    }
}

// ---------------------------------------------------------------------------
// linear: out[bi] = Σ_d pooled[bi*hidden+d] * w[d] + bias[0]
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> lin_pooled: array<f32>;
@group(0) @binding(1) var<storage, read> lin_w: array<f32>;
@group(0) @binding(2) var<storage, read> lin_bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> lin_out: array<f32>;
@group(0) @binding(3) var<storage, read> lin_p: LinP;

var<workgroup> lin_red: array<f32, 128>;

@compute @workgroup_size(128)
fn linear(@builtin(workgroup_id) wg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
    let P = lin_p;
    let bi = wg.x;
    if bi >= P.b { return; }
    let tid = lid.x;
    var s = 0.0;
    for (var d = tid; d < P.hidden; d += 128u) {
        s += lin_pooled[bi * P.hidden + d] * lin_w[d];
    }
    lin_red[tid] = s;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if stride < 1u { break; }
        if tid < stride { lin_red[tid] += lin_red[tid + stride]; }
        workgroupBarrier();
        if stride == 1u { break; }
        stride = stride / 2u;
    }
    if tid == 0u { lin_out[bi] = lin_red[0] + lin_bias[0]; }
}