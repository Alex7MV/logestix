#include "lsxcommon/zaya_moe_load.h"

#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"

#include <absl/strings/str_cat.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lsxcommon {
namespace zaya {
namespace {

namespace fs = std::filesystem;

const TensorView *FindExact(const TensorBatchViews &views,
                            const std::string &name)
{
    for (const auto &t : views.tensors)
        if (t.name == name) return &t;
    return nullptr;
}

template <typename T>
bool UploadView(const TensorBatchViews &views, const std::string &name,
                size_t bytes, const char *dtype, std::vector<void *> &owned,
                std::uint64_t &resident, cudaStream_t stream,
                const T **dst, std::string &error)
{
    const TensorView *t = FindExact(views, name);
    if (!t) {
        error = "missing tensor: " + name;
        return false;
    }
    if (t->dtype != dtype) {
        error = absl::StrCat("tensor ", name, " dtype ", t->dtype,
                             " != expected ", dtype);
        return false;
    }
    if (t->bytes != bytes) {
        error = absl::StrCat("tensor ", name, " byte count ", t->bytes,
                             " != expected ", bytes);
        return false;
    }
    void *p = nullptr;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        error = absl::StrCat("cudaMalloc(", name, "): ",
                             cudaGetErrorString(e));
        return false;
    }
    e = cudaMemcpyAsync(p, t->data, bytes, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        cudaFree(p);
        error = absl::StrCat("cudaMemcpyAsync(", name,
                             "): ", cudaGetErrorString(e));
        return false;
    }
    owned.push_back(p);
    resident += bytes;
    *dst = static_cast<const T *>(p);
    return true;
}

bool UploadInt8View(const TensorBatchViews &views, const std::string &name,
                   int rows, int cols, std::vector<void *> &owned,
                   std::uint64_t &resident, cudaStream_t stream,
                   gemv::DenseWeight *dst, std::string &error)
{
    const TensorView *t = FindExact(views, name);
    const TensorView *s = FindExact(views, name + ".scale");
    if (!t || !s) {
        error = "missing int8 tensor or scale: " + name;
        return false;
    }
    if (t->dtype != "I8" || t->rank != 2 || t->shape[0] != rows ||
        t->shape[1] != cols ||
        t->bytes != static_cast<size_t>(rows) * cols) {
        error = "invalid int8 tensor: " + name;
        return false;
    }
    if (s->dtype != "F32" || s->rank != 1 || s->shape[0] != rows ||
        s->bytes != static_cast<size_t>(rows) * 4) {
        error = "invalid int8 row scales: " + name + ".scale";
        return false;
    }
    void *dq = nullptr;
    void *ds = nullptr;
    cudaError_t e = cudaMalloc(&dq, t->bytes);
    if (e == cudaSuccess) e = cudaMalloc(&ds, s->bytes);
    if (e != cudaSuccess) {
        if (dq) cudaFree(dq);
        if (ds) cudaFree(ds);
        error = absl::StrCat("int8 cudaMalloc(", name, "): ",
                             cudaGetErrorString(e));
        return false;
    }
    e = cudaMemcpyAsync(dq, t->data, t->bytes, cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ds, s->data, s->bytes, cudaMemcpyHostToDevice,
                            stream);
    if (e != cudaSuccess) {
        cudaFree(dq);
        cudaFree(ds);
        error = absl::StrCat("int8 cudaMemcpyAsync(", name,
                             "): ", cudaGetErrorString(e));
        return false;
    }
    owned.push_back(dq);
    owned.push_back(ds);
    resident += t->bytes + s->bytes;
    dst->d_data = dq;
    dst->d_scale = static_cast<const float *>(ds);
    dst->rows = rows;
    dst->cols = cols;
    dst->dtype = gemv::LxDtype::kI8;
    return true;
}

bool UploadLinear(const TensorBatchViews &views, const std::string &name,
                  int rows, int cols, std::vector<void *> &owned,
                  std::uint64_t &resident, cudaStream_t stream,
                  const __nv_bfloat16 **bf16, gemv::DenseWeight *i8,
                  std::string &error)
{
    const TensorView *t = FindExact(views, name);
    if (!t) {
        error = "missing tensor: " + name;
        return false;
    }
    if (t->dtype == "I8") {
        if (bf16) *bf16 = nullptr;
        return UploadInt8View(views, name, rows, cols, owned, resident, stream,
                              i8, error);
    }
    if (i8) *i8 = gemv::DenseWeight{};
    if (t->dtype != "BF16") {
        error = absl::StrCat("tensor ", name, " has unsupported dtype ",
                             t->dtype);
        return false;
    }
    return UploadView(views, name, static_cast<size_t>(rows) * cols * 2,
                      "BF16", owned, resident, stream, bf16, error);
}

bool UploadExpertInt8Plane(const std::vector<uint8_t> &codes,
                           const std::vector<uint8_t> &scales, int rows,
                           int cols, cudaStream_t stream,
                           gemv::DenseWeight &w, std::uint64_t &resident,
                           std::string &error)
{
    if (codes.size() != static_cast<size_t>(rows) * cols ||
        scales.size() != static_cast<size_t>(rows) * 4) {
        error = absl::StrCat("unexpected int8 expert plane sizes for [", rows,
                             ",", cols, "]");
        return false;
    }
    void *dq = nullptr;
    void *ds = nullptr;
    cudaError_t e = cudaMalloc(&dq, codes.size());
    if (e == cudaSuccess) e = cudaMalloc(&ds, scales.size());
    if (e != cudaSuccess) {
        if (dq) cudaFree(dq);
        if (ds) cudaFree(ds);
        error = absl::StrCat("int8 expert cudaMalloc: ",
                             cudaGetErrorString(e));
        return false;
    }
    e = cudaMemcpyAsync(dq, codes.data(), codes.size(),
                        cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ds, scales.data(), scales.size(),
                            cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        cudaFree(dq);
        cudaFree(ds);
        error = absl::StrCat("int8 expert cudaMemcpyAsync: ",
                             cudaGetErrorString(e));
        return false;
    }
    w.d_data = dq;
    w.d_scale = static_cast<const float *>(ds);
    w.rows = rows;
    w.cols = cols;
    w.dtype = gemv::LxDtype::kI8;
    resident += codes.size() + scales.size();
    return true;
}

void FreeInt8Weight(gemv::DenseWeight &w)
{
    if (w.d_data) cudaFree(const_cast<void *>(w.d_data));
    if (w.d_scale) cudaFree(const_cast<float *>(w.d_scale));
    w = gemv::DenseWeight{};
}

bool UploadExpertPlane(const std::vector<uint8_t> &packed,
                       const std::vector<uint8_t> &scales, int rows, int cols,
                       float global_scale, cudaStream_t stream,
                       lsx_nvfp4::LsxNvfp4Weight &w,
                       std::uint64_t &resident, std::string &error)
{
    const int64_t packed_bytes = static_cast<int64_t>(packed.size());
    const int64_t scale_bytes = static_cast<int64_t>(scales.size());
    if (packed_bytes != static_cast<int64_t>(rows) * cols / 2 ||
        scale_bytes != static_cast<int64_t>(rows) * cols / 16) {
        error = absl::StrCat("unexpected expert plane sizes for [", rows, ",",
                             cols, "]");
        return false;
    }
    void *dp = nullptr;
    void *ds = nullptr;
    cudaError_t e = cudaMalloc(&dp, packed.size());
    if (e == cudaSuccess) e = cudaMalloc(&ds, scales.size());
    if (e != cudaSuccess) {
        if (dp) cudaFree(dp);
        if (ds) cudaFree(ds);
        error = absl::StrCat("expert cudaMalloc: ", cudaGetErrorString(e));
        return false;
    }
    e = cudaMemcpyAsync(dp, packed.data(), packed.size(),
                        cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ds, scales.data(), scales.size(),
                            cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        cudaFree(dp);
        cudaFree(ds);
        error = absl::StrCat("expert cudaMemcpyAsync: ",
                             cudaGetErrorString(e));
        return false;
    }
    w.d_packed = static_cast<const uint8_t *>(dp);
    w.d_scales = static_cast<const uint8_t *>(ds);
    w.global_scale = global_scale;
    w.rows = rows;
    w.cols = cols;
    w.packed_bytes = packed_bytes;
    w.scale_bytes = scale_bytes;
    w.view_only = false;
    resident += static_cast<std::uint64_t>(packed_bytes + scale_bytes);
    return true;
}

arrow::Result<PackedExpert> UnpackExpertRecord(const fs::path &path)
{
    auto batch = ReadRecordBatchFromFile(path);
    if (!batch.ok()) return batch.status();
    return ExpertSchema::UnpackBatch(*batch);
}

} // namespace

void ZayaExpertWeights::Free()
{
    gate.Free();
    down.Free();
    up.Free();
    gate_res.Free();
    down_res.Free();
    up_res.Free();
    FreeInt8Weight(gate_i8);
    FreeInt8Weight(down_i8);
    FreeInt8Weight(up_i8);
}

void ZayaPinnedWeights::Free()
{
    for (auto &lw : layers)
        for (auto &ew : lw.experts) ew.Free();
    for (void *p : owned_raw) cudaFree(p);
    for (void *p : owned_tables) cudaFree(p);
    owned_raw.clear();
    owned_tables.clear();
    layers.clear();
    embed = nullptr;
    final_norm = nullptr;
    input_scale = nullptr;
    input_bias = nullptr;
    embed_i8 = gemv::DenseWeight{};
    resident_bytes = 0;
}

bool LoadZayaWeights(const std::string &model_path,
                     ZayaPinnedWeights &pw, cudaStream_t stream,
                     std::string &error)
{
    pw.Free();
    error.clear();
    pw.top = LoadZayaTopology(model_path);
    if (!pw.top.error_msg.empty()) {
        error = pw.top.error_msg;
        return false;
    }
    const int H = pw.top.hidden_size;
    const int Q = pw.top.q_size;
    const int KV = pw.top.kv_size;
    const int C = pw.top.conv_channels;
    const int R = pw.top.router_hidden_size;
    const int E = pw.top.num_experts;
    const int I = pw.top.intermediate_size;
    if (H <= 0 || pw.top.num_layers <= 0 || E <= 0 || I <= 0 ||
        Q <= 0 || KV <= 0 || C <= 0 || R <= 0) {
        error = "zaya index has non-positive geometry";
        return false;
    }

    const fs::path base(model_path);
    const fs::path pinned = base / "pinned";
    auto fail = [&](const std::string &msg) {
        error = msg;
        pw.Free();
        return false;
    };

    auto global = LoadTensorBatchViews(pinned / "global.arrow");
    if (!global.ok())
        return fail("cannot read pinned/global.arrow: " +
                    global.status().ToString());
    if (!UploadLinear(*global, "model.embed_tokens.weight",
                      pw.top.vocab_size, H, pw.owned_raw,
                      pw.resident_bytes, stream, &pw.embed, &pw.embed_i8,
                      error) ||
        !UploadView(*global, "model.norm.weight", static_cast<size_t>(H) * 2,
                    "BF16", pw.owned_raw, pw.resident_bytes, stream,
                    &pw.final_norm, error) ||
        !UploadView(*global, "model.input_hidden_states_scale",
                    static_cast<size_t>(H) * 2, "BF16", pw.owned_raw,
                    pw.resident_bytes, stream, &pw.input_scale, error) ||
        !UploadView(*global, "model.input_hidden_states_bias",
                    static_cast<size_t>(H) * 2, "BF16", pw.owned_raw,
                    pw.resident_bytes, stream, &pw.input_bias, error))
        return fail(error);
    (void)ReleaseFilePages(pinned / "global.arrow");

    pw.layers.assign(static_cast<size_t>(pw.top.num_layers),
                     ZayaLayerWeights{});
    enum class ExpertEncoding { kUnknown, kNvfp4, kInt8 };
    ExpertEncoding expert_encoding = ExpertEncoding::kUnknown;
    // The residual plane is optional so a legacy 4-bit-only artifact still
    // loads, but a tree must be all base+residual or all base: a missing file
    // in the middle of the set is a broken tree, not a smaller profile.
    bool residual_mode = false;
    bool residual_known = false;
    for (int l = 0; l < pw.top.num_layers; ++l) {
        auto &lw = pw.layers[static_cast<size_t>(l)];
        const std::string p =
            absl::StrCat("model.layers.", l, ".");
        const fs::path layer_path =
            pinned / absl::StrCat("layer_", l, ".arrow");
        auto raw = LoadTensorBatchViews(layer_path);
        if (!raw.ok())
            return fail(absl::StrCat("cannot read ", layer_path.string(),
                                     ": ", raw.status().ToString()));

        if (!UploadLinear(*raw, p + "self_attn.qkv_proj.q_proj.weight",
                      Q, H, pw.owned_raw, pw.resident_bytes, stream,
                      &lw.q_proj, &lw.q_proj_i8, error) ||
            !UploadLinear(*raw, p + "self_attn.qkv_proj.k_proj.weight",
                          KV, H, pw.owned_raw, pw.resident_bytes, stream,
                          &lw.k_proj, &lw.k_proj_i8, error) ||
            !UploadLinear(*raw,
                          p + "self_attn.qkv_proj.v_proj_current.weight",
                          KV / 2, H, pw.owned_raw, pw.resident_bytes, stream,
                          &lw.v_current, &lw.v_current_i8, error) ||
            !UploadLinear(*raw,
                          p + "self_attn.qkv_proj.v_proj_delayed.weight",
                          KV / 2, H, pw.owned_raw, pw.resident_bytes, stream,
                          &lw.v_delayed, &lw.v_delayed_i8, error) ||
            !UploadLinear(*raw, p + "self_attn.o_proj.weight", H, Q,
                          pw.owned_raw, pw.resident_bytes, stream, &lw.o_proj,
                          &lw.o_proj_i8, error))
            return fail(absl::StrCat("layer ", l, ": ", error));

        struct RawReq {
            const char *suffix;
            const __nv_bfloat16 **dst;
            size_t bytes;
        };
        const RawReq reqs[] = {
            {"input_layernorm.weight", &lw.input_norm, static_cast<size_t>(H) * 2},
            {"post_attention_layernorm.weight", &lw.post_attention_norm,
             static_cast<size_t>(H) * 2},
            {"self_attn.qkv_proj.conv_qk_depthwise.weight",
             &lw.conv_depthwise_w, static_cast<size_t>(C) * 1 * pw.top.cca_time0 * 2},
            {"self_attn.qkv_proj.conv_qk_depthwise.bias",
             &lw.conv_depthwise_b, static_cast<size_t>(C) * 2},
            {"self_attn.qkv_proj.conv_qk_grouped.weight",
             &lw.conv_grouped_w,
             static_cast<size_t>(C) * (C / (pw.top.num_attention_heads +
                                pw.top.num_key_value_heads)) *
                 pw.top.cca_time1 * 2},
            {"self_attn.qkv_proj.conv_qk_grouped.bias", &lw.conv_grouped_b,
             static_cast<size_t>(C) * 2},
            {"self_attn.qk_norm.temp", &lw.qk_temp,
             static_cast<size_t>(pw.top.num_key_value_heads) * 2},
            {"post_attention_residual_scale.residual_scale",
             &lw.post_attn_residual_scale, static_cast<size_t>(H) * 2},
            {"post_attention_residual_scale.residual_bias",
             &lw.post_attn_residual_bias, static_cast<size_t>(H) * 2},
            {"post_attention_residual_scale.hidden_states_scale",
             &lw.post_attn_hidden_scale, static_cast<size_t>(H) * 2},
            {"post_attention_residual_scale.hidden_states_bias",
             &lw.post_attn_hidden_bias, static_cast<size_t>(H) * 2},
            {"post_mlp_residual_scale.residual_scale",
             &lw.post_mlp_residual_scale, static_cast<size_t>(H) * 2},
            {"post_mlp_residual_scale.residual_bias",
             &lw.post_mlp_residual_bias, static_cast<size_t>(H) * 2},
            {"post_mlp_residual_scale.hidden_states_scale",
             &lw.post_mlp_hidden_scale, static_cast<size_t>(H) * 2},
            {"post_mlp_residual_scale.hidden_states_bias",
             &lw.post_mlp_hidden_bias, static_cast<size_t>(H) * 2},
            {"mlp.gate.down_proj.weight", &lw.router_down_w,
             static_cast<size_t>(R) * H * 2},
            {"mlp.gate.down_proj.bias", &lw.router_down_b, static_cast<size_t>(R) * 2},
            {"mlp.gate.router_mlp.norm.weight", &lw.router_norm_w,
             static_cast<size_t>(R) * 2},
            {"mlp.gate.router_mlp.fc1.weight", &lw.router_fc1_w,
             static_cast<size_t>(R) * R * 2},
            {"mlp.gate.router_mlp.fc1.bias", &lw.router_fc1_b,
             static_cast<size_t>(R) * 2},
            {"mlp.gate.router_mlp.fc2.weight", &lw.router_fc2_w,
             static_cast<size_t>(R) * R * 2},
            {"mlp.gate.router_mlp.fc2.bias", &lw.router_fc2_b,
             static_cast<size_t>(R) * 2},
            {"mlp.gate.router_mlp.out_proj.weight", &lw.router_out_w,
             static_cast<size_t>(pw.top.router_classes) * R * 2},
        };
        for (const auto &req : reqs) {
            if (!UploadView(*raw, p + req.suffix, req.bytes, "BF16",
                            pw.owned_raw, pw.resident_bytes, stream, req.dst,
                            error))
                return fail(absl::StrCat("layer ", l, ": ", error));
        }
        if (l > 0 &&
            !UploadView(*raw, p + "mlp.gate.router_states_scale",
                        static_cast<size_t>(R) * 2, "BF16", pw.owned_raw,
                        pw.resident_bytes, stream, &lw.router_state_scale,
                        error))
            return fail(absl::StrCat("layer ", l, ": ", error));
        if (!UploadView(*raw, p + "mlp.gate.balancing_biases",
                        static_cast<size_t>(pw.top.router_classes) * 4, "F32",
                        pw.owned_raw, pw.resident_bytes, stream,
                        &lw.router_balancing, error))
            return fail(absl::StrCat("layer ", l, ": ", error));

        const fs::path expert_dir =
            base / "experts" / absl::StrCat("layer_", l);
        lw.experts.assign(static_cast<size_t>(E), ZayaExpertWeights{});
        std::vector<lsx_nvfp4::LsxExpertPtrRow> gate_rows(
            static_cast<size_t>(E));
        std::vector<lsx_nvfp4::LsxExpertPtrRow> up_rows(
            static_cast<size_t>(E));
        std::vector<lsx_nvfp4::LsxExpertPtrRow> down_rows(
            static_cast<size_t>(E));
        std::vector<lsx_nvfp4::LsxExpertPtrRow> gate_res_rows(
            static_cast<size_t>(E));
        std::vector<lsx_nvfp4::LsxExpertPtrRow> up_res_rows(
            static_cast<size_t>(E));
        std::vector<lsx_nvfp4::LsxExpertPtrRow> down_res_rows(
            static_cast<size_t>(E));
        std::vector<gemv::Int8WeightPtrRow> gate_i8_rows(
            static_cast<size_t>(E));
        std::vector<gemv::Int8WeightPtrRow> up_i8_rows(
            static_cast<size_t>(E));
        std::vector<gemv::Int8WeightPtrRow> down_i8_rows(
            static_cast<size_t>(E));
        auto read_expert = [&](const fs::path &path, const char *kind,
                               PackedExpert &out) {
            auto pe = UnpackExpertRecord(path);
            if (!pe.ok()) {
                fail(absl::StrCat("cannot read ", kind, " ", path.string(),
                                  ": ", pe.status().ToString()));
                return false;
            }
            if (pe->w1_packed.empty() || pe->w2_packed.empty() ||
                pe->w3_packed.empty()) {
                fail(absl::StrCat("empty ", kind, " payload: ",
                                  path.string()));
                return false;
            }
            out = std::move(*pe);
            return true;
        };
        for (int e_idx = 0; e_idx < E; ++e_idx) {
            const fs::path path =
                expert_dir / absl::StrCat("exp_", e_idx, ".arrow");
            PackedExpert pe;
            if (!read_expert(path, "expert", pe)) return false;

            auto &ew = lw.experts[static_cast<size_t>(e_idx)];
            const std::string where =
                absl::StrCat("layer ", l, " expert ", e_idx);
            const ExpertEncoding this_encoding =
                pe.dtype == "I8"
                    ? ExpertEncoding::kInt8
                    : (pe.dtype == "NVFP4" ? ExpertEncoding::kNvfp4
                                           : ExpertEncoding::kUnknown);
            if (this_encoding == ExpertEncoding::kUnknown)
                return fail(where + ": unknown expert dtype " + pe.dtype);
            if (expert_encoding == ExpertEncoding::kUnknown)
                expert_encoding = this_encoding;
            else if (this_encoding != expert_encoding)
                return fail(where +
                            ": expert encoding differs from the rest of the "
                            "artifact (mixed int8/nvfp4 tree)");

            const fs::path res_path =
                ZayaExpertResidualArrowPath(base, l, e_idx);
            if (this_encoding == ExpertEncoding::kInt8) {
                if (fs::exists(res_path))
                    return fail(where +
                                ": int8 expert tree must not contain a "
                                "residual file");
                if (!UploadExpertInt8Plane(pe.w1_packed, pe.w1_scales, I, H,
                                           stream, ew.gate_i8,
                                           pw.resident_bytes, error) ||
                    !UploadExpertInt8Plane(pe.w2_packed, pe.w2_scales, H, I,
                                           stream, ew.down_i8,
                                           pw.resident_bytes, error) ||
                    !UploadExpertInt8Plane(pe.w3_packed, pe.w3_scales, I, H,
                                           stream, ew.up_i8,
                                           pw.resident_bytes, error))
                    return fail(where + ": " + error);
                gate_i8_rows[static_cast<size_t>(e_idx)] = {
                    static_cast<const int8_t *>(ew.gate_i8.d_data),
                    ew.gate_i8.d_scale};
                up_i8_rows[static_cast<size_t>(e_idx)] = {
                    static_cast<const int8_t *>(ew.up_i8.d_data),
                    ew.up_i8.d_scale};
                down_i8_rows[static_cast<size_t>(e_idx)] = {
                    static_cast<const int8_t *>(ew.down_i8.d_data),
                    ew.down_i8.d_scale};
                continue;
            }

            const bool have_res = fs::exists(res_path);
            if (!residual_known) {
                residual_mode = have_res;
                residual_known = true;
            }
            if (have_res != residual_mode)
                return fail(absl::StrCat(
                    "layer ", l, " expert ", e_idx,
                    ": residual file presence differs from the rest of the "
                    "artifact (broken or mixed residual tree)"));

            PackedExpert rp;
            if (residual_mode && !read_expert(res_path, "residual", rp))
                return false;

            if (!UploadExpertPlane(pe.w1_packed, pe.w1_scales, I, H,
                                   pe.w1_global_scale, stream, ew.gate,
                                   pw.resident_bytes, error) ||
                !UploadExpertPlane(pe.w2_packed, pe.w2_scales, H, I,
                                   pe.w2_global_scale, stream, ew.down,
                                   pw.resident_bytes, error) ||
                !UploadExpertPlane(pe.w3_packed, pe.w3_scales, I, H,
                                   pe.w3_global_scale, stream, ew.up,
                                   pw.resident_bytes, error))
                return fail(where + ": " + error);

            gate_rows[static_cast<size_t>(e_idx)] = {ew.gate.d_packed,
                                                    ew.gate.d_scales,
                                                    ew.gate.global_scale};
            up_rows[static_cast<size_t>(e_idx)] = {ew.up.d_packed,
                                                  ew.up.d_scales,
                                                  ew.up.global_scale};
            down_rows[static_cast<size_t>(e_idx)] = {ew.down.d_packed,
                                                    ew.down.d_scales,
                                                    ew.down.global_scale};
            if (residual_mode) {
                if (!UploadExpertPlane(rp.w1_packed, rp.w1_scales, I, H,
                                       rp.w1_global_scale, stream, ew.gate_res,
                                       pw.resident_bytes, error) ||
                    !UploadExpertPlane(rp.w2_packed, rp.w2_scales, H, I,
                                       rp.w2_global_scale, stream, ew.down_res,
                                       pw.resident_bytes, error) ||
                    !UploadExpertPlane(rp.w3_packed, rp.w3_scales, I, H,
                                       rp.w3_global_scale, stream, ew.up_res,
                                       pw.resident_bytes, error))
                    return fail(where + " residual: " + error);
                gate_res_rows[static_cast<size_t>(e_idx)] = {
                    ew.gate_res.d_packed, ew.gate_res.d_scales,
                    ew.gate_res.global_scale};
                up_res_rows[static_cast<size_t>(e_idx)] = {
                    ew.up_res.d_packed, ew.up_res.d_scales,
                    ew.up_res.global_scale};
                down_res_rows[static_cast<size_t>(e_idx)] = {
                    ew.down_res.d_packed, ew.down_res.d_scales,
                    ew.down_res.global_scale};
            }
        }
        const size_t int8_table_bytes =
            static_cast<size_t>(E) * sizeof(gemv::Int8WeightPtrRow);
        if (expert_encoding == ExpertEncoding::kInt8) {
            auto upload_i8_table =
                [&](std::vector<gemv::Int8WeightPtrRow> &rows,
                    const gemv::Int8WeightPtrRow **dst) {
                    void *p = nullptr;
                    cudaError_t e = cudaMalloc(&p, int8_table_bytes);
                    if (e != cudaSuccess) {
                        error = absl::StrCat("int8 expert table cudaMalloc: ",
                                             cudaGetErrorString(e));
                        return false;
                    }
                    e = cudaMemcpyAsync(p, rows.data(), int8_table_bytes,
                                        cudaMemcpyHostToDevice, stream);
                    if (e != cudaSuccess) {
                        cudaFree(p);
                        error = absl::StrCat("int8 expert table copy: ",
                                             cudaGetErrorString(e));
                        return false;
                    }
                    pw.owned_tables.push_back(p);
                    pw.resident_bytes += int8_table_bytes;
                    *dst = static_cast<const gemv::Int8WeightPtrRow *>(p);
                    return true;
                };
            if (!upload_i8_table(gate_i8_rows, &lw.d_gate_i8_rows) ||
                !upload_i8_table(up_i8_rows, &lw.d_up_i8_rows) ||
                !upload_i8_table(down_i8_rows, &lw.d_down_i8_rows))
                return fail(absl::StrCat("layer ", l, ": ", error));
        } else {
        const size_t table_bytes =
            static_cast<size_t>(E) * sizeof(lsx_nvfp4::LsxExpertPtrRow);
        auto upload_table = [&](std::vector<lsx_nvfp4::LsxExpertPtrRow> &rows,
                                const lsx_nvfp4::LsxExpertPtrRow **dst) {
            void *p = nullptr;
            cudaError_t e = cudaMalloc(&p, table_bytes);
            if (e != cudaSuccess) {
                error = absl::StrCat("expert table cudaMalloc: ",
                                     cudaGetErrorString(e));
                return false;
            }
            e = cudaMemcpyAsync(p, rows.data(), table_bytes,
                                cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) {
                cudaFree(p);
                error = absl::StrCat("expert table copy: ",
                                     cudaGetErrorString(e));
                return false;
            }
            pw.owned_tables.push_back(p);
            pw.resident_bytes += table_bytes;
            *dst = static_cast<const lsx_nvfp4::LsxExpertPtrRow *>(p);
            return true;
        };
        if (!upload_table(gate_rows, &lw.d_gate_rows) ||
            !upload_table(up_rows, &lw.d_up_rows) ||
            !upload_table(down_rows, &lw.d_down_rows))
            return fail(absl::StrCat("layer ", l, ": ", error));
        if (residual_mode &&
            (!upload_table(gate_res_rows, &lw.d_gate_res_rows) ||
             !upload_table(up_res_rows, &lw.d_up_res_rows) ||
             !upload_table(down_res_rows, &lw.d_down_res_rows)))
            return fail(absl::StrCat("layer ", l, " residual: ", error));
        }

        // Unified memory: the weights are now device-resident, so drop the
        // clean mmap page cache for this layer before the next one is read.
        // On a 15.29 GiB Orin the page cache competes with cudaMalloc; leaving
        // every tensor resident while continuing the load is what turned a
        // fitting 8.3 GiB artifact into a layer-36 ENOMEM.
        (void)ReleaseFilePages(layer_path);
        for (int e_idx = 0; e_idx < E; ++e_idx) {
            (void)ReleaseFilePages(
                expert_dir / absl::StrCat("exp_", e_idx, ".arrow"));
            if (residual_mode)
                (void)ReleaseFilePages(
                    ZayaExpertResidualArrowPath(base, l, e_idx));
        }
    }

    const cudaError_t sync = cudaStreamSynchronize(stream);
    if (sync != cudaSuccess) {
        return fail(absl::StrCat("weight upload sync: ",
                                 cudaGetErrorString(sync)));
    }
    return true;
}

} // namespace zaya
} // namespace lsxcommon
