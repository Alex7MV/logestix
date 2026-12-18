// Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview converter (Model Ingestion
// Protocol stages 1-2). See mistral_moe_flash_convert.h for the layout policy.

#include "lsxcommon/mistral_moe_flash_convert.h"

#include "mistral_moe_flash_constants.h"

#include "lsxcommon/config_json.h"
#include "lsxcommon/converter.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/match.h>
#include <absl/strings/numbers.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <absl/strings/str_join.h>
#include <absl/strings/str_split.h>
#include <absl/strings/strip.h>
#include <simdjson.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

namespace lsxcommon {
namespace mistral_flash {

namespace {

namespace fs = std::filesystem;
namespace frozen = lsxcommon::mistral_flash::frozen;

std::string ReadText(const fs::path &p)
{
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool GetInt(simdjson::dom::element o, const char *key, int &out)
{
    int64_t v = 0;
    if (o[key].get_int64().get(v) != simdjson::SUCCESS) return false;
    out = static_cast<int>(v);
    return true;
}
int GetIntOr(simdjson::dom::element o, const char *key, int dflt)
{
    int v = dflt;
    return GetInt(o, key, v) ? v : dflt;
}
bool GetDouble(simdjson::dom::element o, const char *key, double &out)
{
    double d = 0.0;
    if (o[key].get_double().get(d) == simdjson::SUCCESS)
    {
        out = d;
        return true;
    }
    int64_t i = 0;
    if (o[key].get_int64().get(i) == simdjson::SUCCESS)
    {
        out = static_cast<double>(i);
        return true;
    }
    return false;
}
bool GetString(simdjson::dom::element o, const char *key, std::string &out)
{
    std::string_view sv;
    if (o[key].get_string().get(sv) != simdjson::SUCCESS) return false;
    out.assign(sv.data(), sv.size());
    return true;
}
bool GetBool(simdjson::dom::element o, const char *key, bool &out)
{
    return o[key].get_bool().get(out) == simdjson::SUCCESS;
}

} // namespace

// ── pattern ─────────────────────────────────────────────────────────────────

bool parse_mistral_flash_pattern(const std::string &pattern,
                                std::vector<std::string> &layer_types,
                                std::vector<std::string> &ffn_layer_types,
                                std::vector<int> &sublayer_block,
                                std::string &error)
{
    layer_types.clear();
    ffn_layer_types.clear();
    sublayer_block.clear();
    if (pattern.empty())
    {
        error = "empty hybrid_layer_pattern";
        return false;
    }
    int block = -1;
    for (size_t i = 0; i < pattern.size(); ++i)
    {
        const char c = pattern[i];
        if (c == 'M' || c == '*')
        {
            layer_types.emplace_back(c == 'M' ? "linear" : "full");
            ffn_layer_types.emplace_back("none");
            block = static_cast<int>(layer_types.size()) - 1;
            sublayer_block.push_back(block);
        }
        else if (c == '-' || c == 'E')
        {
            if (block < 0)
            {
                error = absl::StrFormat(
                    "sublayer %d (%c) has no preceding mixer", static_cast<int>(i),
                    c);
                return false;
            }
            if (ffn_layer_types[static_cast<size_t>(block)] != "none")
            {
                error = absl::StrFormat(
                    "sublayer %d (%c) gives block %d a second FFN",
                    static_cast<int>(i), c, block);
                return false;
            }
            ffn_layer_types[static_cast<size_t>(block)] =
                c == '-' ? "dense" : "moe";
            sublayer_block.push_back(block);
        }
        else
        {
            error = absl::StrFormat("unexpected symbol '%c' at %d", c,
                                    static_cast<int>(i));
            return false;
        }
    }
    if (layer_types.empty())
    {
        error = "pattern has no mixer blocks";
        return false;
    }
    return true;
}

// ── tensor classifier ───────────────────────────────────────────────────────

FlashParsedTensor mistral_flash_classify(const std::string &name)
{
    FlashParsedTensor r;
    using K = FlashTensorKind;

    if (name == "tok_embeddings.weight" || name == "output.weight" ||
        name == "norm.weight" || name == "wide_residual_readout.read_logit")
    {
        r.kind = K::Global;
        r.base = name;
        return r;
    }
    if (absl::StartsWith(name, "vision_encoder.") ||
        absl::StartsWith(name, "vision_language_adapter.") ||
        absl::StartsWith(name, "patch_merger.") ||
        name == "pre_mm_projector_norm.weight")
    {
        r.kind = K::Ballast;
        r.is_ballast_mtp = false;
        r.base = name;
        return r;
    }
    if (absl::StartsWith(name, "mtp_layers.") ||
        absl::StartsWith(name, "mtp_linear.") ||
        absl::StartsWith(name, "mtp_norm.") ||
        absl::StartsWith(name, "mtp_norm_e.") ||
        absl::StartsWith(name, "mtp_norm_h."))
    {
        r.kind = K::Ballast;
        r.is_ballast_mtp = true;
        r.base = name;
        return r;
    }

    if (!absl::StartsWith(name, "layers."))
    {
        r.kind = K::Unknown;
        return r;
    }
    const size_t dot = name.find('.', 7);
    if (dot == std::string::npos)
    {
        r.kind = K::Unknown;
        return r;
    }
    int sub = -1;
    if (!absl::SimpleAtoi(name.substr(7, dot - 7), &sub))
    {
        r.kind = K::Unknown;
        return r;
    }
    r.sublayer = sub;
    const std::string rest = name.substr(dot + 1);

    // Routed experts: experts.<E>.{w1,w2}.{weight,weight_scale}
    if (absl::StartsWith(rest, "experts."))
    {
        const size_t e_dot = rest.find('.', 8);
        if (e_dot == std::string::npos)
        {
            r.kind = K::Unknown;
            return r;
        }
        int e = -1;
        if (!absl::SimpleAtoi(rest.substr(8, e_dot - 8), &e) || e < 0)
        {
            r.kind = K::Unknown;
            return r;
        }
        const std::string tail = rest.substr(e_dot + 1);
        int proj = 0;
        bool scale = false;
        if (tail == "w1.weight") { proj = 1; scale = false; }
        else if (tail == "w1.weight_scale") { proj = 1; scale = true; }
        else if (tail == "w2.weight") { proj = 2; scale = false; }
        else if (tail == "w2.weight_scale") { proj = 2; scale = true; }
        else
        {
            r.kind = K::Unknown;
            return r;
        }
        r.kind = K::ExpertProj;
        r.expert = e;
        r.expert_proj = proj;
        r.scale = scale;
        r.base = absl::StrCat("experts.", e, scale ? ".scale" : ".weight");
        return r;
    }

    // Global attention scalars -> F32 in the artifact.
    if (rest == "attention.decay.A_log" || rest == "attention.decay.dt_bias")
    {
        r.kind = K::RawF32;
        r.base = rest;
        return r;
    }
    if (rest == "attention_connection.reader.read_logit")
    {
        r.kind = K::RawF32;
        r.base = "attn_read_logit";
        return r;
    }
    if (rest == "attention_connection.writer.write_logit")
    {
        r.kind = K::RawF32;
        r.base = "attn_write_logit";
        return r;
    }
    if (rest == "attention_connection.writer.discount.retention_logit")
    {
        r.kind = K::RawF32;
        r.base = "attn_retention_logit";
        return r;
    }
    if (rest == "ffn_connection.reader.read_logit")
    {
        r.kind = K::RawF32;
        r.base = "ffn_read_logit";
        return r;
    }
    if (rest == "ffn_connection.writer.write_logit")
    {
        r.kind = K::RawF32;
        r.base = "ffn_write_logit";
        return r;
    }
    if (rest == "ffn_connection.writer.discount.retention_logit")
    {
        r.kind = K::RawF32;
        r.base = "ffn_retention_logit";
        return r;
    }
    if (rest == "shortcut_moe_reader.read_logit")
    {
        r.kind = K::RawF32;
        r.base = "shortcut_read_logit";
        return r;
    }

    static const char *kRawRest[] = {
        "attention_norm.weight",
        "ffn_norm.weight",
        "shortcut_moe_pre_norm.weight",
        "gate.weight",
        "router_biases",
        "routed_expert_down_proj.weight",
        "routed_expert_norm.weight",
        "routed_expert_up_proj.weight",
        "attention.q_conv1d.weight",
        "attention.k_conv1d.weight",
        "attention.v_conv1d.weight",
        "attention.w_decay.weight",
        "attention.w_beta.weight",
        "attention.o_norm.weight",
        "attention.wo_gate.weight",
        "attention.indexer.q_input_norm.weight",
        "attention.indexer.q_input_norm.bias",
        "attention.indexer.k_norm.weight",
        "attention.indexer.k_norm.bias",
        "attention.indexer.wk.weight",
        "attention.indexer.weights_proj.weight",
    };
    for (const char *s : kRawRest)
    {
        if (rest == s)
        {
            r.kind = K::RawBf16;
            r.base = rest;
            return r;
        }
    }

    if (rest == "attention.wq.weight" || rest == "attention.wk.weight" ||
        rest == "attention.wv.weight" || rest == "attention.wo.weight")
    {
        r.kind = K::AttnProj;
        r.base = rest;
        return r;
    }
    if (rest == "attention.wq.qscale_weight" ||
        rest == "attention.wk.qscale_weight" ||
        rest == "attention.wv.qscale_weight" ||
        rest == "attention.wo.qscale_weight" ||
        rest == "attention.indexer.wq_b.qscale_weight" ||
        rest == "ffn.ffn.w1.qscale_weight" ||
        rest == "ffn.ffn.w2.qscale_weight" ||
        rest == "shared_experts.w1.qscale_weight" ||
        rest == "shared_experts.w2.qscale_weight")
    {
        r.kind = K::QScale;
        r.base = rest;
        return r;
    }
    if (rest == "attention.indexer.wq_b.weight" ||
        rest == "ffn.ffn.w1.weight" || rest == "ffn.ffn.w2.weight" ||
        rest == "shared_experts.w1.weight" || rest == "shared_experts.w2.weight")
    {
        r.kind = K::Nvfp4Proj;
        r.base = rest;
        return r;
    }
    r.kind = K::Unknown;
    return r;
}

// ── params.json ─────────────────────────────────────────────────────────────

FlashTopology parse_mistral_flash_params(const std::string &input_dir)
{
    FlashTopology top;
    const fs::path path = fs::path(input_dir) / "params.json";
    const std::string body = ReadText(path);
    if (body.empty())
    {
        top.error_msg = "cannot read " + path.string();
        return top;
    }
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    auto perr = parser.parse(simdjson::padded_string(body)).get(root);
    if (perr != simdjson::SUCCESS)
    {
        top.error_msg = "params.json parse error: " +
                        std::string(simdjson::error_message(perr));
        return top;
    }
    auto fail = [&top](const std::string &why) {
        top.error_msg = why;
        return top;
    };
    top.hidden = GetIntOr(root, "dim", 0);
    const int n_layers_src = GetIntOr(root, "n_layers", 0);
    top.vocab = GetIntOr(root, "vocab_size", 0);
    top.heads = GetIntOr(root, "n_heads", 0);
    top.kv_heads = GetIntOr(root, "n_kv_heads", 0);
    top.head_dim = GetIntOr(root, "head_dim", 0);
    top.dense_inter = GetIntOr(root, "hidden_dim", 0);
    if (!GetDouble(root, "norm_eps", top.rms_eps)) top.rms_eps = 0.0;
    top.max_context = GetIntOr(root, "max_position_embeddings", 0);
    bool tied = false;
    if (GetBool(root, "tied_embeddings", tied) && tied)
        return fail("tied_embeddings=true is not supported");
    std::string nope, ffn_type, naming;
    if (!GetString(root, "ffn_type", ffn_type) || ffn_type != "squared_relu")
        return fail("ffn_type must be 'squared_relu'");
    if (!GetDouble(root, "squared_relu_tanh_clamp_scale", top.act_clamp_scale))
        return fail("squared_relu_tanh_clamp_scale missing");
    if (GetString(root, "nope", nope) && nope != "nope")
        return fail("nope must be 'nope' (no RoPE contour)");
    if (GetString(root, "layer_naming_convention", naming) &&
        naming != "megatron")
        return fail("layer_naming_convention must be 'megatron'");
    if (!GetString(root, "hybrid_layer_pattern", top.hybrid_pattern))
        return fail("hybrid_layer_pattern missing");
    std::vector<int> sublayer_block;
    std::string perr2;
    if (!parse_mistral_flash_pattern(top.hybrid_pattern, top.layer_types,
                                    top.ffn_layer_types, sublayer_block,
                                    perr2))
        return fail("hybrid_layer_pattern: " + perr2);
    if (static_cast<int>(top.hybrid_pattern.size()) != n_layers_src)
        return fail(absl::StrFormat(
            "hybrid_layer_pattern length %d != n_layers %d",
            static_cast<int>(top.hybrid_pattern.size()), n_layers_src));
    top.sublayers = n_layers_src;
    top.layers = static_cast<int>(top.layer_types.size());
    top.indexer_layers.assign(static_cast<size_t>(top.layers), 0);

    // dsa block
    {
        simdjson::dom::object dsa;
        if (root["dsa"].get_object().get(dsa) != simdjson::SUCCESS)
            return fail("dsa block missing");
        top.index_topk = GetIntOr(dsa, "topk", 0);
        top.index_heads = GetIntOr(dsa, "n_heads", 0);
        top.index_head_dim = GetIntOr(dsa, "head_dim", 0);
        double idx_eps = 1e-6;
        GetDouble(dsa, "norm_eps", idx_eps);
        std::string sharing;
        if (!GetString(dsa, "sharing", sharing))
            return fail("dsa.sharing missing");
        std::vector<std::string> share = absl::StrSplit(sharing, ',');
        if (static_cast<int>(share.size()) != top.sublayers)
            return fail(absl::StrFormat("dsa.sharing length %d != n_layers %d",
                                        static_cast<int>(share.size()),
                                        top.sublayers));
        // Assign each block its mixer sublayer's sharing mode.
        for (int s = 0; s < top.sublayers; ++s)
        {
            const char c = top.hybrid_pattern[static_cast<size_t>(s)];
            if (c != 'M' && c != '*') continue;
            const int b = sublayer_block[static_cast<size_t>(s)];
            const std::string &mode = share[static_cast<size_t>(s)];
            if (top.layer_types[static_cast<size_t>(b)] == "full")
            {
                if (mode != "full")
                    return fail(absl::StrFormat(
                        "full-attention block %d has dsa.sharing '%s' at "
                        "sublayer %d (expected 'full')", b, mode, s));
                top.indexer_layers[static_cast<size_t>(b)] = 1;
            }
            else if (mode != "off")
            {
                return fail(absl::StrFormat(
                    "GDP block %d has dsa.sharing '%s' at sublayer %d "
                    "(expected 'off')", b, mode, s));
            }
        }
        bool fp8_idx = false, fp8_kv = false;
        if (!GetBool(dsa, "fp8_indexer", fp8_idx) || !fp8_idx)
            return fail("dsa.fp8_indexer must be true");
        if (!GetBool(dsa, "fp8_kv_cache", fp8_kv) || !fp8_kv)
            return fail("dsa.fp8_kv_cache must be true");
        bool ssmax = false;
        if (GetBool(dsa, "ssmax_scaling", ssmax) && ssmax)
            return fail("dsa.ssmax_scaling=true is not supported");
    }

    // moe block
    {
        simdjson::dom::object moe;
        if (root["moe"].get_object().get(moe) != simdjson::SUCCESS)
            return fail("moe block missing");
        top.num_experts = GetIntOr(moe, "num_experts", 0);
        top.top_k = GetIntOr(moe, "num_experts_per_tok", 0);
        top.moe_inter = GetIntOr(moe, "expert_hidden_dim", 0);
        top.routed_latent = GetIntOr(moe, "expert_latent_dim", 0);
        const int shared = GetIntOr(moe, "num_shared_experts", 0);
        if (shared != 1) return fail("num_shared_experts must be 1");
        top.shared_inter = top.moe_inter * shared;
        if (!GetDouble(moe, "routed_scale", top.routed_scale))
            return fail("moe.routed_scale missing");
        std::string renorm, bias_space, fake_quant;
        if (!GetString(moe, "renorm_strategy", renorm) ||
            renorm != "NORMALIZED_SIGMOID")
            return fail("moe.renorm_strategy must be NORMALIZED_SIGMOID");
        if (!GetString(moe, "router_bias_space", bias_space) ||
            bias_space != "logit")
            return fail("moe.router_bias_space must be 'logit'");
        top.router_bias_logit = 1;
        bool use_bias = false, latent_norm = false, pos1 = false;
        if (!GetBool(moe, "use_load_balancing_bias", use_bias) || !use_bias)
            return fail("moe.use_load_balancing_bias must be true");
        if (!GetBool(moe, "expert_latent_rms_norm", latent_norm) ||
            !latent_norm)
            return fail("moe.expert_latent_rms_norm must be true");
        if (!GetBool(moe, "shortcut_moe_pos1", pos1) || !pos1)
            return fail("moe.shortcut_moe_pos1 must be true");
        if (GetString(moe, "experts_fake_quant", fake_quant) &&
            fake_quant != "mxfp4")
            return fail("moe.experts_fake_quant must be 'mxfp4'");
        if (top.num_experts <= 0 || top.top_k <= 0 ||
            top.top_k > top.num_experts || top.top_k > 16)
            return fail("bad moe expert/top-k geometry");
    }

    // gdp block
    {
        simdjson::dom::object gdp;
        if (root["gdp"].get_object().get(gdp) != simdjson::SUCCESS)
            return fail("gdp block missing");
        top.gdp_heads = GetIntOr(gdp, "n_qk_heads", 0);
        const int v_heads = GetIntOr(gdp, "n_v_heads", 0);
        top.gdp_k_head = GetIntOr(gdp, "qk_head_dim", 0);
        top.gdp_v_head = GetIntOr(gdp, "v_head_dim", 0);
        top.conv_kernel = GetIntOr(gdp, "conv_kernel_size", 0);
        top.gdp_householder = GetIntOr(gdp, "num_householder", 0);
        if (v_heads != top.gdp_heads)
            return fail("gdp n_v_heads != n_qk_heads is not supported");
        std::string gate;
        if (!GetString(gdp, "output_gate", gate) || gate != "mamba2")
            return fail("gdp.output_gate must be 'mamba2'");
        simdjson::dom::object decay;
        if (gdp["decay"].get_object().get(decay) != simdjson::SUCCESS)
            return fail("gdp.decay block missing");
        {
            std::string act;
            if (GetString(decay, "activation", act) && act != "softplus")
                return fail("gdp.decay.activation must be 'softplus'");
            simdjson::dom::element lb;
            double lbv = 0.0;
            if (decay["lower_bound"].get(lb) != simdjson::SUCCESS ||
                lb.type() == simdjson::dom::element_type::NULL_VALUE)
                return fail("gdp.decay.lower_bound must be -20.0");
            if (lb.get_double().get(lbv) != simdjson::SUCCESS)
            {
                int64_t li = 0;
                if (lb.get_int64().get(li) != simdjson::SUCCESS)
                    return fail("gdp.decay.lower_bound must be numeric");
                lbv = static_cast<double>(li);
            }
            if (static_cast<float>(lbv) != frozen::kGdpDecayLowerBound)
                return fail("gdp.decay.lower_bound must be -20.0");
            top.gdp_decay_lower_bound = lbv;
        }
        if (top.gdp_heads <= 0 || top.gdp_k_head <= 0 ||
            top.gdp_v_head <= 0 || top.gdp_householder <= 0 ||
            top.conv_kernel != 4)
            return fail("unsupported gdp geometry (conv kernel must be 4)");
    }

    // residual block
    {
        simdjson::dom::object residual, wide, retention;
        if (root["residual"].get_object().get(residual) != simdjson::SUCCESS ||
            residual["wide_residual"].get_object().get(wide) !=
                simdjson::SUCCESS)
            return fail("residual.wide_residual block missing");
        top.residual_streams = GetIntOr(wide, "num_residuals", 0);
        if (wide["retention"].get_object().get(retention) !=
            simdjson::SUCCESS)
            return fail("residual.wide_residual.retention missing");
        if (!GetDouble(retention, "max_forget", top.max_forget))
            return fail("residual.wide_residual.retention.max_forget missing");
        if (top.residual_streams != 3)
            return fail("residual.wide_residual.num_residuals must be 3");
    }

    if (top.hidden <= 0 || top.vocab <= 0 || top.heads <= 0 ||
        top.head_dim <= 0 || top.dense_inter <= 0 || top.moe_inter <= 0 ||
        top.routed_latent <= 0 || top.index_heads <= 0 ||
        top.index_head_dim <= 0 || top.index_topk <= 0 ||
        top.rms_eps <= 0.0 || top.act_clamp_scale <= 0.0 ||
        top.max_forget < 0.0)
        return fail("params.json missing required geometry fields");
    if (top.routed_latent % 32 != 0 || top.moe_inter % 32 != 0)
        return fail("expert latent/intermediate must be multiples of 32 "
                    "(MXFP4 block layout)");
    top.bos_id = frozen::kBosId;
    top.eos_id = frozen::kEosId;
    top.pad_id = frozen::kPadId;
    top.unk_id = frozen::kUnkId;
    top.tokenizer_kind = frozen::kTokenizerKind;
    return top;
}

namespace {

bool CheckFrozen(const FlashTopology &top, std::string &why)
{
    auto bad = [&why](const std::string &msg) {
        why = msg;
        return false;
    };
    if (top.hybrid_pattern != frozen::kHybridPattern)
        return bad("hybrid_layer_pattern differs from the frozen pattern");
    if (top.hidden != frozen::kHidden)
        return bad(absl::StrFormat("hidden %d != %d", top.hidden,
                                   frozen::kHidden));
    if (top.layers != frozen::kLayers)
        return bad(absl::StrFormat("blocks %d != %d", top.layers,
                                   frozen::kLayers));
    if (top.sublayers != frozen::kSublayers)
        return bad(absl::StrFormat("sublayers %d != %d", top.sublayers,
                                   frozen::kSublayers));
    if (top.vocab != frozen::kVocab)
        return bad(absl::StrFormat("vocab %d != %d", top.vocab, frozen::kVocab));
    if (top.heads != frozen::kFullHeads || top.kv_heads != frozen::kFullKvHeads ||
        top.head_dim != frozen::kFullHeadDim)
        return bad("full attention geometry mismatch");
    if (top.dense_inter != frozen::kDenseIntermediate ||
        top.moe_inter != frozen::kMoeIntermediate ||
        top.shared_inter != frozen::kSharedIntermediate ||
        top.routed_latent != frozen::kRoutedLatent)
        return bad("FFN/MoE geometry mismatch");
    if (top.num_experts != frozen::kNumExperts ||
        top.top_k != frozen::kTopK)
        return bad("expert count/top-k mismatch");
    if (static_cast<float>(top.routed_scale) != frozen::kRoutedScale)
        return bad("routed_scale mismatch");
    if (static_cast<float>(top.rms_eps) != frozen::kRmsEps)
        return bad("rms_eps mismatch");
    if (static_cast<float>(top.act_clamp_scale) != frozen::kActClampScale)
        return bad("activation clamp scale mismatch");
    if (static_cast<float>(top.max_forget) != frozen::kMaxForget)
        return bad("wide residual max_forget mismatch");
    if (top.router_bias_logit != frozen::kRouterBiasLogit)
        return bad("router_bias_space must be 'logit'");
    if (static_cast<float>(top.gdp_decay_lower_bound) !=
        frozen::kGdpDecayLowerBound)
        return bad("gdp.decay.lower_bound mismatch");
    if (top.gdp_heads != frozen::kGdpHeads ||
        top.gdp_k_head != frozen::kGdpKHeadDim ||
        top.gdp_v_head != frozen::kGdpVHeadDim ||
        top.gdp_householder != frozen::kGdpHouseholder ||
        top.conv_kernel != frozen::kConvKernel)
        return bad("GDP geometry mismatch");
    if (top.index_heads != frozen::kIndexHeads ||
        top.index_head_dim != frozen::kIndexHeadDim ||
        top.index_topk != frozen::kIndexTopk)
        return bad("indexer geometry mismatch");
    for (int b = 0; b < top.layers; ++b)
    {
        const bool want_full = frozen::kFullAttn[static_cast<size_t>(b)] != 0;
        if ((top.layer_types[static_cast<size_t>(b)] == "full") != want_full)
            return bad(absl::StrFormat("layer_types[%d] mismatch", b));
        const char *want_ffn =
            frozen::kFfn[static_cast<size_t>(b)] == 1
                ? "dense"
                : (frozen::kFfn[static_cast<size_t>(b)] == 2 ? "moe" : "none");
        if (top.ffn_layer_types[static_cast<size_t>(b)] != want_ffn)
            return bad(absl::StrFormat("ffn_layer_types[%d] mismatch", b));
        if (top.indexer_layers[static_cast<size_t>(b)] !=
            static_cast<int>(frozen::kIndexerLayer[static_cast<size_t>(b)]))
            return bad(absl::StrFormat("indexer_layers[%d] mismatch", b));
    }
    return true;
}

struct Loc {
    const SafetensorsModel::Shard *shard = nullptr;
    const TensorInfo *info = nullptr;
    bool valid() const { return shard && info; }
};

bool ShapeIs(const Loc &loc, std::initializer_list<int64_t> want)
{
    if (!loc.valid()) return false;
    if (loc.info->shape.size() != want.size()) return false;
    size_t i = 0;
    for (int64_t v : want)
    {
        if (loc.info->shape[i++] != v) return false;
    }
    return true;
}

std::string ShapeStr(const Loc &loc)
{
    return loc.valid() ? absl::StrFormat("[%s]",
                                         absl::StrJoin(loc.info->shape, ","))
                       : "<missing>";
}

bool RequireShape(const Loc &loc, const char *what,
                  std::initializer_list<int64_t> want, arrow::Status &err)
{
    if (ShapeIs(loc, want)) return true;
    const std::string want_s =
        absl::StrFormat("[%s]", absl::StrJoin(std::vector<int64_t>(want), ","));
    err = arrow::Status::Invalid(what, ": shape ", ShapeStr(loc),
                                 " != expected ", want_s);
    return false;
}

} // namespace

arrow::Status ConvertMistralFlashModel(const std::string &input_dir,
                                      const std::string &output_root)
{
    if (input_dir.empty() || output_root.empty())
        return arrow::Status::Invalid("input/output path not set");

    FlashTopology top = parse_mistral_flash_params(input_dir);
    if (!top.error_msg.empty())
        return arrow::Status::Invalid("Mistral 5 Flash params error: ",
                                      top.error_msg);
    const bool synthetic = SyntheticGeometryAllowed();
    if (!synthetic)
    {
        std::string why;
        if (!CheckFrozen(top, why))
            return arrow::Status::Invalid(
                "Mistral 5 Flash frozen geometry mismatch: ", why);
    }

    auto model = scan_directory(input_dir);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards in ", input_dir);

    absl::flat_hash_map<std::string, Loc> refs;
    size_t total_tensors = 0;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors)
        {
            refs[t.name] = Loc{&shard, &t};
            ++total_tensors;
        }

    std::vector<int> sublayer_block;
    {
        std::string perr;
        std::vector<std::string> lt, ft;
        if (!parse_mistral_flash_pattern(top.hybrid_pattern, lt, ft,
                                        sublayer_block, perr))
            return arrow::Status::Invalid(perr);
    }

    struct RawItem {
        std::string out_name;
        Loc loc;
        bool to_f32 = false;
    };
    struct MoEExpertRefs {
        Loc up, up_scale, down, down_scale;
        bool complete() const
        {
            return up.valid() && up_scale.valid() && down.valid() &&
                   down_scale.valid();
        }
    };
    struct BlockSpec {
        std::vector<RawItem> raw;
        std::vector<std::pair<std::string, Loc>> nvfp4;
        absl::flat_hash_map<std::string, Loc> raw_by_name;
        absl::flat_hash_set<std::string> nvfp4_names;
        std::vector<MoEExpertRefs> experts;
        absl::flat_hash_set<std::string> seen_raw;
    };
    std::vector<BlockSpec> blocks(static_cast<size_t>(top.layers));
    std::vector<RawItem> global_raw;
    absl::flat_hash_set<std::string> global_names;
    absl::flat_hash_set<std::string> qscale_names;
    int skipped_visual = 0;
    int skipped_mtp = 0;
    int mtp_counted_names = 0;

    auto add_raw = [](BlockSpec &bs, RawItem it) {
        bs.raw_by_name[it.out_name] = it.loc;
        bs.raw.push_back(std::move(it));
    };

    for (const auto &[name, loc] : refs)
    {
        const FlashParsedTensor p = mistral_flash_classify(name);
        switch (p.kind)
        {
        case FlashTensorKind::Unknown:
            return arrow::Status::Invalid("unrecognized tensor in Mistral 5 "
                                          "Flash checkpoint: ", name);
        case FlashTensorKind::Ballast:
            if (p.is_ballast_mtp) ++skipped_mtp;
            else ++skipped_visual;
            ++mtp_counted_names;
            continue;
        case FlashTensorKind::Global:
        {
            RawItem it;
            it.out_name = p.base;
            it.loc = loc;
            it.to_f32 = (p.base == "wide_residual_readout.read_logit");
            global_raw.push_back(std::move(it));
            global_names.insert(p.base);
            continue;
        }
        case FlashTensorKind::QScale:
            qscale_names.insert(name);
            continue;
        case FlashTensorKind::ExpertProj:
        {
            if (p.sublayer < 0 || p.sublayer >= top.sublayers)
                return arrow::Status::Invalid("tensor sublayer out of range: ",
                                              name);
            const int b = sublayer_block[static_cast<size_t>(p.sublayer)];
            if (top.ffn_layer_types[static_cast<size_t>(b)] != "moe")
                return arrow::Status::Invalid(
                    "routed expert tensor on a non-MoE block: ", name);
            if (p.expert < 0 || p.expert >= top.num_experts)
                return arrow::Status::Invalid("expert id out of range: ", name);
            auto &bs = blocks[static_cast<size_t>(b)];
            if (bs.experts.empty())
                bs.experts.resize(static_cast<size_t>(top.num_experts));
            auto &er = bs.experts[static_cast<size_t>(p.expert)];
            if (p.expert_proj == 1)
            {
                if (p.scale) er.up_scale = loc;
                else er.up = loc;
            }
            else
            {
                if (p.scale) er.down_scale = loc;
                else er.down = loc;
            }
            continue;
        }
        default:
            break;
        }
        if (p.sublayer < 0 || p.sublayer >= top.sublayers)
            return arrow::Status::Invalid("tensor sublayer out of range: ", name);
        const int b = sublayer_block[static_cast<size_t>(p.sublayer)];
        auto &bs = blocks[static_cast<size_t>(b)];
        const bool generic40 = p.kind == FlashTensorKind::RawBf16 &&
                               absl::StartsWith(name, "layers.") &&
                               name.find("attention.") != std::string::npos;
        (void)generic40;
        if (p.kind == FlashTensorKind::RawBf16 ||
            p.kind == FlashTensorKind::RawF32)
        {
            RawItem it;
            it.out_name = p.base;
            it.loc = loc;
            it.to_f32 = p.kind == FlashTensorKind::RawF32;
            if (!bs.raw_by_name.emplace(it.out_name, loc).second)
                return arrow::Status::Invalid("duplicate tensor ", it.out_name,
                                              " in block ", b);
            bs.raw.push_back(std::move(it));
            continue;
        }
        if (p.kind == FlashTensorKind::AttnProj)
        {
            if (top.layer_types[static_cast<size_t>(b)] == "full")
            {
                if (!bs.nvfp4_names.insert(p.base).second)
                    return arrow::Status::Invalid("duplicate tensor ", p.base,
                                                  " in block ", b);
                bs.nvfp4.emplace_back(p.base, loc);
            }
            else
            {
                RawItem it;
                it.out_name = p.base;
                it.loc = loc;
                if (!bs.raw_by_name.emplace(it.out_name, loc).second)
                    return arrow::Status::Invalid("duplicate tensor ",
                                                  it.out_name, " in block ", b);
                bs.raw.push_back(std::move(it));
            }
            continue;
        }
        if (p.kind == FlashTensorKind::Nvfp4Proj)
        {
            if (!bs.nvfp4_names.insert(p.base).second)
                return arrow::Status::Invalid("duplicate tensor ", p.base,
                                              " in block ", b);
            bs.nvfp4.emplace_back(p.base, loc);
            continue;
        }
    }

    // ── completeness + shape validation per block ──────────────────────────
    arrow::Status shape_err = arrow::Status::OK();
    const int H = top.hidden;
    const int qd = top.gdp_heads * top.gdp_k_head;
    const int kd = top.gdp_heads * top.gdp_householder * top.gdp_k_head;
    const int vd = top.gdp_heads * top.gdp_householder * top.gdp_v_head;
    const int od = top.gdp_heads * top.gdp_v_head;
    const int full_q = top.heads * top.head_dim;
    const int full_kv = top.kv_heads * top.head_dim;
    const int E = top.num_experts;
    int total_experts = 0;
    for (int b = 0; b < top.layers; ++b)
    {
        auto &bs = blocks[static_cast<size_t>(b)];
        const bool full = top.layer_types[static_cast<size_t>(b)] == "full";
        const std::string &ffn = top.ffn_layer_types[static_cast<size_t>(b)];
        const std::string tag = absl::StrCat("block ", b);

        auto need_raw = [&](const char *name,
                            std::initializer_list<int64_t> shape)
            -> arrow::Status {
            auto it = bs.raw_by_name.find(name);
            if (it == bs.raw_by_name.end())
                return arrow::Status::Invalid(tag, ": missing ", name);
            if (!RequireShape(it->second, absl::StrCat(tag, ".", name).c_str(),
                              shape, shape_err))
                return shape_err;
            return arrow::Status::OK();
        };
        auto need_nv = [&](const char *name,
                           std::initializer_list<int64_t> shape)
            -> arrow::Status {
            const Loc *loc = nullptr;
            for (const auto &e : bs.nvfp4)
                if (e.first == name) loc = &e.second;
            if (!loc)
                return arrow::Status::Invalid(tag, ": missing NVFP4 ", name);
            if (!RequireShape(*loc, absl::StrCat(tag, ".", name).c_str(), shape,
                              shape_err))
                return shape_err;
            if (loc->info->dtype != "BF16")
                return arrow::Status::Invalid(tag, ".", name,
                                              ": expected BF16 source, got ",
                                              loc->info->dtype);
            return arrow::Status::OK();
        };

        ARROW_RETURN_NOT_OK(need_raw("attention_norm.weight", {H}));
        ARROW_RETURN_NOT_OK(need_raw("attn_read_logit", {3}));
        ARROW_RETURN_NOT_OK(need_raw("attn_write_logit", {3}));
        ARROW_RETURN_NOT_OK(need_raw("attn_retention_logit", {3}));
        if (!full)
        {
            ARROW_RETURN_NOT_OK(need_raw("attention.decay.A_log", {top.gdp_heads}));
            ARROW_RETURN_NOT_OK(need_raw("attention.decay.dt_bias", {top.gdp_heads}));
            ARROW_RETURN_NOT_OK(need_raw("attention.q_conv1d.weight", {qd, 4}));
            ARROW_RETURN_NOT_OK(need_raw("attention.k_conv1d.weight", {kd, 4}));
            ARROW_RETURN_NOT_OK(need_raw("attention.v_conv1d.weight", {vd, 4}));
            ARROW_RETURN_NOT_OK(need_raw("attention.w_decay.weight",
                                         {top.gdp_heads, H}));
            ARROW_RETURN_NOT_OK(need_raw(
                "attention.w_beta.weight",
                {top.gdp_heads * top.gdp_householder, H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.o_norm.weight", {od}));
            ARROW_RETURN_NOT_OK(need_raw("attention.wq.weight", {qd, H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.wk.weight", {kd, H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.wv.weight", {vd, H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.wo.weight", {H, od}));
            ARROW_RETURN_NOT_OK(need_raw("attention.wo_gate.weight", {od, H}));
            for (const auto &e : bs.nvfp4)
                if (absl::StartsWith(e.first, "attention."))
                    return arrow::Status::Invalid(
                        tag, ": GDP block carries NVFP4 attention tensor ",
                        e.first);
        }
        else
        {
            ARROW_RETURN_NOT_OK(need_nv("attention.wq.weight", {full_q, H}));
            ARROW_RETURN_NOT_OK(need_nv("attention.wk.weight", {full_kv, H}));
            ARROW_RETURN_NOT_OK(need_nv("attention.wv.weight", {full_kv, H}));
            ARROW_RETURN_NOT_OK(need_nv("attention.wo.weight", {H, full_q}));
            ARROW_RETURN_NOT_OK(
                need_nv("attention.indexer.wq_b.weight",
                        {top.index_heads * top.index_head_dim, H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.indexer.q_input_norm.weight",
                                         {H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.indexer.q_input_norm.bias",
                                         {H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.indexer.k_norm.weight",
                                         {top.index_head_dim}));
            ARROW_RETURN_NOT_OK(need_raw("attention.indexer.k_norm.bias",
                                         {top.index_head_dim}));
            ARROW_RETURN_NOT_OK(need_raw("attention.indexer.wk.weight",
                                         {top.index_head_dim, H}));
            ARROW_RETURN_NOT_OK(need_raw("attention.indexer.weights_proj.weight",
                                         {top.index_heads, H}));
            // Ensure no GDP-only raw tensors leaked onto a full block.
            for (const char *bad :
                 {"attention.wq.weight", "attention.wk.weight",
                  "attention.wv.weight", "attention.wo.weight",
                  "attention.wo_gate.weight"})
                if (bs.raw_by_name.count(bad))
                    return arrow::Status::Invalid(
                        tag, ": full-attention block has raw ", bad);
        }

        if (ffn == "none")
        {
            if (bs.raw_by_name.count("ffn_norm.weight") ||
                !bs.nvfp4.empty())
                return arrow::Status::Invalid(
                    tag, ": no-FFN block carries FFN tensors");
        }
        else
        {
            ARROW_RETURN_NOT_OK(need_raw("ffn_norm.weight", {H}));
            ARROW_RETURN_NOT_OK(need_raw("ffn_read_logit", {3}));
            ARROW_RETURN_NOT_OK(need_raw("ffn_write_logit", {3}));
            ARROW_RETURN_NOT_OK(need_raw("ffn_retention_logit", {3}));
            if (ffn == "dense")
            {
                ARROW_RETURN_NOT_OK(need_nv("ffn.ffn.w1.weight",
                                            {top.dense_inter, H}));
                ARROW_RETURN_NOT_OK(need_nv("ffn.ffn.w2.weight",
                                            {H, top.dense_inter}));
            }
            else
            {
                ARROW_RETURN_NOT_OK(need_raw("gate.weight", {E, H}));
                ARROW_RETURN_NOT_OK(need_raw("router_biases", {E}));
                ARROW_RETURN_NOT_OK(need_raw("shortcut_moe_pre_norm.weight",
                                             {H}));
                ARROW_RETURN_NOT_OK(need_raw("shortcut_read_logit", {3}));
                ARROW_RETURN_NOT_OK(need_raw("routed_expert_down_proj.weight",
                                             {top.routed_latent, H}));
                ARROW_RETURN_NOT_OK(need_raw("routed_expert_norm.weight",
                                             {top.routed_latent}));
                ARROW_RETURN_NOT_OK(need_raw("routed_expert_up_proj.weight",
                                             {H, top.routed_latent}));
                ARROW_RETURN_NOT_OK(need_nv(
                    "shared_experts.w1.weight", {top.shared_inter, H}));
                ARROW_RETURN_NOT_OK(need_nv(
                    "shared_experts.w2.weight", {H, top.shared_inter}));
                if (static_cast<int>(bs.experts.size()) != E)
                    return arrow::Status::Invalid(
                        tag, ": expected ", E, " routed experts, found ",
                        bs.experts.size());
                for (int e = 0; e < E; ++e)
                {
                    const auto &er = bs.experts[static_cast<size_t>(e)];
                    if (!er.complete())
                        return arrow::Status::Invalid(
                            tag, ": expert ", e, " incomplete MXFP4 tensor set");
                    const std::string etag =
                        absl::StrCat(tag, ".experts.", e);
                    if (er.up.info->dtype != "U8" ||
                        er.up_scale.info->dtype != "U8" ||
                        er.down.info->dtype != "U8" ||
                        er.down_scale.info->dtype != "U8")
                        return arrow::Status::Invalid(
                            etag, ": routed expert tensors must be U8");
                    if (!RequireShape(er.up, absl::StrCat(etag, ".w1.weight").c_str(),
                                      {top.moe_inter, top.routed_latent / 2},
                                      shape_err) ||
                        !RequireShape(er.up_scale,
                                      absl::StrCat(etag, ".w1.weight_scale").c_str(),
                                      {top.moe_inter, top.routed_latent / 32},
                                      shape_err) ||
                        !RequireShape(er.down,
                                      absl::StrCat(etag, ".w2.weight").c_str(),
                                      {top.routed_latent, top.moe_inter / 2},
                                      shape_err) ||
                        !RequireShape(er.down_scale,
                                      absl::StrCat(etag, ".w2.weight_scale").c_str(),
                                      {top.routed_latent, top.moe_inter / 32},
                                      shape_err))
                        return shape_err;
                    ++total_experts;
                }
            }
        }
    }
    // Global completeness.
    for (const char *g : {"tok_embeddings.weight", "output.weight",
                          "norm.weight", "wide_residual_readout.read_logit"})
        if (!global_names.count(g))
            return arrow::Status::Invalid("missing global tensor ", g);

    top.total_experts = total_experts;
    top.skipped_visual = skipped_visual;
    top.skipped_mtp = skipped_mtp;
    // ── tokenizer BEFORE the first weight write ────────────────────────────
    const fs::path base = fs::path(output_root);
    const fs::path pinned_dir = base / "pinned";
    std::error_code ec;
    fs::create_directories(pinned_dir, ec);
    if (ec)
        return arrow::Status::IOError(pinned_dir.string(), ": ", ec.message());
    const fs::path tekken = fs::path(input_dir) / "tekken.json";
    bool tokenizer_ok = false;
    if (fs::is_regular_file(tekken))
    {
        TokenizerSpecialPolicy tok_policy;
        tok_policy.bos_id = frozen::kBosId;
        tok_policy.eos_id = frozen::kEosId;
        tok_policy.pad_id = frozen::kPadId;
        ARROW_RETURN_NOT_OK(integrity::BuildAndVerifyTokenizerTekken(
            tekken.string(), pinned_dir,
            integrity::TokenizerSpecialIds{.bos_required = true,
                                           .eos_required = true,
                                           .pad_required = true},
            tok_policy));
        tokenizer_ok = true;
    }
    else if (!synthetic)
    {
        return arrow::Status::Invalid("tekken.json not found in ", input_dir);
    }

    // ── dense side ────────────────────────────────────────────────────────
    auto read_loc = [&](const Loc &loc, std::vector<uint8_t> &out,
                        const char *what) -> arrow::Status {
        if (!loc.valid())
            return arrow::Status::Invalid("missing tensor for ", what);
        auto res = ReadTensorDataChecked(input_dir, *loc.shard, *loc.info);
        if (!res.ok())
            return arrow::Status::IOError(what, ": ", res.detail);
        out = std::move(res.bytes);
        return arrow::Status::OK();
    };
    auto to_f32_record = [](const std::string &name, const Loc &loc,
                            std::vector<uint8_t> &&bf16,
                            TensorRecord &out) -> arrow::Status {
        if (loc.info->dtype != "BF16" || bf16.size() % 2 != 0)
            return arrow::Status::Invalid(name, ": expected BF16 source, got ",
                                          loc.info->dtype);
        const int64_t n = static_cast<int64_t>(bf16.size() / 2);
        out.name = name;
        out.dtype = "F32";
        out.shape = loc.info->shape;
        out.data.resize(static_cast<size_t>(n) * 4);
        const auto *src = reinterpret_cast<const uint16_t *>(bf16.data());
        auto *dst = reinterpret_cast<float *>(out.data.data());
        for (int64_t i = 0; i < n; ++i)
        {
            uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&dst[i], &bits, 4);
        }
        return arrow::Status::OK();
    };

    std::vector<TensorRecord> global_records;
    for (auto &it : global_raw)
    {
        std::vector<uint8_t> data;
        ARROW_RETURN_NOT_OK(read_loc(it.loc, data, it.out_name.c_str()));
        const bool shape_ok =
            (it.out_name == "tok_embeddings.weight" ||
             it.out_name == "output.weight")
                ? RequireShape(it.loc, it.out_name.c_str(), {top.vocab, H},
                               shape_err)
                : (it.out_name == "norm.weight"
                       ? RequireShape(it.loc, it.out_name.c_str(), {H},
                                      shape_err)
                       : RequireShape(it.loc, it.out_name.c_str(), {3},
                                      shape_err));
        if (!shape_ok) return shape_err;
        if (it.to_f32)
        {
            TensorRecord rec;
            ARROW_RETURN_NOT_OK(to_f32_record(it.out_name, it.loc,
                                              std::move(data), rec));
            global_records.push_back(std::move(rec));
        }
        else
        {
            TensorRecord rec;
            rec.name = it.out_name;
            rec.dtype = it.loc.info->dtype;
            rec.shape = it.loc.info->shape;
            rec.data = std::move(data);
            global_records.push_back(std::move(rec));
        }
    }
    std::sort(global_records.begin(), global_records.end(),
              [](const TensorRecord &a, const TensorRecord &b) {
                  return a.name < b.name;
              });
    {
        auto batch = PinnedSchema::MakeBatchDraining(&global_records);
        ARROW_RETURN_NOT_OK(WriteBatch(batch, pinned_dir / "global.arrow"));
    }

    int total_pinned = static_cast<int>(global_records.size());
    for (int b = 0; b < top.layers; ++b)
    {
        auto &bs = blocks[static_cast<size_t>(b)];
        std::sort(bs.raw.begin(), bs.raw.end(),
                  [](const RawItem &a, const RawItem &b) {
                      return a.out_name < b.out_name;
                  });
        std::vector<TensorRecord> raw_records;
        for (auto &it : bs.raw)
        {
            std::vector<uint8_t> data;
            ARROW_RETURN_NOT_OK(read_loc(it.loc, data, it.out_name.c_str()));
            if (it.to_f32)
            {
                TensorRecord rec;
                ARROW_RETURN_NOT_OK(to_f32_record(it.out_name, it.loc,
                                                  std::move(data), rec));
                raw_records.push_back(std::move(rec));
            }
            else
            {
                TensorRecord rec;
                rec.name = it.out_name;
                rec.dtype = it.loc.info->dtype;
                rec.shape = it.loc.info->shape;
                rec.data = std::move(data);
                raw_records.push_back(std::move(rec));
            }
            ++total_pinned;
        }
        if (!raw_records.empty())
            ARROW_RETURN_NOT_OK(WriteBatch(
                PinnedSchema::MakeBatch(raw_records),
                pinned_dir / absl::StrCat("layer_", b, ".arrow")));

        std::vector<DenseNvfp4Record> nv_records;
        std::sort(bs.nvfp4.begin(), bs.nvfp4.end(),
                  [](const auto &a, const auto &b) {
                      return a.first < b.first;
                  });
        for (const auto &[name, loc] : bs.nvfp4)
        {
            std::vector<uint8_t> data;
            ARROW_RETURN_NOT_OK(read_loc(loc, data, name.c_str()));
            int64_t numel = 1;
            for (int64_t d : loc.info->shape) numel *= d;
            DenseNvfp4Record rec;
            rec.name = name;
            rec.shape = loc.info->shape;
            rec.dtype = loc.info->dtype;
            if (!gpu::quantize_tensor_gpu(data.data(), numel, loc.info->dtype,
                                          nullptr, loc.info->shape, {},
                                          rec.packed, rec.scales,
                                          rec.global_scale))
                return arrow::Status::ExecutionError("GPU quantize failed for ",
                                                     name, " (block ", b, ")");
            nv_records.push_back(std::move(rec));
            ++total_pinned;
        }
        if (!nv_records.empty())
            ARROW_RETURN_NOT_OK(WriteBatch(
                DenseNvfp4Schema::MakeBatch(nv_records),
                pinned_dir / absl::StrCat("layer_", b, "_nvfp4.arrow")));
    }

    // ── routed experts: expert-major second pass ──────────────────────────
    struct ExpertJob {
        int block;
        int expert;
        Loc up, up_scale, down, down_scale;
    };
    std::vector<ExpertJob> jobs;
    jobs.reserve(static_cast<size_t>(total_experts));
    for (int b = 0; b < top.layers; ++b)
    {
        auto &bs = blocks[static_cast<size_t>(b)];
        if (top.ffn_layer_types[static_cast<size_t>(b)] != "moe") continue;
        for (int e = 0; e < E; ++e)
            jobs.push_back({b, e, bs.experts[static_cast<size_t>(e)].up,
                            bs.experts[static_cast<size_t>(e)].up_scale,
                            bs.experts[static_cast<size_t>(e)].down,
                            bs.experts[static_cast<size_t>(e)].down_scale});
    }
    const int64_t up_packed_bytes =
        static_cast<int64_t>(top.moe_inter) * top.routed_latent / 2;
    const int64_t up_scale_bytes =
        static_cast<int64_t>(top.moe_inter) * top.routed_latent / 32;
    const int64_t down_packed_bytes =
        static_cast<int64_t>(top.routed_latent) * top.moe_inter / 2;
    const int64_t down_scale_bytes =
        static_cast<int64_t>(top.routed_latent) * top.moe_inter / 32;

    auto convert_one = [&](const ExpertJob &jb) -> arrow::Status {
        // The consolidated checkpoint stores ONE tensor per (expert, proj):
        // w1.weight [I, latent/2] + its E8M0 weight_scale [I, latent/32].
        auto read_full = [&](const Loc &loc, int64_t want_bytes,
                             std::vector<uint8_t> &dst) -> arrow::Status {
            auto res = ReadTensorDataChecked(input_dir, *loc.shard, *loc.info);
            if (!res.ok())
                return arrow::Status::IOError("expert read failed (block ",
                                              jb.block, ", expert ", jb.expert,
                                              "): ", res.detail);
            if (static_cast<int64_t>(res.bytes.size()) != want_bytes)
                return arrow::Status::IOError(
                    "expert tensor byte size mismatch (block ", jb.block,
                    ", expert ", jb.expert, "): got ", res.bytes.size(),
                    ", want ", want_bytes);
            dst = std::move(res.bytes);
            return arrow::Status::OK();
        };
        std::vector<uint8_t> up, up_s, down, down_s;
        ARROW_RETURN_NOT_OK(read_full(jb.up, up_packed_bytes, up));
        ARROW_RETURN_NOT_OK(read_full(jb.up_scale, up_scale_bytes, up_s));
        ARROW_RETURN_NOT_OK(read_full(jb.down, down_packed_bytes, down));
        ARROW_RETURN_NOT_OK(read_full(jb.down_scale, down_scale_bytes, down_s));

        auto requant = [&](const std::vector<uint8_t> &packed,
                           const std::vector<uint8_t> &e8m0, int64_t rows,
                           int64_t cols, std::vector<uint8_t> &out_packed,
                           std::vector<uint8_t> &out_scales, float &out_gs)
            -> arrow::Status {
            auto exact = RepackMxfp4ToNvfp4(
                packed.data(), static_cast<int64_t>(packed.size()), e8m0.data(),
                static_cast<int64_t>(e8m0.size()), out_scales, out_gs);
            ARROW_RETURN_NOT_OK(exact);
            if (exact.ValueUnsafe())
            {
                out_packed = packed;
                return arrow::Status::OK();
            }
            if (!gpu::quantize_tensor_gpu(packed.data(), rows * cols, "MXFP4",
                                          e8m0.data(), {rows, cols},
                                          {rows, cols / 32}, out_packed,
                                          out_scales, out_gs))
                return arrow::Status::IOError(
                    "GPU MXFP4 -> NVFP4 requantize failed (block ", jb.block,
                    ", expert ", jb.expert, ")");
            return arrow::Status::OK();
        };

        PackedExpert pe;
        pe.w1_shape = {0, 0};
        pe.w1_global_scale = 1.0f;
        pe.w2_shape = {top.routed_latent, top.moe_inter};  // down
        pe.w3_shape = {top.moe_inter, top.routed_latent};  // up
        ARROW_RETURN_NOT_OK(requant(up, up_s, top.moe_inter, top.routed_latent,
                                    pe.w3_packed, pe.w3_scales,
                                    pe.w3_global_scale));
        ARROW_RETURN_NOT_OK(requant(down, down_s, top.routed_latent,
                                    top.moe_inter, pe.w2_packed, pe.w2_scales,
                                    pe.w2_global_scale));
        pe.dtype = "NVFP4";
        return WriteExpertArrow(ExpertArrowPath(base, jb.block, jb.expert), pe);
    };

    {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 4;
        const unsigned threads = std::min<unsigned>(hw, 16u);
        std::atomic<size_t> next{0};
        std::atomic<int64_t> done{0};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string first_error;
        auto worker = [&]() {
            for (;;)
            {
                const size_t i = next.fetch_add(1);
                if (i >= jobs.size()) return;
                if (failed.load(std::memory_order_relaxed)) return;
                const auto st = convert_one(jobs[i]);
                if (!st.ok())
                {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_error.empty()) first_error = st.ToString();
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                done.fetch_add(1);
            }
        };
        std::vector<std::thread> pool;
        for (unsigned i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto &th : pool) th.join();
        if (!first_error.empty())
            return arrow::Status::IOError("Mistral 5 Flash expert conversion "
                                          "failed: ", first_error);
        if (static_cast<size_t>(done.load()) != jobs.size())
            return arrow::Status::Invalid("expert conversion count mismatch");
    }

    // ── index ─────────────────────────────────────────────────────────────
    auto write_str_array = [](std::ofstream &f, const char *key,
                              const std::vector<std::string> &v, bool last) {
        f << "  \"" << key << "\": [";
        for (size_t i = 0; i < v.size(); ++i)
            f << (i ? "," : "") << "\"" << v[i] << "\"";
        f << "]" << (last ? "" : ",") << "\n";
    };
    auto write_int_array = [](std::ofstream &f, const char *key,
                              const std::vector<int> &v, bool last) {
        f << "  \"" << key << "\": [";
        for (size_t i = 0; i < v.size(); ++i) f << (i ? "," : "") << v[i];
        f << "]" << (last ? "" : ",") << "\n";
    };
    std::ofstream f(base / "model.index.json");
    if (!f) return arrow::Status::IOError("cannot write model.index.json");
    f.setf(std::ios::fixed);
    f.precision(9);
    f << "{\n";
    f << "  \"layout\": 2,\n";
    // Must normalize (detect_model_type lower-cases) to exactly frozen::kType.
    f << "  \"model\": \"Mistral-5-Flash-422B\",\n";
    f << "  \"model_type\": \"" << frozen::kType << "\",\n";
    f << "  \"num_layers\": " << top.layers << ",\n";
    f << "  \"num_sublayers\": " << top.sublayers << ",\n";
    f << "  \"hybrid_layer_pattern\": \"" << top.hybrid_pattern << "\",\n";
    write_str_array(f, "layer_types", top.layer_types, false);
    write_str_array(f, "ffn_layer_types", top.ffn_layer_types, false);
    write_int_array(f, "indexer_layers", top.indexer_layers, false);
    f << "  \"hidden_size\": " << top.hidden << ",\n";
    f << "  \"vocab_size\": " << top.vocab << ",\n";
    f << "  \"num_attention_heads\": " << top.heads << ",\n";
    f << "  \"num_key_value_heads\": " << top.kv_heads << ",\n";
    f << "  \"head_dim\": " << top.head_dim << ",\n";
    f << "  \"dense_intermediate_size\": " << top.dense_inter << ",\n";
    f << "  \"moe_intermediate_size\": " << top.moe_inter << ",\n";
    f << "  \"shared_intermediate_size\": " << top.shared_inter << ",\n";
    f << "  \"routed_latent_size\": " << top.routed_latent << ",\n";
    f << "  \"num_experts\": " << E << ",\n";
    f << "  \"num_experts_per_tok\": " << top.top_k << ",\n";
    f << "  \"routed_scale\": " << top.routed_scale << ",\n";
    f << "  \"router_bias_space\": \"logit\",\n";
    f << "  \"gdp_decay_lower_bound\": " << top.gdp_decay_lower_bound << ",\n";
    f << "  \"gdp_heads\": " << top.gdp_heads << ",\n";
    f << "  \"gdp_k_head_dim\": " << top.gdp_k_head << ",\n";
    f << "  \"gdp_v_head_dim\": " << top.gdp_v_head << ",\n";
    f << "  \"gdp_householder\": " << top.gdp_householder << ",\n";
    f << "  \"conv_kernel\": " << top.conv_kernel << ",\n";
    f << "  \"index_n_heads\": " << top.index_heads << ",\n";
    f << "  \"index_head_dim\": " << top.index_head_dim << ",\n";
    f << "  \"index_topk\": " << top.index_topk << ",\n";
    f << "  \"rms_norm_eps\": " << top.rms_eps << ",\n";
    f << "  \"activation_tanh_clamp_scale\": " << top.act_clamp_scale << ",\n";
    f << "  \"max_forget\": " << top.max_forget << ",\n";
    f << "  \"residual_streams\": " << top.residual_streams << ",\n";
    f << "  \"max_position_embeddings\": " << top.max_context << ",\n";
    f << "  \"bos_token_id\": " << frozen::kBosId << ",\n";
    f << "  \"eos_token_id\": " << frozen::kEosId << ",\n";
    f << "  \"pad_token_id\": " << frozen::kPadId << ",\n";
    f << "  \"unk_token_id\": " << frozen::kUnkId << ",\n";
    f << "  \"tokenizer_kind\": " << frozen::kTokenizerKind << ",\n";
    f << "  \"tokenizer\": \"" << (tokenizer_ok ? "tekken" : "fixture")
      << "\",\n";
    f << "  \"total_pinned_tensors\": " << total_pinned << ",\n";
    f << "  \"total_experts\": " << total_experts << ",\n";
    f << "  \"skipped_visual_tensors\": " << skipped_visual << ",\n";
    f << "  \"deferred\": {\"mtp_tensors\": " << skipped_mtp << "}\n";
    f << "}\n";
    f.close();

    lsxcommon::log::info(absl::StrFormat(
        "Mistral 5 Flash conversion: %d blocks (%d full, %d MoE), %d experts, "
        "%d pinned tensors, %d vision tensors stripped, %d MTP tensors "
        "deferred, tokenizer=%s",
        top.layers,
        static_cast<int>(std::count(top.layer_types.begin(),
                                    top.layer_types.end(), "full")),
        static_cast<int>(std::count(top.ffn_layer_types.begin(),
                                    top.ffn_layer_types.end(), "moe")),
        total_experts, total_pinned, skipped_visual, skipped_mtp,
        tokenizer_ok ? "tekken" : "fixture"));
    return arrow::Status::OK();
}

} // namespace mistral_flash
} // namespace lsxcommon
