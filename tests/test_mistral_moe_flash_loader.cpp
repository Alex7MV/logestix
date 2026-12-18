// Mistral 5 Flash loader test (Model Ingestion Protocol stage 3). Converts a
// synthetic checkpoint, uploads it through the real loader and checks the
// device-resident dense graph, per-layer topology flags, the neutral expert
// store and the device slot cache. No vault access.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/mistral_moe_flash_convert.h"
#include "lsxcommon/mistral_moe_flash_load.h"
#include "test_mistral_moe_flash_fixture.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;
using namespace lsxcommon::mistral_flash;

namespace {
bool GpuAvailable()
{
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
} // namespace

TEST_CASE("Mistral 5 Flash loader uploads the dense graph and expert store",
          "[mistral_flash][load]")
{
    if (!GpuAvailable()) std::exit(4);
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    // Keep the synthetic slot cache small and deterministic.
    setenv("LSX_MISTRAL_FLASH_EXPERT_CACHE_SLOTS", "2", 1);

    const fs::path in = fs::temp_directory_path() / "mistral_flash_load_in";
    const fs::path out = fs::temp_directory_path() / "mistral_flash_load_out";
    fs::remove_all(out);
    mistralflashtest::FlashSynthGeom g;
    mistralflashtest::WriteCheckpoint(in, g);
    REQUIRE(ConvertMistralFlashModel(in.string(), out.string()).ok());

    FlashPinnedWeights pw;
    std::string err;
    const cudaError_t e = LoadMistralFlashWeights(out.string(), pw, nullptr, err);
    INFO("load error: " << err);
    REQUIRE(e == cudaSuccess);

    REQUIRE(pw.top.layers == g.layers);
    REQUIRE(pw.top.hidden == g.hidden);
    REQUIRE(pw.top.vocab == g.vocab);
    REQUIRE(pw.top.num_experts == g.num_experts);
    REQUIRE(pw.top.top_k == g.top_k);
    // Flash semantics carried through the index: logit-space router bias and
    // the -20.0 GDP decay lower bound.
    REQUIRE(pw.top.router_bias_logit == 1);
    REQUIRE(static_cast<float>(pw.top.gdp_decay_lower_bound) == -20.0f);
    REQUIRE(pw.embed.rows == g.vocab);
    REQUIRE(pw.embed.cols == g.hidden);
    REQUIRE(pw.head.rows == g.vocab);
    REQUIRE(pw.final_norm != nullptr);
    REQUIRE(pw.final_read_logit != nullptr);
    REQUIRE(pw.resident_bytes > 0);
    REQUIRE(pw.expert_slots == 2);
    REQUIRE(pw.expert_meta.up_packed ==
            static_cast<int64_t>(g.moe_inter) * g.routed_latent / 2);
    REQUIRE(pw.expert_meta.down_scales ==
            static_cast<int64_t>(g.routed_latent) * g.moe_inter / 16);

    // Packed BF16 projections: the coalesced decode GEMVs rely on the slices
    // being contiguous inside one device buffer.
    {
        const auto &lw0 = pw.layers[0];
        REQUIRE(lw0.gdp_wk.data ==
                lw0.gdp_wq.data + static_cast<int64_t>(g.gdp_qdim()) * g.hidden);
        REQUIRE(lw0.gdp_wv.data ==
                lw0.gdp_wk.data + static_cast<int64_t>(g.gdp_kdim()) * g.hidden);
        REQUIRE(lw0.gdp_wo_gate.data ==
                lw0.gdp_wv.data + static_cast<int64_t>(g.gdp_vdim()) * g.hidden);
        REQUIRE(lw0.gdp_w_decay.data ==
                lw0.gdp_wo_gate.data +
                    static_cast<int64_t>(g.gdp_odim()) * g.hidden);
        REQUIRE(lw0.gdp_w_beta.data ==
                lw0.gdp_w_decay.data +
                    static_cast<int64_t>(g.gdp_heads) * g.hidden);
        const auto &lw3 = pw.layers[3];
        REQUIRE(lw3.routed_down.data ==
                lw3.router_gate.data +
                    static_cast<int64_t>(g.num_experts) * g.hidden);
        REQUIRE(lw3.indexer_weights_proj.data ==
                lw3.indexer_wk.data +
                    static_cast<int64_t>(g.index_head_dim) * g.hidden);
    }
    for (int l = 0; l < g.layers; ++l)
    {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        INFO("block " << l);
        const bool full = l == 3;
        const bool moe = l >= 3;
        const bool dense = l == 0 || l == 1;
        REQUIRE(lw.is_full == full);
        REQUIRE(lw.is_moe == moe);
        REQUIRE(lw.is_dense_ffn == dense);
        REQUIRE(lw.has_ffn == (l != 2));
        REQUIRE(lw.attention_norm != nullptr);
        REQUIRE(lw.attn_read_logit != nullptr);
        REQUIRE(lw.attn_write_logit != nullptr);
        REQUIRE(lw.attn_retention_logit != nullptr);
        if (full)
        {
            REQUIRE(lw.full_wq.d_packed != nullptr);
            REQUIRE(lw.full_wq.rows == g.full_q());
            REQUIRE(lw.full_wq.cols == g.hidden);
            REQUIRE(lw.full_wk.rows == g.full_kv());
            REQUIRE(lw.full_wo.rows == g.hidden);
            REQUIRE(lw.full_wo.cols == g.full_q());
            REQUIRE(lw.indexer_wq_b.rows ==
                    g.index_heads * g.index_head_dim);
            REQUIRE(lw.indexer_wk.rows == g.index_head_dim);
            REQUIRE(lw.indexer_weights_proj.rows == g.index_heads);
            REQUIRE(lw.indexer_q_norm_w != nullptr);
            REQUIRE(lw.indexer_k_norm_b != nullptr);
            REQUIRE(lw.gdp_wq.data == nullptr);
        }
        else
        {
            REQUIRE(lw.gdp_wq.data != nullptr);
            REQUIRE(lw.gdp_wq.rows == g.gdp_qdim());
            REQUIRE(lw.gdp_wk.rows == g.gdp_kdim());
            REQUIRE(lw.gdp_wv.rows == g.gdp_vdim());
            REQUIRE(lw.gdp_wo.cols == g.gdp_odim());
            REQUIRE(lw.gdp_wo_gate.rows == g.gdp_odim());
            REQUIRE(lw.gdp_w_decay.rows == g.gdp_heads);
            REQUIRE(lw.gdp_w_beta.rows == g.gdp_heads * g.gdp_householder);
            REQUIRE(lw.gdp_o_norm != nullptr);
            REQUIRE(lw.gdp_a_log != nullptr);
            REQUIRE(lw.full_wq.d_packed == nullptr);
        }
        if (dense)
        {
            REQUIRE(lw.dense_w1.d_packed != nullptr);
            REQUIRE(lw.dense_w1.rows == g.dense_inter);
            REQUIRE(lw.dense_w2.cols == g.dense_inter);
            REQUIRE(lw.ffn_norm != nullptr);
            REQUIRE(lw.ffn_read_logit != nullptr);
        }
        if (moe)
        {
            REQUIRE(lw.router_gate.data != nullptr);
            REQUIRE(lw.router_gate.rows == g.num_experts);
            REQUIRE(lw.router_biases != nullptr);
            REQUIRE(lw.shortcut_norm != nullptr);
            REQUIRE(lw.shortcut_read_logit != nullptr);
            REQUIRE(lw.routed_down.rows == g.routed_latent);
            REQUIRE(lw.routed_norm != nullptr);
            REQUIRE(lw.routed_up.cols == g.routed_latent);
            REQUIRE(lw.shared_w1.rows == g.shared_inter);
            REQUIRE(lw.shared_w2.cols == g.shared_inter);
        }
    }

    // Expert staging: pinned host store -> device slot, with LRU hits/evictions.
    // The whole routed-expert host store of the real model fits host RAM, so the loader
    // pins it at load (parallel parse + cudaHostRegister) and every per-token
    // staging copy becomes a real asynchronous DMA instead of a host-blocking
    // pageable copy (nsys: 10.7 s of 19.4 s in cudaMemcpyAsync).
    REQUIRE(pw.experts_pinned);
    const int64_t parse_calls_at_load = pw.experts.parse_calls;
    REQUIRE(parse_calls_at_load > 0);
    {
        const auto &v = pw.experts.entries[static_cast<size_t>(
            3 * g.num_experts + 1)];
        REQUIRE(v.host_w3 != nullptr);
        REQUIRE(v.host_w2 != nullptr);
        cudaPointerAttributes attr{};
        REQUIRE(cudaPointerGetAttributes(&attr, v.host_w3) == cudaSuccess);
        REQUIRE(attr.type == cudaMemoryTypeHost);
    }
    const int s0 = EnsureMistralFlashExpertResident(pw, 3, 1, nullptr, err);
    INFO("expert error: " << err);
    REQUIRE(s0 >= 0);
    const int s0b = EnsureMistralFlashExpertResident(pw, 3, 1, nullptr, err);
    REQUIRE(s0b == s0);
    REQUIRE(pw.cache.hits >= 1);
    const int s1 = EnsureMistralFlashExpertResident(pw, 4, 2, nullptr, err);
    REQUIRE(s1 >= 0);
    REQUIRE(s1 != s0);
    // Third distinct expert evicts the LRU tail under the 2-slot cap.
    const int s2 = EnsureMistralFlashExpertResident(pw, 5, 3, nullptr, err);
    REQUIRE(s2 >= 0);
    REQUIRE(pw.cache.misses == 3);
    const int s2b = EnsureMistralFlashExpertResident(pw, 5, 3, nullptr, err);
    REQUIRE(s2b == s2);
    // Staging reads the pinned host entries; it must never re-parse a file.
    REQUIRE(pw.experts.parse_calls == parse_calls_at_load);

    FreeMistralFlashWeights(pw);
    REQUIRE(pw.cache.d_base == nullptr);
    REQUIRE(pw.owned.empty());
}
