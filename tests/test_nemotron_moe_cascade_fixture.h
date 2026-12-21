#pragma once

// Nemotron-Labs-Cascade-3-30B-A3B synthetic fixture. The tensor inventory is
// the same NemotronH layout as the Lightning sibling; the CONFIG is not: the
// Cascade checkpoint uses hybrid_override_pattern and generation_config.json's
// [2, 11] stop set. Keeping those differences in the fixture is what makes the
// converter test exercise the sibling-specific path.

#include "test_nemotron_moe_fixture.h"

#include "nemotron_moe_cascade_constants.h"

#include <filesystem>
#include <fstream>
#include <string>

namespace nemotroncascadetest {

using nemotrontest::FakeTensor;
using nemotrontest::MakeBf16;
using nemotrontest::MakeF32Values;
using nemotrontest::MakeTempDir;
using nemotrontest::WriteSafetensors;

inline void WriteCascadeCheckpoint(const std::filesystem::path &dir)
{
    nemotrontest::WriteNemotronCheckpoint(dir);
    // Replace the expanded layers_block_type list with the Cascade spelling.
    std::ofstream f(dir / "config.json", std::ios::trunc);
    f << R"({
  "architectures": ["NemotronHForCausalLM"],
  "model_type": "nemotron_h",
  "hidden_size": 16,
  "num_hidden_layers": 3,
  "vocab_size": 32,
  "mamba_num_heads": 2,
  "mamba_head_dim": 8,
  "ssm_state_size": 4,
  "n_groups": 1,
  "conv_kernel": 4,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 8,
  "rope_theta": 10000,
  "layer_norm_epsilon": 1e-5,
  "n_routed_experts": 4,
  "num_experts_per_tok": 2,
  "moe_intermediate_size": 16,
  "moe_shared_expert_intermediate_size": 32,
  "eos_token_id": 11,
  "bos_token_id": 1,
  "pad_token_id": 0,
  "hybrid_override_pattern": "ME*"
})";
    std::ofstream g(dir / "generation_config.json", std::ios::trunc);
    g << R"({"eos_token_id": [2, 11]})";
}

inline void WriteCascadeIndex(
    const std::filesystem::path &model_root, int hidden_override = 2688,
    const std::string &model_name =
        lsxcommon::nemotron_cascade::frozen::kModelName)
{
    nemotrontest::WriteNemotronIndex(model_root, hidden_override,
                                     /*experts_no_gate=*/true,
                                     lsxcommon::kIndexLayout, model_name);
}

}  // namespace nemotroncascadetest