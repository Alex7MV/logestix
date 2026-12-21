#pragma once

#include <arrow/api.h>
#include <arrow/memory_pool.h>
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace lsxcommon {

// ── Zero-copy fast-load views ───────────────────────────────────────────────
//
// Non-owning views over mmap-backed Arrow IPC buffers. The owning UnpackBatch
// paths copy every tensor byte out of the page cache into std::vectors before
// the loaders memcpy them again into the pinned staging ring; the view API
// hands out pointers INTO the mapping so uploads read straight from the page
// cache (cudaMemcpyAsync faults pages in as it streams).
//
// Lifetime: keepalive owns the open MemoryMappedFile + RecordBatchFileReader +
// RecordBatch. Every pointer inside a view is valid exactly as long as the
// owning *BatchViews object is alive.

struct TensorView {
    std::string_view name;
    std::string_view dtype;
    const int64_t *shape = nullptr;
    int64_t rank = 0;
    const uint8_t *data = nullptr;
    size_t bytes = 0;
};

struct TensorBatchViews {
    std::shared_ptr<void> keepalive;
    std::vector<TensorView> tensors;
};

struct DenseNvfp4View {
    std::string_view name;
    std::string_view dtype;
    const int64_t *shape = nullptr;
    int64_t rank = 0;
    const uint8_t *packed = nullptr;
    int64_t packed_bytes = 0;
    const uint8_t *scales = nullptr;
    int64_t scale_bytes = 0;
    float global_scale = 1.0f;
};

struct DenseNvfp4BatchViews {
    std::shared_ptr<void> keepalive;
    std::vector<DenseNvfp4View> records;
};

// Non-owning view of one NVFP4-packed shared-expert row (w1=gate, w2=down,
// w3=up; same 9-column layout as ExpertSchema).
struct PackedExpertView {
    const uint8_t *w1_packed = nullptr;
    int64_t w1_packed_bytes = 0;
    const uint8_t *w2_packed = nullptr;
    int64_t w2_packed_bytes = 0;
    const uint8_t *w3_packed = nullptr;
    int64_t w3_packed_bytes = 0;
    const uint8_t *w1_scales = nullptr;
    int64_t w1_scale_bytes = 0;
    const uint8_t *w2_scales = nullptr;
    int64_t w2_scale_bytes = 0;
    const uint8_t *w3_scales = nullptr;
    int64_t w3_scale_bytes = 0;
    float w1_global_scale = 1.0f;
    float w2_global_scale = 1.0f;
    float w3_global_scale = 1.0f;
};

struct SharedExpertBatchViews {
    std::shared_ptr<void> keepalive;
    std::vector<PackedExpertView> layers;
};

// Opens `path` memory-mapped, reads record batch 0 and builds zero-copy
// views. Error on any missing/malformed input.
arrow::Result<TensorBatchViews>
LoadTensorBatchViews(const std::filesystem::path &path);

arrow::Result<DenseNvfp4BatchViews>
LoadDenseNvfp4BatchViews(const std::filesystem::path &path);

arrow::Result<SharedExpertBatchViews>
LoadSharedExpertBatchViews(const std::filesystem::path &path);

// ── Page-cache release (unified-memory budget) ─────────────────────────────
//
// Drops the resident pages backing `path` so the memory they hold returns to the
// OS. `base`/`bytes` identify a live mapping of that same file (the loader's
// Arrow views hold one); pass nullptr to let the function make its own temporary
// mapping.
//
// WHY THIS EXISTS. On a Jetson the device pool and the page cache are the same
// physical memory, so a loader that mmaps an artifact and then cudaMallocs the
// same weights asks for the artifact twice. Measured 2026-12-02 on an Orin NX
// 16 GB: 10.55 GiB allocatable with nothing resident, 9.96 GiB with one 3.79 GiB
// file resident — the ceiling shrinks by ~0.16 GiB per GiB of resident pages. A
// 10.24 GiB weight set therefore could not load while its own pages were cached.
//
// The pages are CLEAN (the file is opened read-only, the mapping is MAP_PRIVATE),
// so dropping them never loses data: a later read simply faults them back. That is
// what makes this safe to call while views into the file are still alive, and why
// it must NOT be used to "free" a mapping the caller is still reading from
// without expecting a re-fault.
//
// Returns false when the platform refused (or the file could not be opened); a
// false is not an error the caller must handle — the load is still correct, it
// just keeps the pages.
bool ReleaseFilePages(const std::filesystem::path &path, void *base = nullptr,
                      size_t bytes = 0);


struct ExpertData {
    std::vector<uint8_t> w1_raw;
    std::vector<uint8_t> w2_raw;
    std::vector<uint8_t> w3_raw;
    std::vector<int64_t> w1_shape;
    std::vector<int64_t> w2_shape;
    std::vector<int64_t> w3_shape;
    std::string w1_dtype;
    std::string w2_dtype;
    std::string w3_dtype;
    // Paired per-block F8_E8M0 scale tensors (from `w{1,2,3}.scale`).
    // Present when the source weights are already quantized (F8_E4M3 / I8);
    // they restore the true magnitude during dequant before re-quantization.
    std::vector<uint8_t> w1_scale_raw;
    std::vector<uint8_t> w2_scale_raw;
    std::vector<uint8_t> w3_scale_raw;
    std::vector<int64_t> w1_scale_shape;
    std::vector<int64_t> w2_scale_shape;
    std::vector<int64_t> w3_scale_shape;
};

struct PackedExpert {
    std::vector<uint8_t> w1_packed;
    std::vector<uint8_t> w2_packed;
    std::vector<uint8_t> w3_packed;
    std::vector<uint8_t> w1_scales;
    std::vector<uint8_t> w2_scales;
    std::vector<uint8_t> w3_scales;
    std::vector<int64_t> w1_shape;
    std::vector<int64_t> w2_shape;
    std::vector<int64_t> w3_shape;
    float w1_global_scale = 1.0f;
    float w2_global_scale = 1.0f;
    float w3_global_scale = 1.0f;
    // How the three payloads are ENCODED, in the D1 spelling the verifier reads
    // back from the `dtype` column: "NVFP4" (the default — every nvfp4 profile
    // writes it), "F8_E4M3" (a verbatim MXFP8 passthrough: Inkling's 8-bit
    // expert layers), "BF16"/"I8" (the bf16 / int8-w8a16 profiles).
    //
    // It is a per-RECORD field, not a per-schema one, because one schema serves
    // every profile: the schema shape says "this is a routed expert", this says
    // "its weights are 4-bit E2M1" or "8-bit E4M3". Before this field existed
    // the verifier had to assume NVFP4 from the shape alone, so an 8-bit or
    // bf16 expert plane either inflated the artifact's codec mask (refusing it
    // on Ampere for a codec it never contained) or made the tree unverifiable.
    std::string dtype = "NVFP4";
};

struct TensorRecord {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

// Dense NVFP4 tensor record (per-tensor 6-column schema).
struct DenseNvfp4Record {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype;
    std::vector<uint8_t> packed;
    std::vector<uint8_t> scales;
    float global_scale = 1.0f;
};

class DenseNvfp4Schema {
public:
    static constexpr int kIdxName        = 0;
    static constexpr int kIdxShape       = 1;
    static constexpr int kIdxDtype       = 2;
    static constexpr int kIdxPacked      = 3;
    static constexpr int kIdxScales      = 4;
    static constexpr int kIdxGlobalScale = 5;

    static std::shared_ptr<arrow::Schema> Make();

    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatch(const std::vector<DenseNvfp4Record> &records,
              arrow::MemoryPool *pool = nullptr);

    static arrow::Result<std::vector<DenseNvfp4Record>>
    UnpackBatch(const std::shared_ptr<arrow::RecordBatch> &batch);
};

class ExpertSchema {
public:
    // Nine packed/scale columns plus the codec declaration. The dtype column is
    // LAST so every existing column index — and the .cu staging-ring offsets
    // derived from them — stays valid.
    static constexpr int kNumFields = 10;

    static constexpr int kIdxW1Weight      = 0;
    static constexpr int kIdxW2Weight      = 1;
    static constexpr int kIdxW3Weight      = 2;
    static constexpr int kIdxW1Scale       = 3;
    static constexpr int kIdxW2Scale       = 4;
    static constexpr int kIdxW3Scale       = 5;
    static constexpr int kIdxW1GlobalScale = 6;
    static constexpr int kIdxW2GlobalScale = 7;
    static constexpr int kIdxW3GlobalScale = 8;
    // D1: NVFP4 | F8_E4M3 | I8 | BF16. Never "U8" (the retired ambiguous
    // spelling of NVFP4 nibbles).
    static constexpr int kIdxDtype         = 9;

    static std::shared_ptr<arrow::Schema> Make();

    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatch(const PackedExpert &expert,
              arrow::MemoryPool *pool = nullptr);

    // Zero-copy variant: the weight columns WRAP the PackedExpert vectors
    // (no host copy; the IPC writer is the only remaining copy). Lifetime:
    // the returned batch is valid only while @p expert and its vectors are
    // alive and unmodified — use it for an immediate write.
    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatchView(const PackedExpert &expert,
                  arrow::MemoryPool *pool = nullptr);

    // scale_block > 0 enforces the expert scale count (per-16 for every
    // converted tree; 32 for the pre-repack DeepSeek source records).
    static arrow::Result<PackedExpert>
    UnpackBatch(const std::shared_ptr<arrow::RecordBatch> &batch,
                int32_t scale_block = 0);
};

class PinnedSchema {
public:
    static constexpr int kIdxName  = 0;
    static constexpr int kIdxShape = 1;
    static constexpr int kIdxDtype = 2;
    static constexpr int kIdxData  = 3;

    static std::shared_ptr<arrow::Schema> Make();

    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatch(const std::vector<TensorRecord> &tensors,
              arrow::MemoryPool *pool = nullptr);

    // Memory-bounded variant for large multi-record batches: reserves the payload
    // column ONCE, appends each record and RELEASES it as it goes, so the peak is
    // "the column + the one record being appended" instead of "the column + every
    // record". The records arrive with `data` emptied and their metadata intact.
    //
    // This is not an optimisation — it is what makes a conversion fit in the host
    // memory of the target board. A 9B bf16 checkpoint stages embed_tokens +
    // lm_head = 4.07 GiB of payload; building that column beside the records (the
    // MakeBatch path) needs 8.1 GiB at the peak and was SIGKILLed on a 16 GiB
    // Jetson Orin NX (2026-12-02).
    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatchDraining(std::vector<TensorRecord> *tensors,
                      arrow::MemoryPool *pool = nullptr);

    static arrow::Result<std::vector<TensorRecord>>
    UnpackBatch(const std::shared_ptr<arrow::RecordBatch> &batch);
};

// Shared expert weights per layer, same 10-column layout as ExpertSchema (one
// `dtype` per row, so a per-layer mix — Inkling — stays expressible). One record
// per layer → single pinned/shared_experts.arrow file covering every layer.
class SharedExpertSchema {
public:
    static constexpr int kNumFields = 10;

    static constexpr int kIdxW1Weight      = 0;
    static constexpr int kIdxW2Weight      = 1;
    static constexpr int kIdxW3Weight      = 2;
    static constexpr int kIdxW1Scale       = 3;
    static constexpr int kIdxW2Scale       = 4;
    static constexpr int kIdxW3Scale       = 5;
    static constexpr int kIdxW1GlobalScale = 6;
    static constexpr int kIdxW2GlobalScale = 7;
    static constexpr int kIdxW3GlobalScale = 8;
    static constexpr int kIdxDtype         = 9;

    static std::shared_ptr<arrow::Schema> Make();

    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatch(const std::vector<PackedExpert> &layers,
              arrow::MemoryPool *pool = nullptr);

    static arrow::Result<std::vector<PackedExpert>>
    UnpackBatch(const std::shared_ptr<arrow::RecordBatch> &batch);
};

arrow::Status WriteRecordBatchToFile(
    const std::shared_ptr<arrow::RecordBatch> &batch,
    const std::filesystem::path &path);

// expected_columns > 0 also enforces the artifact width; a zero-row file is
// always rejected (no converted artifact is empty).
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
ReadRecordBatchFromFile(const std::filesystem::path &path,
                        int expected_columns = 0);

constexpr int kArrowAlignment = 256;
constexpr int kNVFP4BlockSize = 16;

// Canonical full unsigned-E4M3 (UE4M3) NVFP4 block-scale codec:
// value = 2^(e-7)*(1+m/8), e=(b>>3)&0xF, m=b&0x7; e==0 -> 0 (no subnormals).
uint8_t float_to_e4m3(float s);
float e4m3_to_float(uint8_t e4m3);

struct VocabRow {
    int32_t token_id = 0;
    std::vector<uint8_t> token_bytes;
    int8_t is_special = 0;
};

struct TokenizerVocabMeta {
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t pad_id = -1;
    int32_t vocab_size = 0;
    std::array<int32_t, 256> byte_to_token_id{};
    // Encoding family discriminator. 0 = GPT-2 byte-level BPE (default,
    // preserves every existing model); 1 = SentencePiece BPE (identity
    // normalizer, U+2581 word marker, optional byte fallback); 2 = tiktoken
    // byte-level BPE (the vocabulary IS the merge table; added tokens are
    // matched literally).
    int32_t tokenizer_kind = 0;
    // tokenizer_kind == 2 (tiktoken): ids >= base_vocab_size are ADDED tokens
    // (matched literally before BPE, like tiktoken's allowed_special="all").
    int32_t base_vocab_size = 0;
    int32_t unk_id = 0;
    int32_t byte_fallback = 0;
    int32_t add_dummy_prefix = 1;
    int32_t escape_whitespaces = 1;
    // 1 = the vocabulary deliberately has no single-byte token for some bytes
    // (Hy-Memory-30B-A3B drops CR: the reference tokenizer encodes "\r" to no
    // token at all, and the 13 UTF-8-illegal lead bytes are absent). Such a
    // byte maps to -1 in byte_to_token_id and the encoder SKIPS it, mirroring
    // the reference. 0 = every byte must have a token (all existing models).
    int32_t drop_unmapped_bytes = 0;
    // 1 = normalize the input with canonical NFC before pre-tokenization
    // (tokenizer.json declares an NFC normalizer: Qwen3.5/3.6/3.8, Ornith,
    // Ling, MiniMax-M3, Beam).
    int32_t normalize_nfc = 0;
    // 1 = tokenizer.json's post-processor prepends BOS. Written by the
    // tokenizer bridge and honoured by arrow_tokenizer_encode.
    int32_t prepend_bos = 0;
};

class TokenizerVocabSchema {
public:
    static constexpr int kIdxTokenId = 0;
    static constexpr int kIdxTokenBytes = 1;
    static constexpr int kIdxIsSpecial = 2;

    static std::shared_ptr<arrow::Schema> Make(const TokenizerVocabMeta &meta);
    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatch(const std::vector<VocabRow> &rows, const TokenizerVocabMeta &meta);
    static arrow::Result<std::vector<VocabRow>>
    UnpackBatch(const std::shared_ptr<arrow::RecordBatch> &batch);
};

struct MergeRow {
    int32_t merge_left = 0;
    int32_t merge_right = 0;
    int32_t merge_rank = 0;
    int32_t merge_token_id = 0;
};

class TokenizerMergesSchema {
public:
    static constexpr int kIdxMergeLeft = 0;
    static constexpr int kIdxMergeRight = 1;
    static constexpr int kIdxMergeRank = 2;
    static constexpr int kIdxMergeTokenId = 3;

    static std::shared_ptr<arrow::Schema> Make(int32_t merge_count);
    static arrow::Result<std::shared_ptr<arrow::RecordBatch>>
    MakeBatch(const std::vector<MergeRow> &rows, int32_t merge_count);
    static arrow::Result<std::vector<MergeRow>>
    UnpackBatch(const std::shared_ptr<arrow::RecordBatch> &batch);
};

} // namespace lsxcommon
