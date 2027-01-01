/*
 ⚡ TinyCoder AI

 Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
*/

// glm5_census.cpp
//
// Validate a GLM-5.3-Flash (`glm5-next`) GGUF checkpoint against the tensor
// map the text decoder is going to load: every block's role (KDA / MLA +
// sparse attention / dense / MoE), the tensors each role must carry, and the
// GGML type/byte census.  Header-only (GGUFLoader::loadMetadata), so it is
// instant on a 100 GB checkpoint.
//
// It accepts either a merged single-file GGUF or the individual split shards:
//
//   glm5_census /data/models/glm/glm-5.3-flash/*.gguf
//   glm5_census /data/models/glm/GLM-5.3-Flash-UD-IQ2_XXS.gguf
//
// Build:
//   g++ -O2 -std=c++17 tools/glm5_census.cpp -I include
//       build/libtinycoder_core.a -fopenmp -lpthread -o /tmp/glm5_census
//
// Exit status is 0 only when every expected tensor is present in every block.

#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "GGUFLoader.hpp"

using namespace tinycoder;

namespace {

    const char *typeName(uint32_t t) {
        switch (t) {
            case GGML_TYPE_F32:
                return "F32";
            case GGML_TYPE_F16:
                return "F16";
            case GGML_TYPE_Q8_0:
                return "Q8_0";
            case GGML_TYPE_Q2_K:
                return "Q2_K";
            case GGML_TYPE_Q3_K:
                return "Q3_K";
            case GGML_TYPE_Q4_K:
                return "Q4_K";
            case GGML_TYPE_Q5_K:
                return "Q5_K";
            case GGML_TYPE_Q6_K:
                return "Q6_K";
            case GGML_TYPE_Q8_K:
                return "Q8_K";
            case GGML_TYPE_IQ2_XXS:
                return "IQ2_XXS";
            case GGML_TYPE_IQ2_XS:
                return "IQ2_XS";
            case GGML_TYPE_IQ3_XXS:
                return "IQ3_XXS";
            case GGML_TYPE_IQ1_S:
                return "IQ1_S";
            case GGML_TYPE_IQ1_M:
                return "IQ1_M";
            case GGML_TYPE_IQ4_NL:
                return "IQ4_NL";
            case GGML_TYPE_IQ3_S:
                return "IQ3_S";
            case GGML_TYPE_IQ2_S:
                return "IQ2_S";
            case GGML_TYPE_IQ4_XS:
                return "IQ4_XS";
            case GGML_TYPE_BF16:
                return "BF16";
            default:
                return "?";
        }
    }

    uint64_t tensorBytes(const TensorInfo &t) {
        uint64_t elems = 1;
        for (auto d: t.shape) elems *= d;
        const uint32_t block = ggmlBlockSize(t.type);
        const uint64_t blocks = (elems + block - 1) / block;
        return blocks * ggmlTypeSize(t.type);
    }

    std::string shapeStr(const std::map<std::string, TensorInfo> &tensors,
                         const std::string &name) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) return "<missing>";
        std::string s = "[";
        for (size_t i = 0; i < it->second.shape.size(); ++i) {
            if (i) s += ",";
            s += std::to_string(it->second.shape[i]);
        }
        return s + "]";
    }

    void add(std::set<std::string> &dst, const std::string &prefix,
             const std::set<std::string> &suffixes) {
        for (const auto &s: suffixes) dst.insert(prefix + s);
    }

}// namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <glm5-next.gguf | shard1 shard2 ...>\n", argv[0]);
        return 2;
    }

    ModelConfig config;
    std::map<std::string, TensorInfo> tensors;

    for (int a = 1; a < argc; ++a) {
        GGUFLoader loader;
        if (!loader.loadMetadata(argv[a])) {
            std::fprintf(stderr, "[glm5-census] cannot read %s\n", argv[a]);
            return 2;
        }
        // Split GGUFs put the full metadata (general.architecture and the
        // per-block arrays) only in shard 0; the rest carry split.no/count
        // and their own tensor records.
        if (!loader.config().architecture.empty()) config = loader.config();
        for (const auto &t: loader.tensorRecords()) tensors[t.name] = t;
    }

    if (config.architecture != ARCH_GLM5_NEXT) {
        std::fprintf(stderr, "[glm5-census] architecture is \"%s\", not \"%s\"\n",
                     config.architecture.c_str(), ARCH_GLM5_NEXT);
        return 2;
    }

    const uint32_t textLayers = config.numLayers > config.nextnPredictLayers
                                        ? config.numLayers - config.nextnPredictLayers
                                        : config.numLayers;
    if (textLayers == 0 || config.glmKvHeads.size() < textLayers) {
        std::fprintf(stderr,
                     "[glm5-census] missing per-block attention.head_count_kv array "
                     "(%zu entries for %u text blocks)\n",
                     config.glmKvHeads.size(), textLayers);
        return 2;
    }

    std::printf("[glm5-census] arch=%s name=\"%s\"\n", config.architecture.c_str(),
                config.modelName.c_str());
    std::printf("[glm5-census] blocks=%u (text %u + mtp %u), hidden=%u heads=%u, "
                "vocab=%u, experts=%u top%u shared%u, hc=%u/%u iters\n",
                config.numLayers, textLayers, config.nextnPredictLayers,
                config.hiddenSize, config.numAttentionHeads, config.vocabSize,
                config.expertCount, config.expertUsedCount, config.expertSharedCount,
                config.hcCount, config.hcSinkhornIters);
    std::printf("[glm5-census] MLA: q_lora=%u kv_lora=%u k_nope=%u v=%u; "
                "indexer: %u heads x %u, top_k=%u, kpool=%u\n",
                config.qLoraRank, config.kvLoraRank, config.attentionKeyLengthMla,
                config.attentionValueLengthMla, config.indexerHeadCount,
                config.indexerKeyLength, config.indexerTopK, config.indexerKpool);

    // ---- type census -------------------------------------------------------
    std::map<uint32_t, std::pair<uint64_t, uint64_t>> byType;
    uint64_t totalBytes = 0;
    for (const auto &kv: tensors) {
        const auto &t = kv.second;
        auto &slot = byType[t.type];
        slot.first += 1;
        slot.second += tensorBytes(t);
        totalBytes += tensorBytes(t);
    }
    std::printf("[glm5-census] %zu tensors, %.1f GB (%.1f GiB), %d shard(s)\n",
                tensors.size(), totalBytes / 1e9, totalBytes / 1073741824.0, argc - 1);
    for (const auto &kv: byType) {
        std::printf("  %-8s %5llu tensors  %8.2f GB\n", typeName(kv.first),
                    static_cast<unsigned long long>(kv.second.first),
                    kv.second.second / 1e9);
    }

    // ---- expected tensor map ----------------------------------------------
    const std::set<std::string> common = {
            "attn_norm.weight", "ffn_norm.weight",
            "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
            "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight"};
    const std::set<std::string> kda = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "ssm_a", "ssm_beta.weight", "ssm_conv1d_q.weight", "ssm_conv1d_k.weight",
            "ssm_conv1d_v.weight", "ssm_dt.bias", "ssm_f_a.weight", "ssm_f_b.weight",
            "ssm_g_a.weight", "ssm_g_b.weight", "ssm_norm.weight"};
    const std::set<std::string> mla = {
            "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
            "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_k_b.weight",
            "attn_v_b.weight", "attn_output.weight",
            "indexer.attn_k.weight", "indexer.attn_q_b.weight",
            "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.proj.weight",
            "indexer_compressor_ape.weight", "indexer_compressor_gate.weight"};
    const std::set<std::string> dense = {
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};
    const std::set<std::string> moe = {
            "ffn_gate_inp.weight", "exp_probs_b.bias",
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
            "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};

    std::set<std::string> expected;
    uint32_t kdaCount = 0, mlaCount = 0, denseCount = 0, moeCount = 0;
    for (uint32_t L = 0; L < textLayers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const bool isKda = config.glmKvHeads[L] == 0;
        const bool isDense = L < config.leadingDenseBlocks;
        (isKda ? kdaCount : mlaCount) += 1;
        (isDense ? denseCount : moeCount) += 1;

        add(expected, p, common);
        add(expected, p, isKda ? kda : mla);
        add(expected, p, isDense ? dense : moe);
    }
    std::printf("[glm5-census] text blocks: %u KDA + %u MLA, %u dense + %u MoE\n",
                kdaCount, mlaCount, denseCount, moeCount);

    // MTP block 45 (when the checkpoint carries one) is outside the text graph.
    if (config.nextnPredictLayers > 0) {
        add(expected, "blk." + std::to_string(textLayers) + ".",
            {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
             "nextn.shared_head_norm.weight"});
    }
    for (const char *top: {"token_embd.weight", "output.weight", "output_norm.weight"})
        expected.insert(top);

    std::vector<std::string> missing;
    for (const auto &name: expected) {
        if (tensors.find(name) == tensors.end()) missing.push_back(name);
    }
    // Block 45 is the MTP head: present in the checkpoint, not in the text
    // graph.  Count it separately rather than report it as unexpected.
    const std::string mtpPrefix = "blk." + std::to_string(textLayers) + ".";
    uint32_t mtpTensorCount = 0;
    std::vector<std::string> unexpected;
    for (const auto &kv: tensors) {
        if (kv.first.compare(0, mtpPrefix.size(), mtpPrefix) == 0) {
            ++mtpTensorCount;
            continue;
        }
        if (expected.find(kv.first) == expected.end()) unexpected.push_back(kv.first);
    }

    std::printf("[glm5-census] shape probes: token_embd %s, output %s, "
                "blk.0.attn_q %s, blk.3.attn_q_b %s, blk.3.ffn_gate_exps %s\n",
                shapeStr(tensors, "token_embd.weight").c_str(),
                shapeStr(tensors, "output.weight").c_str(),
                shapeStr(tensors, "blk.0.attn_q.weight").c_str(),
                shapeStr(tensors, "blk.3.attn_q_b.weight").c_str(),
                shapeStr(tensors, "blk.3.ffn_gate_exps.weight").c_str());

    if (!missing.empty()) {
        std::printf("[glm5-census] MISSING %zu tensor(s):\n", missing.size());
        for (size_t i = 0; i < missing.size() && i < 40; ++i)
            std::printf("  %s\n", missing[i].c_str());
    }
    if (!unexpected.empty()) {
        std::printf("[glm5-census] note: %zu tensor(s) outside the text map:\n",
                    unexpected.size());
        for (size_t i = 0; i < unexpected.size() && i < 20; ++i)
            std::printf("  %s\n", unexpected[i].c_str());
    }

    if (!missing.empty()) {
        std::printf("[glm5-census] FAIL\n");
        return 1;
    }
    std::printf("[glm5-census] MTP block %u: %u tensors present (not in the text graph)\n",
                textLayers, mtpTensorCount);
    std::printf("[glm5-census] PASS: %zu expected tensors present\n", expected.size());
    return 0;
}
