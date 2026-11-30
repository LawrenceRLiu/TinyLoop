#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

struct GroupedMoePlan {
    int32_t num_groups;       // U <= 64 unique hit slab slots
    int32_t num_active;       // total GPU-hit (token, k) assignments <= 64
    int32_t slot[64];         // slab slot index for group g
    int32_t count[64];        // number of (token, k) items in group g (1..8)
    uint8_t tok_idx[64][8];   // token index t (0..7) for item j in group g
    uint8_t dst_slot[64][8];  // flat slot t*8 + k (0..63) for item j in group g
    uint8_t active_slots[64]; // list of active flat slots (0..63)
};

cudaError_t inkling_quantize_q8_1_rows(const float * x, void * y_q8_1, int ncols, int nrows,
                                       cudaStream_t stream);
cudaError_t inkling_quantize_q8_1_active(const float * x, const GroupedMoePlan * d_plan,
                                         int num_active, void * y_q8_1, int ncols,
                                         cudaStream_t stream);
cudaError_t inkling_activate_experts_active(const float * gate_up, const int * ids,
                                            const float * scales, const GroupedMoePlan * d_plan,
                                            int num_active, float * activated, int width,
                                            float gate_cap, float up_cap, cudaStream_t stream);
cudaError_t inkling_grouped_moe_nvfp4(const void * w, const void * y_q8_1, float * dst,
                                      const GroupedMoePlan * d_plan, int num_groups,
                                      int max_group_count, int nrows, int ncols,
                                      size_t expert_stride_bytes, bool broadcast_tok,
                                      cudaStream_t stream);
cudaError_t inkling_grouped_moe_q5_k(const void * w, const void * y_q8_1, float * dst,
                                     const GroupedMoePlan * d_plan, int num_groups,
                                     int max_group_count, int nrows, int ncols,
                                     size_t expert_stride_bytes, bool broadcast_tok,
                                     cudaStream_t stream);
struct PrefillTile {
    int32_t slot;        // slab slot index (0 when streaming a single staged expert)
    int32_t count;       // 1..8 assignments in this tile
    int32_t dst_off;     // contiguous offset in [0 .. batch_items - 1]
    uint16_t tok_idx[8]; // token index in [0 .. 511]
    uint8_t slot_k[8];   // router slot index k in [0 .. 7] for deterministic reduce
    float routing[8];    // down_scale[e] * routing_weight for direct w2 store
};

cudaError_t inkling_prefill_reduce_slots(const float * down_slots, float * output,
                                         int tokens, int width, cudaStream_t stream);

cudaError_t inkling_prefill_act_q8_1(const float * gate_up, const float * up_scales_per_item,
                                     void * y_q8_1, int num_items, int inter,
                                     float gate_cap, float up_cap, cudaStream_t stream);
cudaError_t inkling_prefill_moe_nvfp4(const void * w, const void * y_q8_1, float * dst,
                                      const PrefillTile * d_tiles, int num_tiles,
                                      int nrows, int ncols, size_t expert_stride_bytes,
                                      bool is_w1, cudaStream_t stream);
cudaError_t inkling_prefill_moe_q5_k(const void * w, const void * y_q8_1, float * dst,
                                     const PrefillTile * d_tiles, int num_tiles,
                                     int nrows, int ncols, size_t expert_stride_bytes,
                                     bool is_w1, cudaStream_t stream);
cudaError_t inkling_prefill_moe_q8_0(const void * w, const void * y_q8_1, float * dst,
                                     const PrefillTile * d_tiles, int num_tiles,
                                     int nrows, int ncols, size_t expert_stride_bytes,
                                     bool is_w1, cudaStream_t stream);

cudaError_t inkling_grouped_moe_q8_0(const void * w, const void * y_q8_1, float * dst,
                                     const GroupedMoePlan * d_plan, int num_groups,
                                     int max_group_count, int nrows, int ncols,
                                     size_t expert_stride_bytes, bool broadcast_tok,
                                     cudaStream_t stream);
