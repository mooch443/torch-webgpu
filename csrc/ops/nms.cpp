#include <ATen/ATen.h>
#include <torch/library.h>

#include "core/binding_set.h"
#include "ops/common.h"

#include <cmath>
#include <limits>

namespace torch_webgpu::ops
{
    namespace
    {
        constexpr int64_t kTile = 32;
        constexpr int64_t kMaxWords = 1024;
        constexpr int64_t kMaskBudget = 8 * 1024 * 1024;

        // TorchVision CUDA's tiled overlap mask, with one u32 per 32 candidates.
        constexpr const char *overlap_source = R"wgsl(
struct Params { n: u32, words: u32, first_row: u32, box_offset: u32, threshold: f32, };
@group(0) @binding(0) var<storage, read> boxes: array<f32>;
@group(0) @binding(1) var<storage, read> order: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> masks: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> columns: array<vec4<f32>, 32>;

fn box_at(rank: u32) -> vec4<f32> {
    let i = p.box_offset + 4u * order[rank].x;
    return vec4<f32>(boxes[i], boxes[i+1u], boxes[i+2u], boxes[i+3u]);
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = p.first_row + 32u * group.x;
    let column = 32u * group.y;
    if (column < first) { return; }
    if (column + lane < p.n) { columns[lane] = box_at(column + lane); }
    workgroupBarrier();
    let row = first + lane;
    if (row >= p.n) { return; }
    let a = box_at(row);
    let size_a = a.zw - a.xy;
    let area_a = size_a.x * size_a.y;
    var mask = 0u;
    for (var bit = select(0u, lane + 1u, column == first); bit < min(32u, p.n - column); bit++) {
        let b = columns[bit];
        let size_b = b.zw - b.xy;
        let area_b = size_b.x * size_b.y;
        let size_i = max(vec2<f32>(0.0), min(a.zw, b.zw) - max(a.xy, b.xy));
        let inter = size_i.x * size_i.y;
        let iou = inter / ((area_a + area_b) - inter);
        if (iou > p.threshold) { mask |= 1u << bit; }
    }
    masks[(row - p.first_row) * p.words + group.y] = mask;
}
)wgsl";

        constexpr const char *select_source = R"wgsl(
struct Params { words: u32, first_row: u32, end_row: u32, };
@group(0) @binding(0) var<storage, read> order: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> masks: array<u32>;
@group(0) @binding(2) var<storage, read_write> state: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<vec2<u32>>;
@group(0) @binding(4) var<uniform> p: Params;
// Leave room for next_rank and workgroup alignment on Safari.
var<workgroup> removed: array<u32, 1024>;
var<workgroup> next_rank: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32) {
    for (var word = lane; word < p.words; word += 64u) {
        if (p.first_row != 0u) { removed[word] = state[word]; }
    }
    var kept = 0u;
    if (lane == 0u && p.first_row != 0u) { kept = output[0].x; }
    workgroupBarrier();
    var row = p.first_row;
    loop {
        if (lane == 0u) {
            var candidate = row;
            while (candidate < p.end_row && (removed[candidate / 32u] & (1u << (candidate % 32u))) != 0u) {
                candidate++;
            }
            next_rank = candidate;
        }
        row = workgroupUniformLoad(&next_rank);
        if (row >= p.end_row) { break; }
        if (lane == 0u) {
            kept++;
            output[kept] = order[row];
        }
        let first_word = row / 32u;
        let offset = (row - p.first_row) * p.words;
        for (var word = first_word + lane; word < p.words; word += 64u) {
            removed[word] |= masks[offset + word];
        }
        workgroupBarrier();
        row++;
    }
    for (var word = lane; word < p.words; word += 64u) { state[word] = removed[word]; }
    if (lane == 0u) { output[0] = vec2<u32>(kept, 0u); }
}
)wgsl";

        void nms(const c10::OperatorHandle &op, torch::jit::Stack *stack)
        {
            constexpr size_t nargs = 3;
            const auto boxes = torch::jit::peek(stack, 0, nargs).toTensor();
            const auto scores = torch::jit::peek(stack, 1, nargs).toTensor();
            const auto iou = torch::jit::peek(stack, 2, nargs).toDouble();
            if (boxes.scalar_type() != at::kFloat || scores.scalar_type() != at::kFloat ||
                boxes.device() != scores.device() || boxes.dim() != 2 || boxes.size(1) != 4 ||
                scores.dim() != 1 || boxes.size(0) != scores.size(0) || boxes.layout() != at::kStrided ||
                scores.layout() != at::kStrided || boxes.size(0) > kMaxWords * kTile)
            {
                cpu_fallback(op, stack);
                return;
            }

            const int64_t n = boxes.size(0);
            auto options = boxes.options().dtype(at::kLong);
            if (n == 0)
            {
                torch::jit::drop(stack, nargs);
                stack->emplace_back(at::empty({0}, options));
                return;
            }

            // CPU compares a float IoU against a double threshold. Round down
            // so the shader's strict comparison makes the same decision.
            float threshold = static_cast<float>(iou);
            if (static_cast<double>(threshold) > iou)
                threshold = std::nextafter(threshold, -std::numeric_limits<float>::infinity());
            if (std::isnan(iou))
                threshold = std::numeric_limits<float>::infinity();

            auto sorted = at::argsort(scores, /*stable=*/true, /*dim=*/0, /*descending=*/true);
            auto contiguous = boxes.contiguous();
            const auto box_window = core::window_of(contiguous);
            const auto order_window = core::window_of(sorted);
            TORCH_INTERNAL_ASSERT(order_window.offset == 0);

            const int64_t words = (n + kTile - 1) / kTile;
            const int64_t rows_per_pass = std::min(words, kMaskBudget / (words * kTile * 4)) * kTile;
            auto masks = at::empty({std::min(n, rows_per_pass), words}, boxes.options().dtype(at::kInt));
            auto state = at::empty({words}, masks.options());
            auto output = at::empty({n + 1}, options);
            const auto mask_buffer = core::window_of(masks).binding;
            const std::vector<core::BufferBinding> overlap_buffers{box_window.binding, order_window.binding, mask_buffer};
            const std::vector<core::BufferBinding> select_buffers{order_window.binding, mask_buffer,
                                                               core::window_of(state).binding, core::window_of(output).binding};
            const auto &overlap = core::get_pipeline(overlap_source, "nms_overlap");
            const auto &select = core::get_pipeline(select_source, "nms_select");
            for (int64_t first = 0; first < n; first += rows_per_pass)
            {
                const int64_t end = std::min(first + rows_per_pass, n);
                core::Params overlap_params;
                overlap_params.u32(n).u32(words).u32(first).u32(box_window.offset).f32(threshold).align16();
                core::Grid grid;
                grid.x = (end - first + kTile - 1) / kTile;
                grid.y = words;
                core::launch(overlap, overlap_buffers, overlap_params.data(), overlap_params.size(), grid);

                core::Params select_params;
                select_params.u32(words).u32(first).u32(end).align16();
                core::launch(select, select_buffers, select_params.data(), select_params.size(), {});
            }
            // Only the result length crosses back to the CPU. The indices
            // stay on the device so subsequent indexing can run on WebGPU.
            const auto kept = output[0].item<int64_t>();
            torch::jit::drop(stack, nargs);
            stack->emplace_back(output.narrow(0, 1, kept));
        }
    }

    TORCH_LIBRARY_IMPL(torchvision, PrivateUse1, m)
    {
        m.impl("nms", torch::CppFunction::makeFromBoxedFunction<&nms>());
    }

    TORCH_LIBRARY_IMPL(torchvision, AutogradPrivateUse1, m)
    {
        m.impl("nms", torch::CppFunction::makeFallthrough());
    }
}
