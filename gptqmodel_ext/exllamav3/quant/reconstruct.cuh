#pragma once

#include <ATen/Tensor.h>

void reconstruct
(
    at::Tensor unpacked,
    at::Tensor packed,
    int64_t K,
    bool mcg,
    bool mul1
);

void reconstruct_frac
(
    at::Tensor unpacked,
    at::Tensor packed,
    int ka,
    int64_t mask,
    bool mcg,
    bool mul1
);
