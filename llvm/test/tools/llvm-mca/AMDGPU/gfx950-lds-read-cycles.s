# RUN: llvm-mca -mtriple=amdgpu9.50 --resource-pressure --iterations=1 < %s | FileCheck --check-prefix=GFX950 %s
# RUN: llvm-mca -mtriple=amdgpu9.42 --resource-pressure --iterations=1 < %s | FileCheck --check-prefix=GFX942 %s

# LDS pipeline cycles (HWLGKM, column [2]) of conflict-free LDS reads on gfx950.
# Reads that were not measured keep one cycle.

ds_read_b32 v0, v4
ds_read_u8 v0, v4
ds_read_b64 v[0:1], v4
ds_read_b128 v[0:3], v4
ds_read2_b64 v[0:3], v4 offset1:8
ds_read2st64_b64 v[0:3], v4 offset1:1
ds_read2_b32 v[0:1], v4 offset1:8
ds_read_u8_d16 v0, v4
ds_read_b96 v[0:2], v4
ds_write_b64 v4, v[0:1]

# GFX950:      Resource pressure by instruction:
# GFX950-NEXT: [0]    [1]    [2]    [3]    [4]    [5]    [6]    Instructions:
# GFX950-NEXT:  -      -     2.00    -      -      -      -     ds_read_b32 v0, v4
# GFX950-NEXT:  -      -     2.00    -      -      -      -     ds_read_u8 v0, v4
# GFX950-NEXT:  -      -     2.00    -      -      -      -     ds_read_b64 v[0:1], v4
# GFX950-NEXT:  -      -     4.00    -      -      -      -     ds_read_b128 v[0:3], v4
# GFX950-NEXT:  -      -     8.00    -      -      -      -     ds_read2_b64 v[0:3], v4 offset1:8
# GFX950-NEXT:  -      -     8.00    -      -      -      -     ds_read2st64_b64 v[0:3], v4 offset1:1
# GFX950-NEXT:  -      -     1.00    -      -      -      -     ds_read2_b32 v[0:1], v4 offset1:8
# GFX950-NEXT:  -      -     1.00    -      -      -      -     ds_read_u8_d16 v0, v4
# GFX950-NEXT:  -      -     1.00    -      -      -      -     ds_read_b96 v[0:2], v4
# GFX950-NEXT:  -      -     1.00    -      -      -      -     ds_write_b64 v4, v[0:1]

# GFX942:      Resource pressure by instruction:
# GFX942-NEXT: [0]    [1]    [2]    [3]    [4]    [5]    [6]    Instructions:
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read_b32 v0, v4
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read_u8 v0, v4
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read_b64 v[0:1], v4
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read_b128 v[0:3], v4
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read2_b64 v[0:3], v4 offset1:8
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read2st64_b64 v[0:3], v4 offset1:1
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read2_b32 v[0:1], v4 offset1:8
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read_u8_d16 v0, v4
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_read_b96 v[0:2], v4
# GFX942-NEXT:  -      -     1.00    -      -      -      -     ds_write_b64 v4, v[0:1]
