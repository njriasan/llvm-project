# RUN: llvm-mca -mtriple=amdgpu9.50 --instruction-info --iterations=1 < %s | FileCheck --check-prefix=GFX950 %s
# RUN: llvm-mca -mtriple=amdgpu9.42 --instruction-info --iterations=1 < %s | FileCheck --check-prefix=GFX942 %s

# On gfx950, ds_read2_b64 and ds_read2st64_b64 keep the LDS pipeline busy four
# times as long as one ds_read_b64.

ds_read_b64 v[0:1], v4
ds_read2_b64 v[0:3], v4 offset1:8
ds_read2st64_b64 v[0:3], v4 offset1:1

# GFX950:      [1]    [2]    [3]    [4]    [5]    [6]    Instructions:
# GFX950-NEXT:  1      5     1.00    *             U     ds_read_b64 v[0:1], v4
# GFX950-NEXT:  1      5     4.00    *             U     ds_read2_b64 v[0:3], v4 offset1:8
# GFX950-NEXT:  1      5     4.00    *             U     ds_read2st64_b64 v[0:3], v4 offset1:1

# GFX942:      [1]    [2]    [3]    [4]    [5]    [6]    Instructions:
# GFX942-NEXT:  1      5     1.00    *             U     ds_read_b64 v[0:1], v4
# GFX942-NEXT:  1      5     1.00    *             U     ds_read2_b64 v[0:3], v4 offset1:8
# GFX942-NEXT:  1      5     1.00    *             U     ds_read2st64_b64 v[0:3], v4 offset1:1
