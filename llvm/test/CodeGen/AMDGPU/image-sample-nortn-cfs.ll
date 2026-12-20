; RUN: llc -mtriple=amdgpu13.10 --show-mc-encoding < %s | FileCheck %s
; The no-return sample shares the returning form's opcode, so its cache
; fill size must reach the encoding, not just the printed assembly.
; CHECK: image_sample off, {{.*}} cfs:CFS_64B ; encoding: [0x00,0x02,
define amdgpu_ps void @f(<8 x i32> inreg %rsrc, <4 x i32> inreg %samp, float %s) {
  call void @llvm.amdgcn.image.sample.1d.nortn.f32.v8i32.v4i32(i32 15, float %s, <8 x i32> %rsrc, <4 x i32> %samp, i1 false, i32 0, i32 0), !amdgpu.cfs !0
  ret void
}
declare void @llvm.amdgcn.image.sample.1d.nortn.f32.v8i32.v4i32(i32 immarg, float, <8 x i32>, <4 x i32>, i1 immarg, i32 immarg, i32 immarg)
!0 = !{i32 2}
