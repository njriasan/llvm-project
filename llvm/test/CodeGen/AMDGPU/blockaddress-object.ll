; NOTE: Do not autogenerate. No update script handles llvm-objdump output.
; RUN: llc -global-isel=0 -mtriple=amdgpu9.50-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu9.50--amdhsa -dr - | FileCheck --check-prefix=GFX950-SDAG %s
; RUN: llc -global-isel=0 -mtriple=amdgpu12.00-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu12.00--amdhsa -dr - | FileCheck --check-prefix=GFX1200-SDAG %s
; RUN: llc -global-isel=0 -mtriple=amdgpu12.50-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu12.50--amdhsa -dr - | FileCheck --check-prefix=GFX1250 %s
; RUN: llc -global-isel=1 -mtriple=amdgpu9.50-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu9.50--amdhsa -dr - | FileCheck --check-prefix=GFX950-GISEL %s
; RUN: llc -global-isel=1 -mtriple=amdgpu12.00-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu12.00--amdhsa -dr - | FileCheck --check-prefix=GFX1200-GISEL %s
; RUN: llc -global-isel=1 -mtriple=amdgpu12.50-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu12.50--amdhsa -dr - | FileCheck --check-prefix=GFX1250 %s

; The block precedes the use, so the offset is -12 and only the object
; shows how MC lays it out. Without 64-bit literals each half carries its
; own rel32 relocation inside a four-byte literal; gfx1200 is the risky
; case, with a 64-bit add but no 64-bit literal, while gfx1250 resolves
; -12 into its literal. The -NEXT on the following instruction matters: a
; fixup wider than its slot would corrupt it with 0xff bytes.

; GFX950-SDAG-LABEL: <store_blockaddress_backward>:
; GFX950-SDAG:       s_cbranch_scc1 12 // 000000000010: BF85000C
; GFX950-SDAG-NEXT:  s_load_dwordx2 s[0:1], s[4:5], 0x0 // 000000000014: C0060002 00000000
; GFX950-SDAG-NEXT:  s_getpc_b64 s[2:3] // 00000000001C: BE821C00
; GFX950-SDAG-NEXT:  s_add_u32 s2, s2, lit(0x0) // 000000000020: 8002FF02 00000000
; GFX950-SDAG-NEXT:  0000000000000024: R_AMDGPU_REL32_LO .text+0x18
; GFX950-SDAG-NEXT:  s_addc_u32 s3, s3, lit(0x0) // 000000000028: 8203FF03 00000000
; GFX950-SDAG-NEXT:  000000000000002c: R_AMDGPU_REL32_HI .text+0x20
; GFX950-SDAG-NEXT:  v_mov_b32_e32 v0, 0 // 000000000030: 7E000280
;
; GFX1200-SDAG-LABEL: <store_blockaddress_backward>:
; GFX1200-SDAG:       s_cbranch_scc1 16 // 000000000010: BFA20010
; GFX1200-SDAG-NEXT:  s_load_b64 s[0:1], s[4:5], 0x0 // 000000000014: F4002002 F8000000
; GFX1200-SDAG-NEXT:  s_getpc_b64 s[2:3] // 00000000001C: BE824700
; GFX1200-SDAG-NEXT:  s_sext_i32_i16 s3, s3 // 000000000020: BE830F03
; GFX1200-SDAG-NEXT:  s_add_co_u32 s2, s2, lit(0x0) // 000000000024: 8002FF02 00000000
; GFX1200-SDAG-NEXT:  0000000000000028: R_AMDGPU_REL32_LO .text+0x1c
; GFX1200-SDAG-NEXT:  s_add_co_ci_u32 s3, s3, lit(0x0) // 00000000002C: 8203FF03 00000000
; GFX1200-SDAG-NEXT:  0000000000000030: R_AMDGPU_REL32_HI .text+0x24
; GFX1200-SDAG-NEXT:  s_delay_alu instid0(SALU_CYCLE_1) // 000000000034: BF870009
;
; GFX1250-LABEL: <store_blockaddress_backward>:
; GFX1250:       s_cbranch_scc1 12 // 00000000002C: BFA2000C
; GFX1250-NEXT:  s_load_b64 s[0:1], s[4:5], 0x0 nv // 000000000030: F4102002 F8000000
; GFX1250-NEXT:  s_get_pc_i64 s[2:3] // 000000000038: BE824700
; GFX1250-NEXT:  s_add_nc_u64 s[2:3], s[2:3], lit64(0xfffffffffffffff4) // 00000000003C: A982FE02 FFFFFFF4 FFFFFFFF
; GFX1250-NEXT:  v_mov_b32_e32 v2, 0 // 000000000048: 7E040280
;
; GFX950-GISEL-LABEL: <store_blockaddress_backward>:
; GFX950-GISEL:       s_cbranch_scc1 12 // 000000000010: BF85000C
; GFX950-GISEL-NEXT:  s_load_dwordx2 s[0:1], s[4:5], 0x0 // 000000000014: C0060002 00000000
; GFX950-GISEL-NEXT:  s_getpc_b64 s[2:3] // 00000000001C: BE821C00
; GFX950-GISEL-NEXT:  s_add_u32 s2, s2, lit(0x0) // 000000000020: 8002FF02 00000000
; GFX950-GISEL-NEXT:  0000000000000024: R_AMDGPU_REL32_LO .text+0x18
; GFX950-GISEL-NEXT:  s_addc_u32 s3, s3, lit(0x0) // 000000000028: 8203FF03 00000000
; GFX950-GISEL-NEXT:  000000000000002c: R_AMDGPU_REL32_HI .text+0x20
; GFX950-GISEL-NEXT:  v_mov_b64_e32 v[0:1], s[2:3] // 000000000030: 7E007002
;
; GFX1200-GISEL-LABEL: <store_blockaddress_backward>:
; GFX1200-GISEL:       s_cbranch_scc1 15 // 000000000010: BFA2000F
; GFX1200-GISEL-NEXT:  s_load_b64 s[0:1], s[4:5], 0x0 // 000000000014: F4002002 F8000000
; GFX1200-GISEL-NEXT:  s_getpc_b64 s[2:3] // 00000000001C: BE824700
; GFX1200-GISEL-NEXT:  s_sext_i32_i16 s3, s3 // 000000000020: BE830F03
; GFX1200-GISEL-NEXT:  s_add_co_u32 s2, s2, lit(0x0) // 000000000024: 8002FF02 00000000
; GFX1200-GISEL-NEXT:  0000000000000028: R_AMDGPU_REL32_LO .text+0x1c
; GFX1200-GISEL-NEXT:  s_add_co_ci_u32 s3, s3, lit(0x0) // 00000000002C: 8203FF03 00000000
; GFX1200-GISEL-NEXT:  0000000000000030: R_AMDGPU_REL32_HI .text+0x24
; GFX1200-GISEL-NEXT:  v_mov_b32_e32 v2, 0 // 000000000034: 7E040280
define amdgpu_kernel void @store_blockaddress_backward(ptr addrspace(1) %p, i32 %cond) {
entry:
  %c = icmp ne i32 %cond, 0
  br i1 %c, label %bb, label %exit
bb:
  br label %use
use:
  store ptr blockaddress(@store_blockaddress_backward, %bb), ptr addrspace(1) %p, align 8
  br label %exit
exit:
  ret void
}
