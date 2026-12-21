; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s

; The register struct isn't a byte layout, so a GEP through a type
; containing a strided pointer has to become a byte offset before the
; remapping runs, even in another address space.
define i32 @gep_global(ptr addrspace(8) inreg %rsrc, ptr addrspace(1) %g, i32 %i) {
; CHECK-LABEL: gep_global:
; CHECK: global_load_dword {{.*}} offset:64
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9) %p, i32 %i)
  %v = load i32, ptr addrspace(9) %q, align 4
  %f = getelementptr { i8, ptr addrspace(9), i32 }, ptr addrspace(1) %g, i64 0, i32 2
  %w = load i32, ptr addrspace(1) %f, align 4
  %s = add i32 %v, %w
  ret i32 %s
}

define i32 @gep_strided(ptr addrspace(8) inreg %rsrc, i32 %i) {
; CHECK-LABEL: gep_strided:
; CHECK: buffer_load_dword {{.*}} idxen offset:32
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9) %p, i32 %i)
  %g = getelementptr { i8, ptr addrspace(9) }, ptr addrspace(9) %q, i32 0, i32 1
  %v = load i32, ptr addrspace(9) %g, align 4
  ret i32 %v
}

; Pointer attributes a frontend puts on a call site can't stay on the
; struct.
declare i32 @ext(ptr addrspace(9))
define i32 @call_attrs(ptr addrspace(9) %p) {
; CHECK-LABEL: call_attrs:
  %v = call i32 @ext(ptr addrspace(9) align 4 nonnull noundef dereferenceable(4) %p)
  ret i32 %v
}

; Moving a function keeps its COMDAT group.
$comdat_fn = comdat any
define linkonce_odr i32 @comdat_fn(ptr addrspace(9) %p) comdat prefalign(256) {
; CHECK: .section .text.comdat_fn,"axG",@progbits,comdat_fn,comdat
; CHECK: .p2align 8
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

; An unused declaration needs no remapping and no diagnostic.
declare i32 @unused_vector(<2 x ptr addrspace(9)>)

define i32 @debug_body(ptr addrspace(8) inreg %r) !dbg !7 {
; CHECK-LABEL: debug_body:
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9), !dbg !13
  %v = load i32, ptr addrspace(9) %p, align 4, !dbg !13
  ret i32 %v, !dbg !13
}

@g9 = addrspace(9) global i32 0
; Metadata can carry a strided constant no instruction could use; the
; mapper gives it poison rather than a mismatched aggregate.
define i32 @metadata_global(ptr addrspace(8) inreg %r) {
; CHECK-LABEL: metadata_global:
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %v = load i32, ptr addrspace(9) %p, align 4, !foo !15
  ret i32 %v
}

; An alloc variant keeps the same signature, and return-only captures
; don't survive a return that isn't a pointer.
declare ptr addrspace(9) @f_zeroed(i32) #1
define ptr addrspace(9) @alloc_fn(i32 %n) #0 { ret ptr addrspace(9) null }
define ptr addrspace(9) @captures_ret(ptr addrspace(1) captures(ret: address, read_provenance) %a, ptr addrspace(9) %p) {
  ret ptr addrspace(9) %p
}
attributes #0 = { allockind("alloc,uninitialized") allocsize(0) "alloc-family"="x" "alloc-variant-zeroed"="f_zeroed" }
attributes #1 = { allockind("alloc,zeroed") allocsize(0) "alloc-family"="x" }

declare ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9), i32)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "x", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "x.c", directory: "/tmp")
!3 = !{i32 2, !"Dwarf Version", i32 4}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!7 = distinct !DISubprogram(name: "debug_body", scope: !1, file: !1, line: 1, type: !8, scopeLine: 1, unit: !0)
!8 = !DISubroutineType(types: !9)
!9 = !{!10, !10}
!10 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!13 = !DILocation(line: 1, scope: !7)
!15 = !{{ptr addrspace(9), i32} {ptr addrspace(9) @g9, i32 1}, target("foo", ptr addrspace(9)) poison}
