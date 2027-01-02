; RUN: opt -S -passes=amdgpu-lower-buffer-fat-pointers,verify < %s | FileCheck %s

target triple = "amdgpu9.42-amd-amdhsa"

; A strided pointer has no single value left to describe after the
; split, so its debug record becomes poison while locations survive.
define i32 @f(ptr addrspace(8) inreg %r) !dbg !7 {
; CHECK-LABEL: define i32 @f(
; CHECK: #dbg_value({ ptr addrspace(8), i32, i32 } poison,
; CHECK: llvm.amdgcn.struct.ptr.buffer.load.i32{{.*}}, !dbg ![[LOC:[0-9]+]]
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9), !dbg !13
  call void @llvm.dbg.value(metadata ptr addrspace(9) %p, metadata !14, metadata !DIExpression()), !dbg !13
  %v = load i32, ptr addrspace(9) %p, align 4, !dbg !13
  ret i32 %v, !dbg !13
}

declare void @llvm.dbg.value(metadata, metadata, metadata)
!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "x", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "x.c", directory: "/tmp")
!3 = !{i32 2, !"Dwarf Version", i32 4}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!7 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !8, scopeLine: 1, unit: !0)
!8 = !DISubroutineType(types: !9)
!9 = !{!10, !10}
!10 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!13 = !DILocation(line: 1, scope: !7)
!14 = !DILocalVariable(name: "p", scope: !7, file: !1, line: 1, type: !10)
