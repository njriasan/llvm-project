; RUN: llc -mtriple=amdgpu12.50 -filetype=null %s 2>&1 | FileCheck %s

; CHECK: warning: {{.*}}: unknown amdgpu-synchronize-traffic metadata 'bogus'

define amdgpu_kernel void @test_unknown_traffic() {
  fence syncscope("agent") release, !mmra !{!"amdgpu-synchronize-traffic", !"bogus"}
  ret void
}
