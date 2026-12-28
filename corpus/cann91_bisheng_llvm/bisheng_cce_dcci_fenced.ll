; ModuleID = '/tmp/kverify_real_eval/cce_src/bisheng_cce_dcci_fenced.cpp'
source_filename = "/tmp/kverify_real_eval/cce_src/bisheng_cce_dcci_fenced.cpp"
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

; Function Attrs: mustprogress uwtable
define dso_local void @bisheng_cce_dcci_fenced(ptr addrspace(1) noundef %0, ptr addrspace(1) noundef %1, ptr addrspace(1) noundef %2, ptr noalias nocapture noundef readonly %3) local_unnamed_addr #0 {
  %5 = load i64, ptr %3, align 8, !tbaa !6
  %6 = tail call i64 @llvm.cce.get.block.idx()
  %7 = shl nsw i64 %6, 8
  %8 = add nsw i64 %7, 256
  %9 = icmp sgt i64 %8, %5
  br i1 %9, label %14, label %10

10:                                               ; preds = %4
  %11 = getelementptr inbounds half, ptr addrspace(1) %0, i64 %7
  store half 0xH0000, ptr addrspace(1) %11, align 2, !tbaa !11
  tail call void @llvm.cce.dcci()
  tail call void @llvm.cce.set.flag(i32 noundef 0, i32 noundef 4, i32 noundef 1)
  tail call void @llvm.cce.wait.flag(i32 noundef 0, i32 noundef 4, i32 noundef 1)
  tail call void @llvm.cce.copy.gm.to.ubuf(ptr addrspace(2) noundef null, ptr addrspace(1) noundef %11, i64 noundef 512)
  %12 = getelementptr inbounds half, ptr addrspace(1) %1, i64 %7
  tail call void @llvm.cce.copy.gm.to.ubuf(ptr addrspace(2) noundef nonnull inttoptr (i64 512 to ptr addrspace(2)), ptr addrspace(1) noundef %12, i64 noundef 512)
  tail call void @llvm.cce.set.flag(i32 noundef 4, i32 noundef 1, i32 noundef 0)
  tail call void @llvm.cce.wait.flag(i32 noundef 4, i32 noundef 1, i32 noundef 0)
  tail call void @llvm.cce.vadd(ptr addrspace(2) noundef nonnull inttoptr (i64 1024 to ptr addrspace(2)), ptr addrspace(2) noundef null, ptr addrspace(2) noundef nonnull inttoptr (i64 512 to ptr addrspace(2)), i64 noundef 512)
  tail call void @llvm.cce.set.flag(i32 noundef 1, i32 noundef 5, i32 noundef 0)
  tail call void @llvm.cce.wait.flag(i32 noundef 1, i32 noundef 5, i32 noundef 0)
  %13 = getelementptr inbounds half, ptr addrspace(1) %2, i64 %7
  tail call void @llvm.cce.copy.ubuf.to.gm.align(ptr addrspace(1) noundef %13, ptr addrspace(2) noundef nonnull inttoptr (i64 1024 to ptr addrspace(2)), i64 noundef 512)
  br label %14

14:                                               ; preds = %10, %4
  ret void
}

declare i64 @llvm.cce.get.block.idx() #1

declare void @llvm.cce.dcci() #1

declare void @llvm.cce.set.flag(i32 noundef, i32 noundef, i32 noundef) #1

declare void @llvm.cce.wait.flag(i32 noundef, i32 noundef, i32 noundef) #1

declare void @llvm.cce.copy.gm.to.ubuf(ptr addrspace(2) noundef, ptr addrspace(1) noundef, i64 noundef) #1

declare void @llvm.cce.vadd(ptr addrspace(2) noundef, ptr addrspace(2) noundef, ptr addrspace(2) noundef, i64 noundef) #1

declare void @llvm.cce.copy.ubuf.to.gm.align(ptr addrspace(1) noundef, ptr addrspace(2) noundef, i64 noundef) #1

attributes #0 = { mustprogress uwtable "frame-pointer"="non-leaf" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+neon,+outline-atomics,+v8a" }
attributes #1 = { "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+neon,+outline-atomics,+v8a" }

!llvm.module.flags = !{!0, !1, !2, !3, !4}
!llvm.ident = !{!5}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{i32 7, !"frame-pointer", i32 1}
!5 = !{!"2026-07-30T20:53:21+08:00 clang version 15.0.5 (clang-5c68a1cb1231 flang-5c68a1cb1231)"}
!6 = !{!7, !8, i64 0}
!7 = !{!"_ZTS10TilingData", !8, i64 0, !8, i64 8}
!8 = !{!"long", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!12, !12, i64 0}
!12 = !{!"_Float16", !9, i64 0}
