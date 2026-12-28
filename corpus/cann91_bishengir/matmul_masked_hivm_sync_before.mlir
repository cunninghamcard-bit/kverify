func.func @triton_matmul_masked_infer_task_type_function() -> i8 attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<infer_task_type_function>} {
  %c20_i8 = arith.constant 20 : i8
  return %c20_i8 : i8
}

// -----// IR Dump Before GraphSyncSolver (hivm-graph-sync-solver) //----- //
func.func @triton_matmul_masked(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, false, false, false, false, false, false, false, false, false]> : vector<15xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c2048_i64 = arith.constant 2048 : i64
  %c0_i64 = arith.constant 0 : i64
  %cst = arith.constant 0.000000e+00 : f16
  %c32 = arith.constant 32 : index
  %c0 = arith.constant 0 : index
  %c32_i32 = arith.constant 32 : i32
  %c0_i32 = arith.constant 0 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg12, %arg13 : i32
  %1 = arith.muli %0, %arg14 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.divsi %3, %arg14 : i32
  %5 = arith.remsi %4, %arg13 : i32
  %6 = arith.muli %arg14, %arg13 : i32
  %7 = arith.divsi %3, %6 : i32
  %8 = arith.remsi %7, %arg12 : i32
  %9 = arith.muli %8, %c32_i32 : i32
  %10 = arith.muli %5, %c32_i32 : i32
  %11 = arith.muli %arg10, %c32_i32 : i32
  %12 = arith.index_cast %9 : i32 to index
  %13 = arith.index_cast %arg9 : i32 to index
  %14 = affine.apply affine_map<()[s0, s1] -> (s0 * s1)>()[%12, %13]
  %15 = arith.index_cast %arg10 : i32 to index
  %16 = arith.index_cast %10 : i32 to index
  %17 = arith.index_cast %arg6 : i32 to index
  %18 = affine.max affine_map<()[s0, s1] -> (s1, s0)>()[%12, %17]
  %19 = affine.min affine_map<()[s0, s1] -> (s1 + 32, s0)>()[%18, %12]
  %20 = affine.min affine_map<()[s0, s1] -> (32, s0 - s1)>()[%19, %12]
  %21 = arith.cmpi slt, %20, %c32 : index
  %22 = arith.index_cast %arg7 : i32 to index
  %23 = affine.max affine_map<()[s0, s1] -> (s1, s0)>()[%16, %22]
  %24 = affine.min affine_map<()[s0, s1] -> (s1 + 32, s0)>()[%23, %16]
  %25 = affine.min affine_map<()[s0, s1] -> (32, s0 - s1)>()[%24, %16]
  %26 = arith.cmpi slt, %25, %c32 : index
  %27 = arith.index_cast %11 : i32 to index
  %28 = hivm.hir.pointer_cast(%c0_i64) : memref<2x2x16x16xf32, #hivm.address_space<cc>>
  %cast = memref.cast %28 : memref<2x2x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
  %29:2 = scf.for %arg15 = %c0_i32 to %arg8 step %c32_i32 iter_args(%arg16 = %14, %arg17 = %c0) -> (index, index)  : i32 {
    %34 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg17, %16]
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [%34], sizes: [32, 32], strides: [%15, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg3 to offset: [%arg16], sizes: [32, 32], strides: [%13, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %35 = arith.subi %arg8, %arg15 : i32
    %36 = hivm.hir.pointer_cast(%c0_i64) : memref<2x2x16x16xf16, #hivm.address_space<cbuf>>
    %cast_4 = memref.cast %36 : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
    %37 = arith.index_cast %35 : i32 to index
    %38 = affine.max affine_map<()[s0] -> (0, s0)>()[%37]
    %39 = affine.min affine_map<()[s0] -> (32, s0)>()[%38]
    %40 = arith.cmpi slt, %39, %c32 : index
    %41 = arith.ori %21, %40 : i1
    %subview_5 = memref.subview %reinterpret_cast_3[0, 0] [%20, %39] [1, 1] : memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %42 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%20]
    %43 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%39]
    %subview_6 = memref.subview %36[0, 0, 0, 0] [%43, %42, 16, 16] [1, 1, 1, 1] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>>
    %cast_7 = memref.cast %subview_6 : memref<?x?x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
    scf.if %41 {
      %collapse_shape = memref.collapse_shape %36 [[0, 1, 2, 3]] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> into memref<1024xf16, #hivm.address_space<cbuf>>
      hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<1024xf16, #hivm.address_space<cbuf>>)
    } {hivm.unlikely_condition}
    hivm.hir.nd2nz {dst_continuous} ins(%subview_5 : memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_7 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
    %44 = hivm.hir.pointer_cast(%c2048_i64) : memref<2x2x16x16xf16, #hivm.address_space<cbuf>>
    %cast_8 = memref.cast %44 : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
    %45 = arith.ori %40, %26 : i1
    %subview_9 = memref.subview %reinterpret_cast_2[0, 0] [%39, %25] [1, 1] : memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %46 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%25]
    %subview_10 = memref.subview %44[0, 0, 0, 0] [%46, %43, 16, 16] [1, 1, 1, 1] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>>
    %cast_11 = memref.cast %subview_10 : memref<?x?x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
    scf.if %45 {
      %collapse_shape = memref.collapse_shape %44 [[0, 1, 2, 3]] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> into memref<1024xf16, #hivm.address_space<cbuf>>
      hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<1024xf16, #hivm.address_space<cbuf>>)
    } {hivm.unlikely_condition}
    hivm.hir.nd2nz {dst_continuous} ins(%subview_9 : memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_11 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
    %47 = arith.cmpi eq, %arg15, %c0_i32 : i32
    hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_4, %cast_8, %47, %20, %39, %25 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast : memref<?x?x?x?xf32, #hivm.address_space<cc>>)
    %48 = affine.apply affine_map<()[s0] -> (s0 + 32)>()[%arg16]
    %49 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg17, %27]
    scf.yield %48, %49 : index, index
  } {tt.num_stages = 2 : i32}
  %30 = arith.index_cast %arg11 : i32 to index
  %31 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 * s2)>()[%16, %12, %30]
  %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%31], sizes: [32, 32], strides: [%30, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
  %32 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%20]
  %33 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%25]
  %subview = memref.subview %28[0, 0, 0, 0] [%33, %32, 16, 16] [1, 1, 1, 1] : memref<2x2x16x16xf32, #hivm.address_space<cc>> to memref<?x?x16x16xf32, strided<[512, 256, 16, 1]>, #hivm.address_space<cc>>
  %cast_0 = memref.cast %subview : memref<?x?x16x16xf32, strided<[512, 256, 16, 1]>, #hivm.address_space<cc>> to memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cc>>
  %subview_1 = memref.subview %reinterpret_cast[0, 0] [%20, %25] [1, 1] : memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%cast_0 : memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cc>>) outs(%subview_1 : memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
  return
}
