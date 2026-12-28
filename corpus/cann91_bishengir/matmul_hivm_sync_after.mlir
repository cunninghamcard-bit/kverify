func.func @triton_matmul_pipelined(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, false, false, false, false, false, false, false, false, false]> : vector<15xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c2_i64 = arith.constant 2 : i64
  %c1_i64 = arith.constant 1 : i64
  %c0_i64 = arith.constant 0 : i64
  %c1_i64_0 = arith.constant 1 : i64
  %c2048_i64 = arith.constant 2048 : i64
  %c0_i64_1 = arith.constant 0 : i64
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
  %17 = arith.index_cast %11 : i32 to index
  %18 = hivm.hir.pointer_cast(%c0_i64_1) : memref<2x2x16x16xf32, #hivm.address_space<cc>>
  %cast = memref.cast %18 : memref<2x2x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
  %19:2 = scf.for %arg15 = %c0_i32 to %arg8 step %c32_i32 iter_args(%arg16 = %14, %arg17 = %c0) -> (index, index)  : i32 {
    %32 = arith.index_cast %arg15 : i32 to index
    %33 = arith.index_cast %c0_i32 : i32 to index
    %34 = arith.index_cast %arg8 : i32 to index
    %35 = arith.index_cast %c32_i32 : i32 to index
    %36 = affine.apply affine_map<()[s0, s1, s2] -> ((s0 - s1) floordiv s2)>()[%32, %33, %35]
    %37 = arith.index_cast %36 : index to i64
    %38 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg17, %16]
    %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%38], sizes: [32, 32], strides: [%15, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %reinterpret_cast_5 = memref.reinterpret_cast %arg3 to offset: [%arg16], sizes: [32, 32], strides: [%13, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %39 = arith.subi %arg8, %arg15 : i32
    %40 = hivm.hir.pointer_cast(%c0_i64_1) : memref<2x2x16x16xf16, #hivm.address_space<cbuf>>
    %cast_6 = memref.cast %40 : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
    %41 = arith.index_cast %39 : i32 to index
    %42 = affine.max affine_map<()[s0] -> (0, s0)>()[%41]
    %43 = affine.min affine_map<()[s0] -> (32, s0)>()[%42]
    %44 = arith.cmpi slt, %43, %c32 : index
    %subview_7 = memref.subview %reinterpret_cast_5[0, 0] [32, %43] [1, 1] : memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<32x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %45 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%43]
    %subview_8 = memref.subview %40[0, 0, 0, 0] [%45, 2, 16, 16] [1, 1, 1, 1] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x2x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>>
    %cast_9 = memref.cast %subview_8 : memref<?x2x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
    scf.if %44 {
      hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
      %collapse_shape = memref.collapse_shape %40 [[0, 1, 2, 3]] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> into memref<1024xf16, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<1024xf16, #hivm.address_space<cbuf>>)
      hivm.hir.pipe_barrier[<PIPE_MTE2>]
    } {hivm.unlikely_condition}
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
    hivm.hir.nd2nz {dst_continuous} ins(%subview_7 : memref<32x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_9 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
    %46 = hivm.hir.pointer_cast(%c2048_i64) : memref<2x2x16x16xf16, #hivm.address_space<cbuf>>
    %cast_10 = memref.cast %46 : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
    %subview_11 = memref.subview %reinterpret_cast_4[0, 0] [%43, 32] [1, 1] : memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %subview_12 = memref.subview %46[0, 0, 0, 0] [2, %45, 16, 16] [1, 1, 1, 1] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> to memref<2x?x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>>
    %cast_13 = memref.cast %subview_12 : memref<2x?x16x16xf16, strided<[512, 256, 16, 1]>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
    scf.if %44 {
      hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
      %collapse_shape = memref.collapse_shape %46 [[0, 1, 2, 3]] : memref<2x2x16x16xf16, #hivm.address_space<cbuf>> into memref<1024xf16, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.vbrc ins(%cst : f16) outs(%collapse_shape : memref<1024xf16, #hivm.address_space<cbuf>>)
      hivm.hir.pipe_barrier[<PIPE_MTE2>]
    } {hivm.unlikely_condition}
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
    hivm.hir.nd2nz {dst_continuous} ins(%subview_11 : memref<?x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_13 : memref<?x?x?x?xf16, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
    %47 = arith.cmpi eq, %arg15, %c0_i32 : i32
    %c-1_i64 = arith.constant -1 : i64
    hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_6, %cast_10, %47, %c32, %43, %c32 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c0_i64, %c1_i64_0, %c1_i64, %c2_i64, %37, %c-1_i64, %c-1_i64 : i64, i64, i64, i64, i64, i64, i64)
    %48 = affine.apply affine_map<()[s0] -> (s0 + 32)>()[%arg16]
    %49 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg17, %17]
    scf.yield %48, %49 : index, index
  } {tt.num_stages = 2 : i32}
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
  hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  %20 = arith.index_cast %arg11 : i32 to index
  %21 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 * s2)>()[%16, %12, %20]
  %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%21], sizes: [32, 32], strides: [%20, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
  %22 = arith.index_cast %arg6 : i32 to index
  %23 = affine.max affine_map<()[s0, s1] -> (s1, s0)>()[%12, %22]
  %24 = affine.min affine_map<()[s0, s1] -> (s1 + 32, s0)>()[%23, %12]
  %25 = arith.index_cast %arg7 : i32 to index
  %26 = affine.max affine_map<()[s0, s1] -> (s1, s0)>()[%16, %25]
  %27 = affine.min affine_map<()[s0, s1] -> (s1 + 32, s0)>()[%26, %16]
  %28 = affine.min affine_map<()[s0, s1] -> (32, s0 - s1)>()[%24, %12]
  %29 = affine.min affine_map<()[s0, s1] -> (32, s0 - s1)>()[%27, %16]
  %30 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%28]
  %31 = affine.apply affine_map<()[s0] -> ((s0 + 15) floordiv 16)>()[%29]
  %subview = memref.subview %18[0, 0, 0, 0] [%31, %30, 16, 16] [1, 1, 1, 1] : memref<2x2x16x16xf32, #hivm.address_space<cc>> to memref<?x?x16x16xf32, strided<[512, 256, 16, 1]>, #hivm.address_space<cc>>
  %cast_2 = memref.cast %subview : memref<?x?x16x16xf32, strided<[512, 256, 16, 1]>, #hivm.address_space<cc>> to memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cc>>
  %subview_3 = memref.subview %reinterpret_cast[0, 0] [%28, %29] [1, 1] : memref<32x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%cast_2 : memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cc>>) outs(%subview_3 : memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
