func.func @merge_16x16_to_32x32_inverse_kernel_mix_aic(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, false, false, false, false]> : vector<12xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c0_i64 = arith.constant 0 : i64
  %c0_i64_0 = arith.constant 0 : i64
  %c3072_i64 = arith.constant 3072 : i64
  %c2048_i64 = arith.constant 2048 : i64
  %c1024_i64 = arith.constant 1024 : i64
  %c0_i64_1 = arith.constant 0 : i64
  %cst = arith.constant 0.000000e+00 : f32
  %c16_i32 = arith.constant 16 : i32
  %c32_i32 = arith.constant 32 : i32
  %c2_i32 = arith.constant 2 : i32
  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %c16 = arith.constant 16 : index
  %c-16_i32 = arith.constant -16 : i32
  %true = arith.constant true
  %c1024 = arith.constant 1024 : index
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg9, %arg10 : i32
  %1 = arith.muli %0, %arg11 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg11, %arg10 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg9 : i32
  %7 = arith.muli %6, %c2_i32 : i32
  %8 = arith.index_cast %7 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%8], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %9 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %10 = affine.apply affine_map<()[s0] -> (s0 + 1)>()[%8]
  %reinterpret_cast_2 = memref.reinterpret_cast %arg7 to offset: [%10], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %11 = memref.load %reinterpret_cast_2[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %12 = arith.index_cast %9 : i32 to index
  %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%12], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %13 = memref.load %reinterpret_cast_3[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %14 = affine.apply affine_map<()[s0] -> (s0 + 1)>()[%12]
  %reinterpret_cast_4 = memref.reinterpret_cast %arg6 to offset: [%14], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %15 = memref.load %reinterpret_cast_4[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %16 = arith.subi %15, %13 : i32
  %17 = arith.muli %13, %c32_i32 : i32
  %18 = arith.index_cast %17 : i32 to index
  %19 = arith.muli %13, %c16_i32 : i32
  %20 = arith.index_cast %19 : i32 to index
  %21 = arith.muli %11, %c32_i32 : i32
  %22 = arith.addi %21, %c16_i32 : i32
  %23 = arith.maxsi %22, %c0_i32 : i32
  %24 = arith.index_cast %23 : i32 to index
  %25 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 32)>()[%18, %24]
  %26 = arith.index_cast %16 : i32 to index
  %reinterpret_cast_5 = memref.reinterpret_cast %arg3 to offset: [%25], sizes: [16, 16], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %27 = arith.maxsi %21, %c0_i32 : i32
  %28 = arith.index_cast %27 : i32 to index
  %29 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 16)>()[%20, %28]
  %reinterpret_cast_6 = memref.reinterpret_cast %arg4 to offset: [%29], sizes: [16, 16], strides: [16, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %30 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 16)>()[%20, %24]
  %reinterpret_cast_7 = memref.reinterpret_cast %arg4 to offset: [%30], sizes: [16, 16], strides: [16, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %31 = hivm.hir.pointer_cast(%c0_i64_1) : memref<2x1x16x8xf32, #hivm.address_space<cbuf>>
  %cast = memref.cast %31 : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
  %32 = affine.max affine_map<()[s0, s1] -> (0, s0 - s1)>()[%26, %24]
  %33 = affine.min affine_map<()[s0] -> (16, s0)>()[%32]
  %34 = arith.subi %c-16_i32, %21 : i32
  %35 = arith.maxsi %34, %c0_i32 : i32
  %36 = arith.index_cast %35 : i32 to index
  %37 = affine.min affine_map<()[s0, s1] -> (16, s1, s0)>()[%36, %32]
  %38 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%33, %37]
  %39 = arith.cmpi slt, %38, %c16 : index
  %subview = memref.subview %reinterpret_cast_5[0, 0] [%38, 16] [1, 1] : memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %40 = affine.apply affine_map<()[s0, s1] -> ((s0 - s1 + 15) floordiv 16)>()[%33, %37]
  %41 = affine.apply affine_map<()[s0] -> (s0 floordiv 16)>()[%37]
  %42 = affine.apply affine_map<()[s0] -> (s0 mod 16)>()[%37]
  %subview_8 = memref.subview %31[0, %41, %42, 0] [2, %40, 16, 8] [1, 1, 1, 1] : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> to memref<2x?x16x8xf32, strided<[128, 128, 8, 1], offset: ?>, #hivm.address_space<cbuf>>
  %cast_9 = memref.cast %subview_8 : memref<2x?x16x8xf32, strided<[128, 128, 8, 1], offset: ?>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
  scf.if %39 {
    %collapse_shape = memref.collapse_shape %31 [[0, 1, 2, 3]] : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> into memref<256xf32, #hivm.address_space<cbuf>>
    hivm.hir.vbrc ins(%cst : f32) outs(%collapse_shape : memref<256xf32, #hivm.address_space<cbuf>>)
    hivm.hir.pipe_barrier[<PIPE_MTE2>]
  } {hivm.unlikely_condition}
  hivm.hir.nd2nz {dst_continuous} ins(%subview : memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_9 : memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
  %43 = hivm.hir.pointer_cast(%c1024_i64) : memref<2x1x16x8xf32, #hivm.address_space<cbuf>>
  %cast_10 = memref.cast %43 : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
  %44 = affine.max affine_map<()[s0, s1] -> (0, s0 - s1)>()[%26, %28]
  %45 = affine.min affine_map<()[s0] -> (16, s0)>()[%44]
  %46 = arith.subi %c0_i32, %21 : i32
  %47 = arith.maxsi %46, %c0_i32 : i32
  %48 = arith.index_cast %47 : i32 to index
  %49 = affine.min affine_map<()[s0, s1] -> (16, s1, s0)>()[%48, %44]
  %50 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%45, %49]
  %51 = arith.cmpi slt, %50, %c16 : index
  %subview_11 = memref.subview %reinterpret_cast_6[0, 0] [%50, 16] [1, 1] : memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %52 = affine.apply affine_map<()[s0, s1] -> ((s0 - s1 + 15) floordiv 16)>()[%45, %49]
  %53 = affine.apply affine_map<()[s0] -> (s0 floordiv 16)>()[%49]
  %54 = affine.apply affine_map<()[s0] -> (s0 mod 16)>()[%49]
  %subview_12 = memref.subview %43[0, %53, %54, 0] [2, %52, 16, 8] [1, 1, 1, 1] : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> to memref<2x?x16x8xf32, strided<[128, 128, 8, 1], offset: ?>, #hivm.address_space<cbuf>>
  %cast_13 = memref.cast %subview_12 : memref<2x?x16x8xf32, strided<[128, 128, 8, 1], offset: ?>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
  scf.if %51 {
    %collapse_shape = memref.collapse_shape %43 [[0, 1, 2, 3]] : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> into memref<256xf32, #hivm.address_space<cbuf>>
    hivm.hir.vbrc ins(%cst : f32) outs(%collapse_shape : memref<256xf32, #hivm.address_space<cbuf>>)
    hivm.hir.pipe_barrier[<PIPE_MTE2>]
  } {hivm.unlikely_condition}
  hivm.hir.nd2nz {dst_continuous} ins(%subview_11 : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_13 : memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
  %55 = hivm.hir.pointer_cast(%c2048_i64) : memref<2x1x16x8xf32, #hivm.address_space<cbuf>>
  %cast_14 = memref.cast %55 : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
  %subview_15 = memref.subview %reinterpret_cast_7[0, 0] [%38, 16] [1, 1] : memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %subview_16 = memref.subview %55[0, %41, %42, 0] [2, %40, 16, 8] [1, 1, 1, 1] : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> to memref<2x?x16x8xf32, strided<[128, 128, 8, 1], offset: ?>, #hivm.address_space<cbuf>>
  %cast_17 = memref.cast %subview_16 : memref<2x?x16x8xf32, strided<[128, 128, 8, 1], offset: ?>, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>
  scf.if %39 {
    %collapse_shape = memref.collapse_shape %55 [[0, 1, 2, 3]] : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> into memref<256xf32, #hivm.address_space<cbuf>>
    hivm.hir.vbrc ins(%cst : f32) outs(%collapse_shape : memref<256xf32, #hivm.address_space<cbuf>>)
    hivm.hir.pipe_barrier[<PIPE_MTE2>]
  } {hivm.unlikely_condition}
  hivm.hir.nd2nz {dst_continuous} ins(%subview_15 : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_17 : memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>, #hivm.address_space<cbuf>>) init_out_buffer = false
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
  %56 = hivm.hir.pointer_cast(%c0_i64_1) : memref<1x1x16x16xf32, #hivm.address_space<cc>>
  %cast_18 = memref.cast %56 : memref<1x1x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
  %c-1_i64 = arith.constant -1 : i64
  hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_14, %cast, %true, %38, %c16, %c16 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_18 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c0_i64_0, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64 : i64, i64, i64, i64, i64, i64, i64)
  hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  %57 = memref_ext.alloc_workspace() from %arg2 offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<16x16xf32, #hivm.address_space<gm>>
  hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_18 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%57 : memref<16x16xf32, #hivm.address_space<gm>>)
  hivm.hir.set_flag[<PIPE_FIX>, <PIPE_MTE2>, <EVENT_ID0>]
  %58 = hivm.hir.pointer_cast(%c3072_i64) : memref<2x1x16x8xf32, #hivm.address_space<cbuf>>
  %cast_19 = memref.cast %58 : memref<2x1x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
  hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.nd2nz {dst_continuous} ins(%57 : memref<16x16xf32, #hivm.address_space<gm>>) outs(%cast_19 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
  %59 = hivm.hir.pointer_cast(%c1024_i64) : memref<1x1x16x16xf32, #hivm.address_space<cc>>
  %cast_20 = memref.cast %59 : memref<1x1x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
  %c-1_i64_21 = arith.constant -1 : i64
  hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_19, %cast_10, %true, %c16, %c16, %c16 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_20 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c0_i64, %c-1_i64_21, %c-1_i64_21, %c-1_i64_21, %c-1_i64_21, %c-1_i64_21, %c-1_i64_21 : i64, i64, i64, i64, i64, i64, i64)
  hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  %60 = memref_ext.alloc_workspace() from %arg2 offset = [%c1024] : from memref<?xi8, #hivm.address_space<gm>> to memref<16x16xf32, #hivm.address_space<gm>>
  hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_20 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%60 : memref<16x16xf32, #hivm.address_space<gm>>)
  annotation.mark %60 : memref<16x16xf32, #hivm.address_space<gm>>
  hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 0
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
