func.func @embedding_forward_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, false, false, false, false]> : vector<10xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.storage_aligned, mix_mode = "aiv", parallel_mode = "simd"} {
  %c64_i64 = arith.constant 64 : i64
  %c0_i64 = arith.constant 0 : i64
  %c0_i32 = arith.constant 0 : i32
  %c15_i32 = arith.constant 15 : i32
  %c128_i32 = arith.constant 128 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c16_i32 = arith.constant 16 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg7, %arg8 : i32
  %1 = arith.muli %0, %arg9 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg9, %arg8 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg7 : i32
  %7 = arith.addi %arg6, %c15_i32 : i32
  %8 = arith.divsi %7, %c16_i32 : i32
  %9 = arith.index_cast %arg6 : i32 to index
  hivm.hir.set_flag[<PIPE_S>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  scf.for %arg10 = %6 to %8 step %arg7  : i32 {
    %10 = arith.muli %arg10, %c16_i32 : i32
    %11 = arith.index_cast %10 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%11], sizes: [16], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<16xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %12 = hivm.hir.pointer_cast(%c0_i64) : memref<16xi32, #hivm.address_space<ub>>
    %13 = affine.max affine_map<()[s0, s1] -> (s1, s0)>()[%11, %9]
    %14 = affine.min affine_map<()[s0, s1] -> (s1 + 16, s0)>()[%13, %11]
    %15 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%14, %11]
    %16 = arith.cmpi slt, %15, %c16 : index
    %subview = memref.subview %reinterpret_cast[0] [%15] [1] : memref<16xi32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %subview_0 = memref.subview %12[0] [%15] [1] : memref<16xi32, #hivm.address_space<ub>> to memref<?xi32, strided<[1]>, #hivm.address_space<ub>>
    scf.if %16 {
      hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vbrc ins(%c0_i32 : i32) outs(%12 : memref<16xi32, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
    } {hivm.unlikely_condition}
    hivm.hir.wait_flag[<PIPE_S>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.load ins(%subview : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%subview_0 : memref<?xi32, strided<[1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %c0_i32 : i32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_S>, <EVENT_ID0>]
    %17 = affine.min affine_map<()[s0, s1] -> (16, s0 - s1)>()[%14, %11]
    %18 = hivm.hir.pointer_cast(%c64_i64) : memref<16x128xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_S>, <EVENT_ID0>]
    scf.for %arg11 = %c0 to %17 step %c1 {
      %20 = memref.load %12[%arg11] : memref<16xi32, #hivm.address_space<ub>>
      %21 = arith.muli %20, %c128_i32 : i32
      %22 = arith.index_cast %21 : i32 to index
      %reinterpret_cast_5 = memref.reinterpret_cast %arg3 to offset: [%22], sizes: [1, 128], strides: [128, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<1x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %subview_6 = memref.subview %18[%arg11, 0] [1, 128] [1, 1] : memref<16x128xf32, #hivm.address_space<ub>> to memref<1x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<ub>>
      %collapse_shape_7 = memref.collapse_shape %reinterpret_cast_5 [[0, 1]] : memref<1x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> into memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %collapse_shape_8 = memref.collapse_shape %subview_6 [[0, 1]] : memref<1x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<ub>> into memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
      hivm.hir.load ins(%collapse_shape_7 : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%collapse_shape_8 : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>) left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.set_flag[<PIPE_S>, <PIPE_MTE2>, <EVENT_ID0>]
    %subview_1 = memref.subview %18[0, 0] [%17, 128] [1, 1] : memref<16x128xf32, #hivm.address_space<ub>> to memref<?x128xf32, strided<[128, 1]>, #hivm.address_space<ub>>
    %19 = affine.apply affine_map<()[s0] -> (s0 * 128)>()[%11]
    %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%19], sizes: [16, 128], strides: [128, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
    %subview_3 = memref.subview %reinterpret_cast_2[0, 0] [%17, 128] [1, 1] : memref<16x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
    %collapse_shape = memref.collapse_shape %subview_1 [[0, 1]] : memref<?x128xf32, strided<[128, 1]>, #hivm.address_space<ub>> into memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
    %collapse_shape_4 = memref.collapse_shape %subview_3 [[0, 1]] : memref<?x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> into memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%collapse_shape : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) outs(%collapse_shape_4 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  }
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_S>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}

