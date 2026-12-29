func.func @_suffix_clear_observed_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 2 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, false, false, false, false]> : vector<10xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.storage_aligned, mix_mode = "aiv", parallel_mode = "simd"} {
  %c544_i64 = arith.constant 544 : i64
  %c288_i64 = arith.constant 288 : i64
  %c32_i64 = arith.constant 32 : i64
  %c0_i64 = arith.constant 0 : i64
  %c64_i32 = arith.constant 64 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %c-1_i32 = arith.constant -1 : i32
  %c0_i32 = arith.constant 0 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg7, %arg8 : i32
  %1 = arith.muli %0, %arg9 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg9, %arg8 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg7 : i32
  %7 = hivm.hir.pointer_cast(%c0_i64) : memref<1xi32, #hivm.address_space<ub>>
  memref.store %c-1_i32, %7[%c0] : memref<1xi32, #hivm.address_space<ub>>
  %8 = arith.muli %6, %c64_i32 : i32
  %9 = arith.index_cast %8 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%9], sizes: [64], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<64xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %10 = hivm.hir.pointer_cast(%c32_i64) : memref<64xi32, #hivm.address_space<ub>>
  %11 = arith.index_cast %arg6 : i32 to index
  %12 = affine.max affine_map<()[s0, s1] -> (s1, s0)>()[%9, %11]
  %13 = affine.min affine_map<()[s0, s1] -> (s1 + 64, s0)>()[%12, %9]
  %14 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%13, %9]
  %15 = arith.cmpi slt, %14, %c64 : index
  %subview = memref.subview %reinterpret_cast[0] [%14] [1] : memref<64xi32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %subview_0 = memref.subview %10[0] [%14] [1] : memref<64xi32, #hivm.address_space<ub>> to memref<?xi32, strided<[1]>, #hivm.address_space<ub>>
  scf.if %15 {
    hivm.hir.vbrc ins(%c0_i32 : i32) outs(%10 : memref<64xi32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  } {hivm.unlikely_condition}
  hivm.hir.load ins(%subview : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%subview_0 : memref<?xi32, strided<[1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %c0_i32 : i32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_S>, <EVENT_ID1>]
  %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [%9], sizes: [64], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<64xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %16 = hivm.hir.pointer_cast(%c288_i64) : memref<64xi32, #hivm.address_space<ub>>
  %subview_2 = memref.subview %reinterpret_cast_1[0] [%14] [1] : memref<64xi32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %subview_3 = memref.subview %16[0] [%14] [1] : memref<64xi32, #hivm.address_space<ub>> to memref<?xi32, strided<[1]>, #hivm.address_space<ub>>
  scf.if %15 {
    hivm.hir.vbrc ins(%c0_i32 : i32) outs(%16 : memref<64xi32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  } {hivm.unlikely_condition}
  hivm.hir.load ins(%subview_2 : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%subview_3 : memref<?xi32, strided<[1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %c0_i32 : i32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_S>, <EVENT_ID0>]
  %17 = hivm.hir.pointer_cast(%c544_i64) : memref<64xi32, #hivm.address_space<ub>>
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_S>, <EVENT_ID1>]
  scf.for %arg10 = %c0 to %c64 step %c1 {
    %19 = memref.load %10[%arg10] : memref<64xi32, #hivm.address_space<ub>>
    %20 = arith.index_cast %19 : i32 to index
    %reinterpret_cast_4 = memref.reinterpret_cast %arg5 to offset: [%20], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %21 = memref.load %reinterpret_cast_4[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    memref.store %21, %17[%arg10] : memref<64xi32, #hivm.address_space<ub>>
  } {ExtractedLoadOrStore}
  hivm.hir.set_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
  %18 = affine.min affine_map<()[s0, s1] -> (64, s0 - s1)>()[%13, %9]
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_S>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
  scf.for %arg10 = %c0 to %18 step %c1 {
    %19 = memref.load %10[%arg10] : memref<64xi32, #hivm.address_space<ub>>
    %20 = arith.index_cast %19 : i32 to index
    %21 = memref.load %16[%arg10] : memref<64xi32, #hivm.address_space<ub>>
    %22 = arith.cmpi sgt, %21, %c0_i32 : i32
    %23 = memref.load %17[%arg10] : memref<64xi32, #hivm.address_space<ub>>
    %24 = arith.cmpi sge, %23, %c0_i32 : i32
    %25 = arith.andi %22, %24 : i1
    scf.if %25 {
      %reinterpret_cast_4 = memref.reinterpret_cast %arg5 to offset: [%20], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      hivm.hir.pipe_barrier[<PIPE_MTE3>]
      hivm.hir.store ins(%7 : memref<1xi32, #hivm.address_space<ub>>) outs(%reinterpret_cast_4 : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    }
  } {ExtractedLoadOrStore}
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
