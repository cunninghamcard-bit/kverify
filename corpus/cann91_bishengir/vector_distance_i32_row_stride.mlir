func.func @_tv_distance_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: memref<?xi64, #hivm.address_space<gm>> {tt.divisibility = 16 : i32}, %arg12: i32 {tt.divisibility = 16 : i32}, %arg13: i32, %arg14: i32, %arg15: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, false, true, false, true, false, true, false, true, false, false, false, false]> : vector<16xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.storage_aligned, mix_mode = "aiv", parallel_mode = "simd"} {
  %c4096_i64 = arith.constant 4096 : i64
  %c3072_i64 = arith.constant 3072 : i64
  %c2048_i64 = arith.constant 2048 : i64
  %c1024_i64 = arith.constant 1024 : i64
  %c0_i64 = arith.constant 0 : i64
  %cst = arith.constant 0.000000e+00 : f32
  %c256 = arith.constant 256 : index
  %c256_i32 = arith.constant 256 : i32
  %c0_i32 = arith.constant 0 : i32
  %c8_i32 = arith.constant 8 : i32
  %cst_0 = arith.constant -5.000000e-01 : f32
  %cst_1 = arith.constant 5.000000e-01 : f32
  %c0 = arith.constant 0 : index
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg13, %arg14 : i32
  %1 = arith.muli %0, %arg15 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg15, %arg14 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg13 : i32
  %7 = arith.index_cast %arg12 : i32 to index
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
  scf.for %arg16 = %6 to %c8_i32 step %arg13  : i32 {
    %8 = arith.muli %arg16, %arg4 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = arith.muli %arg16, %arg6 : i32
    %11 = arith.index_cast %10 : i32 to index
    %12 = arith.muli %arg16, %arg8 : i32
    %13 = arith.index_cast %12 : i32 to index
    %14 = arith.muli %arg16, %arg10 : i32
    %15 = arith.index_cast %14 : i32 to index
    scf.for %arg17 = %c0_i32 to %arg12 step %c256_i32  : i32 {
      %16 = arith.index_cast %arg17 : i32 to index
      %17 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%9, %16]
      %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%17], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %18 = hivm.hir.pointer_cast(%c0_i64) : memref<256xf32, #hivm.address_space<ub>>
      %19 = affine.max affine_map<()[s0, s1] -> (s1, s0)>()[%16, %7]
      %20 = affine.min affine_map<()[s0, s1] -> (s1 + 256, s0)>()[%19, %16]
      %21 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%20, %16]
      %22 = arith.cmpi slt, %21, %c256 : index
      %subview = memref.subview %reinterpret_cast[0] [%21] [1] : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %subview_2 = memref.subview %18[0] [%21] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
      scf.if %22 {
        hivm.hir.pipe_barrier[<PIPE_V>]
        hivm.hir.vbrc ins(%cst : f32) outs(%18 : memref<256xf32, #hivm.address_space<ub>>)
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      } {hivm.unlikely_condition}
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
      hivm.hir.load ins(%subview : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%subview_2 : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %cst : f32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
      %23 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%11, %16]
      %reinterpret_cast_3 = memref.reinterpret_cast %arg5 to offset: [%23], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %24 = hivm.hir.pointer_cast(%c1024_i64) : memref<256xf32, #hivm.address_space<ub>>
      %subview_4 = memref.subview %reinterpret_cast_3[0] [%21] [1] : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %subview_5 = memref.subview %24[0] [%21] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
      scf.if %22 {
        hivm.hir.vbrc ins(%cst : f32) outs(%24 : memref<256xf32, #hivm.address_space<ub>>)
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      } {hivm.unlikely_condition}
      hivm.hir.load ins(%subview_4 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%subview_5 : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %cst : f32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      %25 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vsub ins(%18, %24 : memref<256xf32, #hivm.address_space<ub>>, memref<256xf32, #hivm.address_space<ub>>) outs(%25 : memref<256xf32, #hivm.address_space<ub>>)
      %26 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vabs ins(%25 : memref<256xf32, #hivm.address_space<ub>>) outs(%26 : memref<256xf32, #hivm.address_space<ub>>)
      %27 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vmul ins(%26, %cst_1 : memref<256xf32, #hivm.address_space<ub>>, f32) outs(%27 : memref<256xf32, #hivm.address_space<ub>>)
      %28 = hivm.hir.pointer_cast(%c0_i64) : memref<256xi1, #hivm.address_space<ub>>
      hivm.hir.vcmp ins(%18, %24 : memref<256xf32, #hivm.address_space<ub>>, memref<256xf32, #hivm.address_space<ub>>) outs(%28 : memref<256xi1, #hivm.address_space<ub>>) compare_mode = <gt>
      %29 = hivm.hir.pointer_cast(%c3072_i64) : memref<256xf32, #hivm.address_space<ub>>
      %30 = hivm.hir.pointer_cast(%c4096_i64) : memref<24xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsel ins(%28, %cst_1, %cst_0 : memref<256xi1, #hivm.address_space<ub>>, f32, f32) outs(%29 : memref<256xf32, #hivm.address_space<ub>>) temp_buffer(%30 : memref<24xf32, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
      %31 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%15, %16]
      %reinterpret_cast_6 = memref.reinterpret_cast %arg9 to offset: [%31], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %subview_7 = memref.subview %29[0] [%21] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
      %subview_8 = memref.subview %reinterpret_cast_6[0] [%21] [1] : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      hivm.hir.store ins(%subview_7 : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) outs(%subview_8 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
      %32 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%13, %16]
      %reinterpret_cast_9 = memref.reinterpret_cast %arg7 to offset: [%32], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %subview_10 = memref.subview %27[0] [%21] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
      %subview_11 = memref.subview %reinterpret_cast_9[0] [%21] [1] : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      hivm.hir.store ins(%subview_10 : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) outs(%subview_11 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
    }
  }
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}

