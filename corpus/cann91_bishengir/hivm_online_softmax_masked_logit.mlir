func.func @_softmax_multi_block_forward_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, false, true, false, false, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.storage_aligned, mix_mode = "aiv", parallel_mode = "simd"} {
  %c3200_i64 = arith.constant 3200 : i64
  %c2176_i64 = arith.constant 2176 : i64
  %c1664_i64 = arith.constant 1664 : i64
  %c1632_i64 = arith.constant 1632 : i64
  %c1600_i64 = arith.constant 1600 : i64
  %c1568_i64 = arith.constant 1568 : i64
  %c1536_i64 = arith.constant 1536 : i64
  %c1504_i64 = arith.constant 1504 : i64
  %c1472_i64 = arith.constant 1472 : i64
  %c1440_i64 = arith.constant 1440 : i64
  %c1408_i64 = arith.constant 1408 : i64
  %c1376_i64 = arith.constant 1376 : i64
  %c1344_i64 = arith.constant 1344 : i64
  %c1312_i64 = arith.constant 1312 : i64
  %c1056_i64 = arith.constant 1056 : i64
  %c1024_i64 = arith.constant 1024 : i64
  %c0_i64 = arith.constant 0 : i64
  %c256 = arith.constant 256 : index
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0xFF800000 : f32
  %cst_0 = arith.constant 0.000000e+00 : f32
  %c0_i32 = arith.constant 0 : i32
  %c512_i32 = arith.constant 512 : i32
  %c256_i32 = arith.constant 256 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg8, %arg9 : i32
  %1 = arith.muli %0, %arg10 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg10, %arg9 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg8 : i32
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  scf.for %arg11 = %6 to %arg7 step %arg8  : i32 {
    %7 = arith.muli %arg11, %arg6 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9:2 = scf.for %arg12 = %c0_i32 to %c512_i32 step %c256_i32 iter_args(%arg13 = %cst_0, %arg14 = %cst) -> (f32, f32)  : i32 {
      %12 = arith.index_cast %arg12 : i32 to index
      %13 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%8, %12]
      %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%13], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %14 = hivm.hir.pointer_cast(%c0_i64) : memref<256xf32, #hivm.address_space<ub>>
      %15 = affine.max affine_map<()[s0] -> (512, s0)>()[%12]
      %16 = affine.min affine_map<()[s0, s1] -> (s1 + 256, s0)>()[%15, %12]
      %17 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%16, %12]
      %18 = arith.cmpi slt, %17, %c256 : index
      %subview = memref.subview %reinterpret_cast[0] [%17] [1] : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %subview_1 = memref.subview %14[0] [%17] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
      scf.if %18 {
        hivm.hir.vbrc ins(%cst : f32) outs(%14 : memref<256xf32, #hivm.address_space<ub>>)
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      } {hivm.unlikely_condition}
      hivm.hir.load ins(%subview : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%subview_1 : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %cst : f32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      %19 = hivm.hir.pointer_cast(%c1024_i64) : memref<1xf32, #hivm.address_space<ub>>
      %20 = hivm.hir.pointer_cast(%c1056_i64) : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vreduce <max> ins(%14 : memref<256xf32, #hivm.address_space<ub>>) outs(%19 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%20 : memref<64xf32, #hivm.address_space<ub>>) reduce_dims = [0]
      hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      %21 = memref.load %19[%c0] : memref<1xf32, #hivm.address_space<ub>>
      %22 = hivm.hir.pointer_cast(%c1312_i64) : memref<1xf32, #hivm.address_space<ub>>
      memref.store %arg14, %22[%c0] : memref<1xf32, #hivm.address_space<ub>>
      hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID1>]
      %23 = hivm.hir.pointer_cast(%c1344_i64) : memref<1xf32, #hivm.address_space<ub>>
      memref.store %21, %23[%c0] : memref<1xf32, #hivm.address_space<ub>>
      hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      %24 = hivm.hir.pointer_cast(%c1376_i64) : memref<1xi1, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID1>]
      hivm.hir.vcmp ins(%22, %22 : memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%24 : memref<1xi1, #hivm.address_space<ub>>)
      %25 = hivm.hir.pointer_cast(%c1376_i64) : memref<1xi1, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vnot ins(%24 : memref<1xi1, #hivm.address_space<ub>>) outs(%25 : memref<1xi1, #hivm.address_space<ub>>)
      %26 = hivm.hir.pointer_cast(%c1408_i64) : memref<1xi1, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vcmp ins(%23, %23 : memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%26 : memref<1xi1, #hivm.address_space<ub>>)
      %27 = hivm.hir.pointer_cast(%c1408_i64) : memref<1xi1, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vnot ins(%26 : memref<1xi1, #hivm.address_space<ub>>) outs(%27 : memref<1xi1, #hivm.address_space<ub>>)
      %28 = hivm.hir.pointer_cast(%c1440_i64) : memref<1xf32, #hivm.address_space<ub>>
      %29 = arith.maxnumf %arg14, %21 : f32
      memref.store %29, %28[%c0] : memref<1xf32, #hivm.address_space<ub>>
      hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      %30 = hivm.hir.pointer_cast(%c1472_i64) : memref<1xf32, #hivm.address_space<ub>>
      %31 = hivm.hir.pointer_cast(%c1504_i64) : memref<8xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vsel ins(%25, %23, %28 : memref<1xi1, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%30 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%31 : memref<8xf32, #hivm.address_space<ub>>)
      %32 = hivm.hir.pointer_cast(%c1536_i64) : memref<1xf32, #hivm.address_space<ub>>
      %33 = hivm.hir.pointer_cast(%c1568_i64) : memref<8xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vsel ins(%27, %22, %30 : memref<1xi1, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%32 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%33 : memref<8xf32, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      %34 = memref.load %32[%c0] : memref<1xf32, #hivm.address_space<ub>>
      %35 = arith.subf %arg14, %34 : f32
      %36 = hivm.hir.pointer_cast(%c1600_i64) : memref<1xf32, #hivm.address_space<ub>>
      memref.store %35, %36[%c0] : memref<1xf32, #hivm.address_space<ub>>
      hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      %37 = hivm.hir.pointer_cast(%c1600_i64) : memref<1xf32, #hivm.address_space<ub>>
      hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vexp ins(%36 : memref<1xf32, #hivm.address_space<ub>>) outs(%37 : memref<1xf32, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      %38 = memref.load %37[%c0] : memref<1xf32, #hivm.address_space<ub>>
      %39 = arith.mulf %arg13, %38 : f32
      %40 = hivm.hir.pointer_cast(%c0_i64) : memref<256xf32, #hivm.address_space<ub>>
      %41 = arith.subf %cst_0, %34 : f32
      hivm.hir.vadd ins(%14, %41 : memref<256xf32, #hivm.address_space<ub>>, f32) outs(%40 : memref<256xf32, #hivm.address_space<ub>>)
      %42 = hivm.hir.pointer_cast(%c0_i64) : memref<256xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%40 : memref<256xf32, #hivm.address_space<ub>>) outs(%42 : memref<256xf32, #hivm.address_space<ub>>)
      %43 = hivm.hir.pointer_cast(%c1632_i64) : memref<1xf32, #hivm.address_space<ub>>
      %44 = hivm.hir.pointer_cast(%c1664_i64) : memref<128xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vreduce <sum> ins(%42 : memref<256xf32, #hivm.address_space<ub>>) outs(%43 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%44 : memref<128xf32, #hivm.address_space<ub>>) reduce_dims = [0]
      hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
      %45 = memref.load %43[%c0] : memref<1xf32, #hivm.address_space<ub>>
      %46 = arith.addf %39, %45 : f32
      scf.yield %46, %34 : f32, f32
    }
    %10 = arith.muli %arg11, %arg4 : i32
    %11 = arith.index_cast %10 : i32 to index
    scf.for %arg12 = %c0_i32 to %c512_i32 step %c256_i32  : i32 {
      %12 = arith.index_cast %arg12 : i32 to index
      %13 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%8, %12]
      %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%13], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %14 = hivm.hir.pointer_cast(%c2176_i64) : memref<256xf32, #hivm.address_space<ub>>
      %15 = affine.max affine_map<()[s0] -> (512, s0)>()[%12]
      %16 = affine.min affine_map<()[s0, s1] -> (s1 + 256, s0)>()[%15, %12]
      %17 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%16, %12]
      %18 = arith.cmpi slt, %17, %c256 : index
      %subview = memref.subview %reinterpret_cast[0] [%17] [1] : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %subview_1 = memref.subview %14[0] [%17] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
      scf.if %18 {
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.vbrc ins(%cst : f32) outs(%14 : memref<256xf32, #hivm.address_space<ub>>)
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
      } {hivm.unlikely_condition}
      hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.load ins(%subview : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%subview_1 : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %cst : f32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      %19 = hivm.hir.pointer_cast(%c2176_i64) : memref<256xf32, #hivm.address_space<ub>>
      %20 = arith.subf %cst_0, %9#1 : f32
      hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
      hivm.hir.vadd ins(%14, %20 : memref<256xf32, #hivm.address_space<ub>>, f32) outs(%19 : memref<256xf32, #hivm.address_space<ub>>)
      %21 = hivm.hir.pointer_cast(%c2176_i64) : memref<256xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vexp ins(%19 : memref<256xf32, #hivm.address_space<ub>>) outs(%21 : memref<256xf32, #hivm.address_space<ub>>)
      %22 = hivm.hir.pointer_cast(%c2176_i64) : memref<256xf32, #hivm.address_space<ub>>
      %23 = hivm.hir.pointer_cast(%c3200_i64) : memref<8xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      hivm.hir.vdiv ins(%21, %9#0 : memref<256xf32, #hivm.address_space<ub>>, f32) outs(%22 : memref<256xf32, #hivm.address_space<ub>>) temp_buffer(%23 : memref<8xf32, #hivm.address_space<ub>>)
      hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      %24 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%11, %12]
      %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [%24], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %subview_3 = memref.subview %22[0] [%17] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
      %subview_4 = memref.subview %reinterpret_cast_2[0] [%17] [1] : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
      hivm.hir.store ins(%subview_3 : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) outs(%subview_4 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    }
  }
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}

bisheng: warning: the flag '--cce-aicore-input-parameter-size=1536' has been deprecated and will be ignored [-Wunused-command-line-argument]
warning: overriding the module target triple with aarch64-unknown-linux-gnu [-Woverride-module]
1 warning generated.
warning: overriding the module target triple with aarch64-unknown-linux-gnu [-Woverride-module]
1 warning generated.
loc("/tmp/liger_main_scan/sm_shim.py":66:0): warning: Overwriting the target by the pass option...
