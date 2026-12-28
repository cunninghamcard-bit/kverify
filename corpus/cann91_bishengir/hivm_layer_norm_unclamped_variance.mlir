func.func @_layer_norm_forward_row(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg10: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, false, true, false, true, true, true, true, false, false, false, false]> : vector<15xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.storage_aligned, mix_mode = "aiv", parallel_mode = "simd"} {
  %c5216_i64 = arith.constant 5216 : i64
  %c5184_i64 = arith.constant 5184 : i64
  %c4672_i64 = arith.constant 4672 : i64
  %c4640_i64 = arith.constant 4640 : i64
  %c3616_i64 = arith.constant 3616 : i64
  %c3104_i64 = arith.constant 3104 : i64
  %c3072_i64 = arith.constant 3072 : i64
  %c2048_i64 = arith.constant 2048 : i64
  %c1024_i64 = arith.constant 1024 : i64
  %c0_i64 = arith.constant 0 : i64
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant 1.000000e+00 : f32
  %cst_1 = arith.constant 3.906250e-03 : f32
  %c0 = arith.constant 0 : index
  %cst_2 = arith.constant 9.99999974E-6 : f32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg12, %arg13 : i32
  %1 = arith.muli %0, %arg14 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg14, %arg13 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg12 : i32
  %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [0], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1]>, #hivm.address_space<gm>>
  %7 = hivm.hir.pointer_cast(%c0_i64) : memref<256xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%reinterpret_cast : memref<256xf32, strided<[1]>, #hivm.address_space<gm>>) outs(%7 : memref<256xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  %reinterpret_cast_3 = memref.reinterpret_cast %arg8 to offset: [0], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1]>, #hivm.address_space<gm>>
  %8 = hivm.hir.pointer_cast(%c1024_i64) : memref<256xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%reinterpret_cast_3 : memref<256xf32, strided<[1]>, #hivm.address_space<gm>>) outs(%8 : memref<256xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  scf.for %arg15 = %6 to %arg11 step %arg12  : i32 {
    %9 = arith.muli %arg15, %arg6 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.muli %arg15, %arg4 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.index_cast %arg15 : i32 to index
    %reinterpret_cast_4 = memref.reinterpret_cast %arg5 to offset: [%10], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %14 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.load ins(%reinterpret_cast_4 : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%14 : memref<256xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    %15 = hivm.hir.pointer_cast(%c3072_i64) : memref<1xf32, #hivm.address_space<ub>>
    %16 = hivm.hir.pointer_cast(%c3104_i64) : memref<128xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.vreduce <sum> ins(%14 : memref<256xf32, #hivm.address_space<ub>>) outs(%15 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%16 : memref<128xf32, #hivm.address_space<ub>>) reduce_dims = [0]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    %17 = memref.load %15[%c0] : memref<1xf32, #hivm.address_space<ub>>
    %18 = arith.mulf %17, %cst_1 : f32
    %19 = hivm.hir.pointer_cast(%c3616_i64) : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.vmul ins(%14, %14 : memref<256xf32, #hivm.address_space<ub>>, memref<256xf32, #hivm.address_space<ub>>) outs(%19 : memref<256xf32, #hivm.address_space<ub>>)
    %20 = hivm.hir.pointer_cast(%c4640_i64) : memref<1xf32, #hivm.address_space<ub>>
    %21 = hivm.hir.pointer_cast(%c4672_i64) : memref<128xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vreduce <sum> ins(%19 : memref<256xf32, #hivm.address_space<ub>>) outs(%20 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%21 : memref<128xf32, #hivm.address_space<ub>>) reduce_dims = [0]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    %22 = memref.load %20[%c0] : memref<1xf32, #hivm.address_space<ub>>
    %23 = arith.mulf %22, %cst_1 : f32
    %24 = hivm.hir.pointer_cast(%c5184_i64) : memref<1xf32, #hivm.address_space<ub>>
    memref.store %18, %24[%c0] : memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.set_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
    %25 = arith.mulf %18, %18 : f32
    %26 = arith.subf %23, %25 : f32
    %27 = arith.addf %26, %cst_2 : f32
    %28 = math.sqrt %27 : f32
    %29 = arith.divf %cst_0, %28 : f32
    %reinterpret_cast_5 = memref.reinterpret_cast %arg9 to offset: [%13], sizes: [1], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%24 : memref<1xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_5 : memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    %30 = hivm.hir.pointer_cast(%c5216_i64) : memref<1xf32, #hivm.address_space<ub>>
    memref.store %29, %30[%c0] : memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.set_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
    %reinterpret_cast_6 = memref.reinterpret_cast %arg10 to offset: [%13], sizes: [1], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%30 : memref<1xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_6 : memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    %31 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
    %32 = arith.subf %cst, %18 : f32
    hivm.hir.vadd ins(%14, %32 : memref<256xf32, #hivm.address_space<ub>>, f32) outs(%31 : memref<256xf32, #hivm.address_space<ub>>)
    %33 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vmul ins(%31, %29 : memref<256xf32, #hivm.address_space<ub>>, f32) outs(%33 : memref<256xf32, #hivm.address_space<ub>>)
    %34 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vmul ins(%33, %7 : memref<256xf32, #hivm.address_space<ub>>, memref<256xf32, #hivm.address_space<ub>>) outs(%34 : memref<256xf32, #hivm.address_space<ub>>)
    %35 = hivm.hir.pointer_cast(%c2048_i64) : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vadd ins(%34, %8 : memref<256xf32, #hivm.address_space<ub>>, memref<256xf32, #hivm.address_space<ub>>) outs(%35 : memref<256xf32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    %reinterpret_cast_7 = memref.reinterpret_cast %arg3 to offset: [%12], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%35 : memref<256xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_7 : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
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
loc("/tmp/liger_main_scan/src/liger_kernel/ops/backends/_ascend/ops/layer_norm.py":25:0): warning: Overwriting the target by the pass option...
