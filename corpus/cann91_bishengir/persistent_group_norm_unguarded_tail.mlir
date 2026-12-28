func.func @_group_norm_forward_single_task_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: i32, %arg10: i32, %arg11: f32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, false, false, false, false, false, false]> : vector<15xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.storage_aligned, mix_mode = "aiv", parallel_mode = "simd"} {
  %c2528_i64 = arith.constant 2528 : i64
  %c2272_i64 = arith.constant 2272 : i64
  %c2016_i64 = arith.constant 2016 : i64
  %c1984_i64 = arith.constant 1984 : i64
  %c1952_i64 = arith.constant 1952 : i64
  %c1920_i64 = arith.constant 1920 : i64
  %c1888_i64 = arith.constant 1888 : i64
  %c1824_i64 = arith.constant 1824 : i64
  %c1792_i64 = arith.constant 1792 : i64
  %c1760_i64 = arith.constant 1760 : i64
  %c1728_i64 = arith.constant 1728 : i64
  %c1696_i64 = arith.constant 1696 : i64
  %c1664_i64 = arith.constant 1664 : i64
  %c1376_i64 = arith.constant 1376 : i64
  %c1120_i64 = arith.constant 1120 : i64
  %c1632_i64 = arith.constant 1632 : i64
  %c864_i64 = arith.constant 864 : i64
  %c576_i64 = arith.constant 576 : i64
  %c320_i64 = arith.constant 320 : i64
  %c832_i64 = arith.constant 832 : i64
  %c64_i64 = arith.constant 64 : i64
  %c32_i64 = arith.constant 32 : i64
  %c0_i64 = arith.constant 0 : i64
  %cst = arith.constant 1.000000e+00 : f32
  %cst_0 = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %c2_i32 = arith.constant 2 : i32
  %c64_i32 = arith.constant 64 : i32
  %cst_1 = arith.constant 6.400000e+01 : f32
  %c0_i32 = arith.constant 0 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg12, %arg13 : i32
  %1 = arith.muli %0, %arg14 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg14, %arg13 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg12 : i32
  %7 = hivm.hir.pointer_cast(%c0_i64) : memref<1xf32, #hivm.address_space<ub>>
  memref.store %cst_0, %7[%c0] : memref<1xf32, #hivm.address_space<ub>>
  hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
  %8 = hivm.hir.pointer_cast(%c0_i64) : memref<1xi1, #hivm.address_space<ub>>
  hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.vcmp ins(%7, %7 : memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%8 : memref<1xi1, #hivm.address_space<ub>>)
  %9 = hivm.hir.pointer_cast(%c0_i64) : memref<1xi1, #hivm.address_space<ub>>
  hivm.hir.pipe_barrier[<PIPE_V>]
  hivm.hir.vnot ins(%8 : memref<1xi1, #hivm.address_space<ub>>) outs(%9 : memref<1xi1, #hivm.address_space<ub>>)
  %10 = hivm.hir.pointer_cast(%c32_i64) : memref<1xf32, #hivm.address_space<ub>>
  memref.store %arg11, %10[%c0] : memref<1xf32, #hivm.address_space<ub>>
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID1>]
  scf.for %arg15 = %c0_i32 to %arg10 step %arg12  : i32 {
    %11 = arith.addi %arg15, %6 : i32
    %12 = arith.remsi %11, %arg9 : i32
    %13 = arith.muli %11, %c64_i32 : i32
    %14 = arith.index_cast %13 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%14], sizes: [2, 32], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<2x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
    %15 = hivm.hir.pointer_cast(%c64_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %collapse_shape = memref.collapse_shape %reinterpret_cast [[0, 1]] : memref<2x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> into memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %collapse_shape_2 = memref.collapse_shape %15 [[0, 1]] : memref<2x32xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.load ins(%collapse_shape : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%collapse_shape_2 : memref<64xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    %16 = hivm.hir.pointer_cast(%c832_i64) : memref<1x1xf32, #hivm.address_space<ub>>
    %17 = hivm.hir.pointer_cast(%c320_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %subview = memref.subview %17[0, 0] [1, 32] [1, 1] : memref<2x32xf32, #hivm.address_space<ub>> to memref<1x32xf32, strided<[32, 1]>, #hivm.address_space<ub>>
    %18 = hivm.hir.pointer_cast(%c576_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.vreduce <sum> ins(%15 : memref<2x32xf32, #hivm.address_space<ub>>) outs(%subview : memref<1x32xf32, strided<[32, 1]>, #hivm.address_space<ub>>) temp_buffer(%18 : memref<64xf32, #hivm.address_space<ub>>) reduce_dims = [0]
    %collapse_shape_3 = memref.collapse_shape %subview [[0, 1]] : memref<1x32xf32, strided<[32, 1]>, #hivm.address_space<ub>> into memref<32xf32, strided<[1]>, #hivm.address_space<ub>>
    %collapse_shape_4 = memref.collapse_shape %16 [[0, 1]] : memref<1x1xf32, #hivm.address_space<ub>> into memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vreduce <sum> ins(%collapse_shape_3 : memref<32xf32, strided<[1]>, #hivm.address_space<ub>>) outs(%collapse_shape_4 : memref<1xf32, #hivm.address_space<ub>>) reduce_dims = [0]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    %19 = memref.load %16[%c0, %c0] : memref<1x1xf32, #hivm.address_space<ub>>
    %20 = hivm.hir.pointer_cast(%c864_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %collapse_shape_5 = memref.collapse_shape %20 [[0, 1]] : memref<2x32xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.vmul ins(%collapse_shape_2, %collapse_shape_2 : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%collapse_shape_5 : memref<64xf32, #hivm.address_space<ub>>)
    %21 = hivm.hir.pointer_cast(%c1632_i64) : memref<1x1xf32, #hivm.address_space<ub>>
    %22 = hivm.hir.pointer_cast(%c1120_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %subview_6 = memref.subview %22[0, 0] [1, 32] [1, 1] : memref<2x32xf32, #hivm.address_space<ub>> to memref<1x32xf32, strided<[32, 1]>, #hivm.address_space<ub>>
    %23 = hivm.hir.pointer_cast(%c1376_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vreduce <sum> ins(%20 : memref<2x32xf32, #hivm.address_space<ub>>) outs(%subview_6 : memref<1x32xf32, strided<[32, 1]>, #hivm.address_space<ub>>) temp_buffer(%23 : memref<64xf32, #hivm.address_space<ub>>) reduce_dims = [0]
    %collapse_shape_7 = memref.collapse_shape %subview_6 [[0, 1]] : memref<1x32xf32, strided<[32, 1]>, #hivm.address_space<ub>> into memref<32xf32, strided<[1]>, #hivm.address_space<ub>>
    %collapse_shape_8 = memref.collapse_shape %21 [[0, 1]] : memref<1x1xf32, #hivm.address_space<ub>> into memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vreduce <sum> ins(%collapse_shape_7 : memref<32xf32, strided<[1]>, #hivm.address_space<ub>>) outs(%collapse_shape_8 : memref<1xf32, #hivm.address_space<ub>>) reduce_dims = [0]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    %24 = memref.load %21[%c0, %c0] : memref<1x1xf32, #hivm.address_space<ub>>
    %25 = arith.divf %19, %cst_1 : f32
    %26 = arith.divf %24, %cst_1 : f32
    %27 = hivm.hir.pointer_cast(%c1664_i64) : memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID0>]
    memref.store %25, %27[%c0] : memref<1xf32, #hivm.address_space<ub>>
    %28 = arith.mulf %25, %25 : f32
    %29 = arith.subf %26, %28 : f32
    %30 = hivm.hir.pointer_cast(%c1696_i64) : memref<1xf32, #hivm.address_space<ub>>
    memref.store %29, %30[%c0] : memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
    %31 = hivm.hir.pointer_cast(%c1728_i64) : memref<1xi1, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.vcmp ins(%30, %30 : memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%31 : memref<1xi1, #hivm.address_space<ub>>)
    %32 = hivm.hir.pointer_cast(%c1728_i64) : memref<1xi1, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vnot ins(%31 : memref<1xi1, #hivm.address_space<ub>>) outs(%32 : memref<1xi1, #hivm.address_space<ub>>)
    %33 = hivm.hir.pointer_cast(%c1760_i64) : memref<1xf32, #hivm.address_space<ub>>
    %34 = arith.maxnumf %29, %cst_0 : f32
    memref.store %34, %33[%c0] : memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.set_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
    %35 = hivm.hir.pointer_cast(%c1792_i64) : memref<1xf32, #hivm.address_space<ub>>
    %36 = hivm.hir.pointer_cast(%c1824_i64) : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_S>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vsel ins(%32, %cst_0, %33 : memref<1xi1, #hivm.address_space<ub>>, f32, memref<1xf32, #hivm.address_space<ub>>) outs(%35 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%36 : memref<16xf32, #hivm.address_space<ub>>)
    %37 = hivm.hir.pointer_cast(%c1888_i64) : memref<1xf32, #hivm.address_space<ub>>
    %38 = hivm.hir.pointer_cast(%c1920_i64) : memref<8xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vsel ins(%9, %30, %35 : memref<1xi1, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%37 : memref<1xf32, #hivm.address_space<ub>>) temp_buffer(%38 : memref<8xf32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
    %39 = memref.load %37[%c0] : memref<1xf32, #hivm.address_space<ub>>
    %40 = memref.load %10[%c0] : memref<1xf32, #hivm.address_space<ub>>
    %41 = arith.addf %39, %40 : f32
    %42 = math.sqrt %41 : f32
    %43 = arith.divf %cst, %42 : f32
    %44 = arith.muli %12, %c2_i32 : i32
    %45 = arith.index_cast %44 : i32 to index
    %reinterpret_cast_9 = memref.reinterpret_cast %arg7 to offset: [%45], sizes: [2, 1], strides: [1, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<2x1xf32, strided<[1, 1], offset: ?>, #hivm.address_space<gm>>
    %46 = hivm.hir.pointer_cast(%c1952_i64) : memref<2x1xf32, #hivm.address_space<ub>>
    %collapse_shape_10 = memref.collapse_shape %reinterpret_cast_9 [[0, 1]] : memref<2x1xf32, strided<[1, 1], offset: ?>, #hivm.address_space<gm>> into memref<2xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %collapse_shape_11 = memref.collapse_shape %46 [[0, 1]] : memref<2x1xf32, #hivm.address_space<ub>> into memref<2xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%collapse_shape_10 : memref<2xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%collapse_shape_11 : memref<2xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID1>]
    %reinterpret_cast_12 = memref.reinterpret_cast %arg8 to offset: [%45], sizes: [2, 1], strides: [1, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<2x1xf32, strided<[1, 1], offset: ?>, #hivm.address_space<gm>>
    %47 = hivm.hir.pointer_cast(%c1984_i64) : memref<2x1xf32, #hivm.address_space<ub>>
    %collapse_shape_13 = memref.collapse_shape %reinterpret_cast_12 [[0, 1]] : memref<2x1xf32, strided<[1, 1], offset: ?>, #hivm.address_space<gm>> into memref<2xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %collapse_shape_14 = memref.collapse_shape %47 [[0, 1]] : memref<2x1xf32, #hivm.address_space<ub>> into memref<2xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%collapse_shape_13 : memref<2xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%collapse_shape_14 : memref<2xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    %48 = hivm.hir.pointer_cast(%c64_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %49 = arith.subf %cst_0, %25 : f32
    %collapse_shape_15 = memref.collapse_shape %48 [[0, 1]] : memref<2x32xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.vadd ins(%collapse_shape_2, %49 : memref<64xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_15 : memref<64xf32, #hivm.address_space<ub>>)
    %50 = hivm.hir.pointer_cast(%c64_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %collapse_shape_16 = memref.collapse_shape %50 [[0, 1]] : memref<2x32xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vmul ins(%collapse_shape_15, %43 : memref<64xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_16 : memref<64xf32, #hivm.address_space<ub>>)
    %51 = hivm.hir.pointer_cast(%c64_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %52 = hivm.hir.pointer_cast(%c2016_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID1>]
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vmul ins(%50, %46 : memref<2x32xf32, #hivm.address_space<ub>>, memref<2x1xf32, #hivm.address_space<ub>>) outs(%51 : memref<2x32xf32, #hivm.address_space<ub>>) temp_buffer(%52 : memref<64xf32, #hivm.address_space<ub>>) broadcast = [1]
    %53 = hivm.hir.pointer_cast(%c64_i64) : memref<2x32xf32, #hivm.address_space<ub>>
    %54 = hivm.hir.pointer_cast(%c2272_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.vadd ins(%51, %47 : memref<2x32xf32, #hivm.address_space<ub>>, memref<2x1xf32, #hivm.address_space<ub>>) outs(%53 : memref<2x32xf32, #hivm.address_space<ub>>) temp_buffer(%54 : memref<64xf32, #hivm.address_space<ub>>) broadcast = [1]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    %reinterpret_cast_17 = memref.reinterpret_cast %arg3 to offset: [%14], sizes: [2, 32], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<2x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
    %collapse_shape_18 = memref.collapse_shape %53 [[0, 1]] : memref<2x32xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
    %collapse_shape_19 = memref.collapse_shape %reinterpret_cast_17 [[0, 1]] : memref<2x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> into memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%collapse_shape_18 : memref<64xf32, #hivm.address_space<ub>>) outs(%collapse_shape_19 : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    %55 = arith.index_cast %11 : i32 to index
    %reinterpret_cast_20 = memref.reinterpret_cast %arg5 to offset: [%55], sizes: [1], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.store ins(%27 : memref<1xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_20 : memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID0>]
    %56 = hivm.hir.pointer_cast(%c2528_i64) : memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID1>]
    memref.store %43, %56[%c0] : memref<1xf32, #hivm.address_space<ub>>
    hivm.hir.set_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
    %reinterpret_cast_21 = memref.reinterpret_cast %arg6 to offset: [%55], sizes: [1], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_S>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%56 : memref<1xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_21 : memref<1xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID1>]
  }
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_S>, <EVENT_ID1>]
  hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}

