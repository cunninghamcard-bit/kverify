func.func @merge_16x16_to_32x32_inverse_kernel_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, false, false, false, false]> : vector<12xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c1024_i64 = arith.constant 1024 : i64
  %c512_i64 = arith.constant 512 : i64
  %c0_i64 = arith.constant 0 : i64
  %c1024 = arith.constant 1024 : index
  %cst = arith.constant -1.000000e+00 : f32
  %c-16_i32 = arith.constant -16 : i32
  %c16 = arith.constant 16 : index
  %c0_i32 = arith.constant 0 : i32
  %c2_i32 = arith.constant 2 : i32
  %c32_i32 = arith.constant 32 : i32
  %c16_i32 = arith.constant 16 : i32
  %cst_0 = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %0 = arith.muli %arg9, %arg10 : i32
  %1 = arith.muli %0, %arg11 : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg11, %arg10 : i32
  %5 = hivm.hir.get_sub_block_idx -> i64
  %6 = arith.index_cast %5 : i64 to index
  %7 = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%6]
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  annotation.mark %1 {logical_block_num} : i32
  %8 = arith.divsi %3, %4 : i32
  %9 = arith.remsi %8, %arg9 : i32
  %10 = arith.muli %9, %c2_i32 : i32
  %11 = arith.index_cast %10 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %12 = affine.apply affine_map<()[s0] -> (s0 + 1)>()[%11]
  %13 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg7 to offset: [%12], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %14 = memref.load %reinterpret_cast_1[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %15 = arith.index_cast %13 : i32 to index
  %reinterpret_cast_2 = memref.reinterpret_cast %arg6 to offset: [%15], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %16 = affine.apply affine_map<()[s0] -> (s0 + 1)>()[%15]
  %17 = memref.load %reinterpret_cast_2[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%16], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %18 = memref.load %reinterpret_cast_3[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %19 = arith.subi %18, %17 : i32
  %20 = arith.muli %17, %c32_i32 : i32
  %21 = arith.index_cast %20 : i32 to index
  %22 = arith.muli %17, %c16_i32 : i32
  %23 = arith.index_cast %22 : i32 to index
  %24 = arith.muli %14, %c32_i32 : i32
  %25 = arith.addi %24, %c16_i32 : i32
  %26 = arith.maxsi %25, %c0_i32 : i32
  %27 = arith.index_cast %26 : i32 to index
  %28 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 32)>()[%21, %27]
  %29 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 32 + 16)>()[%21, %27]
  %30 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 16)>()[%23, %27]
  %31 = arith.index_cast %19 : i32 to index
  %32 = affine.max affine_map<()[s0, s1] -> (0, s0 - s1)>()[%31, %27]
  %33 = affine.min affine_map<()[s0] -> (16, s0)>()[%32]
  %34 = arith.maxsi %24, %c0_i32 : i32
  %35 = arith.index_cast %34 : i32 to index
  %36 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 16)>()[%23, %35]
  %37 = affine.max affine_map<()[s0, s1] -> (0, s0 - s1)>()[%31, %35]
  %38 = affine.min affine_map<()[s0] -> (16, s0)>()[%37]
  %39 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 32)>()[%21, %35]
  %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%36], sizes: [16, 16], strides: [16, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [%30], sizes: [16, 16], strides: [16, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %reinterpret_cast_6 = memref.reinterpret_cast %arg5 to offset: [%39], sizes: [16, 16], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %subview = memref.subview %reinterpret_cast_6[%7, 0] [8, 16] [1, 1] {to_be_bubbled_slice} : memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> to memref<8x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %reinterpret_cast_7 = memref.reinterpret_cast %arg5 to offset: [%29], sizes: [16, 16], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %subview_8 = memref.subview %reinterpret_cast_7[%7, 0] [8, 16] [1, 1] {to_be_bubbled_slice} : memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> to memref<8x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %reinterpret_cast_9 = memref.reinterpret_cast %arg5 to offset: [%28], sizes: [16, 16], strides: [32, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %subview_10 = memref.subview %reinterpret_cast_9[%7, 0] [8, 16] [1, 1] {to_be_bubbled_slice} : memref<16x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> to memref<8x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  %40 = arith.subi %c-16_i32, %24 : i32
  %41 = arith.maxsi %40, %c0_i32 : i32
  %42 = arith.index_cast %41 : i32 to index
  %43 = affine.min affine_map<()[s0, s1] -> (16, s1, s0)>()[%42, %32]
  %44 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%33, %43]
  %45 = arith.cmpi slt, %44, %c16 : index
  %46 = hivm.hir.pointer_cast(%c0_i64) : memref<8x16xf32, #hivm.address_space<ub>>
  %47 = arith.subi %c0_i32, %24 : i32
  %48 = arith.maxsi %47, %c0_i32 : i32
  %49 = arith.index_cast %48 : i32 to index
  %50 = affine.min affine_map<()[s0, s1] -> (16, s1, s0)>()[%49, %37]
  %51 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%38, %50]
  %52 = arith.cmpi slt, %51, %c16 : index
  %53 = affine.min affine_map<()[s0, s1, s2] -> (s1 - s2, s0 * 8)>()[%6, %38, %50]
  %54 = affine.min affine_map<()[s0, s1, s2] -> (-s0 + s1 - s2, 8)>()[%53, %38, %50]
  %subview_11 = memref.subview %reinterpret_cast_4[%7, 0] [8, 16] [1, 1] : memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %subview_12 = memref.subview %subview_11[0, 0] [%54, 16] [1, 1] : memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %55 = affine.max affine_map<()[s0, s1] -> (s1 * 8, s0)>()[%50, %6]
  %56 = affine.min affine_map<()[s0, s1] -> (16, s1 * 8 + 8, s0)>()[%37, %6]
  %57 = affine.max affine_map<()[s0, s1, s2] -> (s2 * 8, s1, s0)>()[%56, %50, %6]
  %58 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%57, %55]
  %59 = affine.apply affine_map<()[s0, s1] -> (s0 - s1 * 8)>()[%55, %6]
  %subview_13 = memref.subview %46[%59, 0] [%58, 16] [1, 1] : memref<8x16xf32, #hivm.address_space<ub>> to memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
  scf.if %52 {
    %collapse_shape_29 = memref.collapse_shape %46 [[0, 1]] : memref<8x16xf32, #hivm.address_space<ub>> into memref<128xf32, #hivm.address_space<ub>>
    hivm.hir.vbrc ins(%cst_0 : f32) outs(%collapse_shape_29 : memref<128xf32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  } {hivm.unlikely_condition}
  %collapse_shape = memref.collapse_shape %subview_12 [[0, 1]] : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> into memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %collapse_shape_14 = memref.collapse_shape %subview_13 [[0, 1]] : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> into memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
  hivm.hir.load ins(%collapse_shape : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%collapse_shape_14 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %cst_0 : f32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
  %60 = hivm.hir.pointer_cast(%c512_i64) : memref<8x16xf32, #hivm.address_space<ub>>
  %61 = affine.min affine_map<()[s0, s1, s2] -> (s1 - s2, s0 * 8)>()[%6, %33, %43]
  %62 = affine.min affine_map<()[s0, s1, s2] -> (-s0 + s1 - s2, 8)>()[%61, %33, %43]
  %subview_15 = memref.subview %reinterpret_cast_5[%7, 0] [8, 16] [1, 1] : memref<16x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %subview_16 = memref.subview %subview_15[0, 0] [%62, 16] [1, 1] : memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %63 = affine.max affine_map<()[s0, s1] -> (s1 * 8, s0)>()[%43, %6]
  %64 = affine.min affine_map<()[s0, s1] -> (16, s1 * 8 + 8, s0)>()[%32, %6]
  %65 = affine.max affine_map<()[s0, s1, s2] -> (s2 * 8, s1, s0)>()[%64, %43, %6]
  %66 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%65, %63]
  %67 = affine.apply affine_map<()[s0, s1] -> (s0 - s1 * 8)>()[%63, %6]
  %subview_17 = memref.subview %60[%67, 0] [%66, 16] [1, 1] : memref<8x16xf32, #hivm.address_space<ub>> to memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
  scf.if %45 {
    %collapse_shape_29 = memref.collapse_shape %60 [[0, 1]] : memref<8x16xf32, #hivm.address_space<ub>> into memref<128xf32, #hivm.address_space<ub>>
    hivm.hir.vbrc ins(%cst_0 : f32) outs(%collapse_shape_29 : memref<128xf32, #hivm.address_space<ub>>)
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
  } {hivm.unlikely_condition}
  %collapse_shape_18 = memref.collapse_shape %subview_16 [[0, 1]] : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> into memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %collapse_shape_19 = memref.collapse_shape %subview_17 [[0, 1]] : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> into memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
  hivm.hir.load ins(%collapse_shape_18 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%collapse_shape_19 : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %cst_0 : f32 left_padding_num = %c0 : index init_out_buffer = false may_implicit_transpose_with_last_axis = false
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
  %68 = memref_ext.alloc_workspace() from %arg2 offset = [%c1024] : from memref<?xi8, #hivm.address_space<gm>> to memref<16x16xf32, #hivm.address_space<gm>>
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 0
  %subview_20 = memref.subview %68[%7, 0] [8, 16] [1, 1] : memref<16x16xf32, #hivm.address_space<gm>> to memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  %69 = hivm.hir.pointer_cast(%c1024_i64) : memref<8x16xf32, #hivm.address_space<ub>>
  %collapse_shape_21 = memref.collapse_shape %subview_20 [[0, 1]] : memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> into memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %collapse_shape_22 = memref.collapse_shape %69 [[0, 1]] : memref<8x16xf32, #hivm.address_space<ub>> into memref<128xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%collapse_shape_21 : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%collapse_shape_22 : memref<128xf32, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
  %70 = hivm.hir.pointer_cast(%c1024_i64) : memref<8x16xf32, #hivm.address_space<ub>>
  %collapse_shape_23 = memref.collapse_shape %70 [[0, 1]] : memref<8x16xf32, #hivm.address_space<ub>> into memref<128xf32, #hivm.address_space<ub>>
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.vmul ins(%collapse_shape_22, %cst : memref<128xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_23 : memref<128xf32, #hivm.address_space<ub>>)
  %71 = hivm.hir.pointer_cast(%c1024_i64) : memref<8x16xf32, #hivm.address_space<ub>>
  %collapse_shape_24 = memref.collapse_shape %71 [[0, 1]] : memref<8x16xf32, #hivm.address_space<ub>> into memref<128xf32, #hivm.address_space<ub>>
  hivm.hir.pipe_barrier[<PIPE_V>]
  hivm.hir.vadd ins(%collapse_shape_23, %cst_0 : memref<128xf32, #hivm.address_space<ub>>, f32) outs(%collapse_shape_24 : memref<128xf32, #hivm.address_space<ub>>)
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  %subview_25 = memref.subview %subview[0, 0] [%54, 16] [1, 1] : memref<8x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
  hivm.hir.store ins(%subview_13 : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%subview_25 : memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>) {tiled_op}
  %subview_26 = memref.subview %subview_8[0, 0] [%62, 16] [1, 1] : memref<8x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
  hivm.hir.pipe_barrier[<PIPE_MTE3>]
  hivm.hir.store ins(%subview_17 : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%subview_26 : memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>) {tiled_op}
  %subview_27 = memref.subview %71[%67, 0] [%66, 16] [1, 1] : memref<8x16xf32, #hivm.address_space<ub>> to memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
  %subview_28 = memref.subview %subview_10[0, 0] [%62, 16] [1, 1] : memref<8x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  hivm.hir.pipe_barrier[<PIPE_MTE3>]
  hivm.hir.store ins(%subview_27 : memref<?x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%subview_28 : memref<?x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>) {tiled_op}
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
