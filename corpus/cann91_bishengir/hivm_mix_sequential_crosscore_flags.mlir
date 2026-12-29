func.func @_paged_prefill_kernel_mix_aic(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg9: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg10: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg11: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg12: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg13: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg14: memref<?xi32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg15: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: i32, %arg21: i32, %arg22: i32, %arg23: i32, %arg24: i32, %arg25: i32, %arg26: i32, %arg27: i32, %arg28: i32, %arg29: i32, %arg30: i32, %arg31: i32, %arg32: i32, %arg33: i32, %arg34: i32, %arg35: f32, %arg36: i32, %arg37: i32, %arg38: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false]> : vector<39xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c4_i64 = arith.constant 4 : i64
  %c3_i64 = arith.constant 3 : i64
  %c2_i64 = arith.constant 2 : i64
  %c4_i64_0 = arith.constant 4 : i64
  %c3_i64_1 = arith.constant 3 : i64
  %c2_i64_2 = arith.constant 2 : i64
  %c0_i64 = arith.constant 0 : i64
  %c1_i64 = arith.constant 1 : i64
  %c0_i64_3 = arith.constant 0 : i64
  %c1_i64_4 = arith.constant 1 : i64
  %c2_i64_5 = arith.constant 2 : i64
  %c1_i64_6 = arith.constant 1 : i64
  %c114688_i64 = arith.constant 114688 : i64
  %c98304_i64 = arith.constant 98304 : i64
  %c81920_i64 = arith.constant 81920 : i64
  %c65536_i64 = arith.constant 65536 : i64
  %c49152_i64 = arith.constant 49152 : i64
  %c32768_i64 = arith.constant 32768 : i64
  %c16384_i64 = arith.constant 16384 : i64
  %c0_i64_7 = arith.constant 0 : i64
  %c0 = arith.constant 0 : index
  %c64_i32 = arith.constant 64 : i32
  %c0_i32 = arith.constant 0 : i32
  %c63_i32 = arith.constant 63 : i32
  %c64 = arith.constant 64 : index
  %true = arith.constant true
  %c1_i32 = arith.constant 1 : i32
  %c16384 = arith.constant 16384 : index
  %c32768 = arith.constant 32768 : index
  %c49152 = arith.constant 49152 : index
  %c65536 = arith.constant 65536 : index
  %c81920 = arith.constant 81920 : index
  %c98304 = arith.constant 98304 : index
  %c114688 = arith.constant 114688 : index
  %c131072 = arith.constant 131072 : index
  %c147456 = arith.constant 147456 : index
  %c163840 = arith.constant 163840 : index
  %c180224 = arith.constant 180224 : index
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg36, %arg37 : i32
  %1 = arith.muli %0, %arg38 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg38, %arg37 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg36 : i32
  %7 = arith.index_cast %6 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg11 to offset: [%7], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %8 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %9 = affine.apply affine_map<()[s0] -> (s0 + 1)>()[%7]
  %reinterpret_cast_8 = memref.reinterpret_cast %arg11 to offset: [%9], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %10 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 4
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 5
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 7
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 9
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 10
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 12
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 13
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID4>]
  hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
  scf.for %arg39 = %8 to %10 step %c1_i32  : i32 {
    %11 = arith.index_cast %arg39 : i32 to index
    %reinterpret_cast_9 = memref.reinterpret_cast %arg8 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %12 = memref.load %reinterpret_cast_9[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %reinterpret_cast_10 = memref.reinterpret_cast %arg9 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %13 = memref.load %reinterpret_cast_10[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %14 = arith.index_cast %12 : i32 to index
    %reinterpret_cast_11 = memref.reinterpret_cast %arg12 to offset: [%14], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %15 = memref.load %reinterpret_cast_11[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %16 = affine.apply affine_map<()[s0] -> (s0 + 1)>()[%14]
    %reinterpret_cast_12 = memref.reinterpret_cast %arg12 to offset: [%16], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %17 = memref.load %reinterpret_cast_12[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %18 = arith.subi %17, %15 : i32
    %reinterpret_cast_13 = memref.reinterpret_cast %arg13 to offset: [%14], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %19 = memref.load %reinterpret_cast_13[%c0] : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %20 = arith.subi %19, %18 : i32
    %21 = arith.muli %13, %c64_i32 : i32
    %22 = arith.addi %21, %c64_i32 : i32
    %23 = arith.minsi %22, %18 : i32
    %24 = arith.subi %23, %21 : i32
    %25 = arith.index_cast %24 : i32 to index
    %alloc = memref.alloc() : memref<64x64xf32, #hivm.address_space<cbuf>>
    %26 = affine.max affine_map<()[s0] -> (0, s0)>()[%25]
    %27 = affine.min affine_map<()[s0] -> (64, s0)>()[%26]
    %28 = affine.min affine_map<()[s0] -> (0, 64, s0)>()[%26]
    %29 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%27, %28]
    %subview = memref.subview %alloc[%28, 0] [%29, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<cbuf>> to memref<?x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
    %cast = memref.cast %subview : memref<?x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>> to memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
    annotation.mark %cast {MayImplicitTransposeWithLastAxis} : memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
    %30 = memref_ext.alloc_workspace() from %arg2 offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
    %31 = hivm.hir.pointer_cast(%c0_i64_7) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
    %cast_14 = memref.cast %31 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.nd2nz {dst_continuous} ins(%30 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_14 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
    hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 12
    %32 = memref_ext.alloc_workspace() from %arg2 offset = [%c16384] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
    %33 = hivm.hir.pointer_cast(%c16384_i64) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
    %cast_15 = memref.cast %33 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
    hivm.hir.nd2nz {dst_continuous} ins(%32 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_15 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
    hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 13
    annotation.mark %alloc {MayImplicitTransposeWithLastAxis} : memref<64x64xf32, #hivm.address_space<cbuf>>
    %34 = arith.addi %20, %23 : i32
    %35 = arith.addi %34, %c63_i32 : i32
    %36 = arith.divsi %35, %c64_i32 : i32
    %37 = arith.addi %20, %21 : i32
    %38 = arith.divsi %37, %c64_i32 : i32
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
    scf.for %arg40 = %c0_i32 to %38 step %c1_i32  : i32 {
      %39 = arith.index_cast %arg40 : i32 to index
      %40 = arith.index_cast %c0_i32 : i32 to index
      %41 = arith.index_cast %38 : i32 to index
      %42 = arith.index_cast %c1_i32 : i32 to index
      %43 = arith.index_cast %arg39 : i32 to index
      %44 = arith.index_cast %8 : i32 to index
      %45 = arith.index_cast %10 : i32 to index
      %46 = arith.index_cast %c1_i32 : i32 to index
      %47 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6] -> ((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s6) * ((-s1 + s2 + s3 - 1) floordiv s3))>()[%39, %40, %41, %42, %43, %44, %46]
      %48 = arith.index_cast %47 : index to i64
      %49 = arith.muli %arg40, %c64_i32 : i32
      %50 = arith.addi %49, %c64_i32 : i32
      %51 = arith.minsi %50, %19 : i32
      %52 = arith.subi %51, %49 : i32
      %53 = arith.index_cast %52 : i32 to index
      %alloc_16 = memref.alloc() : memref<64x64xf32, #hivm.address_space<cbuf>>
      %54 = affine.max affine_map<()[s0] -> (0, s0)>()[%53]
      %55 = affine.min affine_map<()[s0] -> (64, s0)>()[%54]
      %subview_17 = memref.subview %alloc_16[0, 0] [%55, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<cbuf>> to memref<?x64xf32, strided<[64, 1]>, #hivm.address_space<cbuf>>
      %cast_18 = memref.cast %subview_17 : memref<?x64xf32, strided<[64, 1]>, #hivm.address_space<cbuf>> to memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<cbuf>>
      annotation.mark %cast_18 {MayImplicitTransposeWithLastAxis} : memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<cbuf>>
      %56 = memref_ext.alloc_workspace() from %arg2 offset = [%c32768] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
      %57 = hivm.hir.pointer_cast(%c32768_i64) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
      %cast_19 = memref.cast %57 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
      hivm.hir.nd2nz {dst_continuous} ins(%56 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_19 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 2
      annotation.mark %alloc_16 {MayImplicitTransposeWithLastAxis} : memref<64x64xf32, #hivm.address_space<cbuf>>
      %58 = hivm.hir.pointer_cast(%c0_i64_7) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
      %cast_20 = memref.cast %58 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %c-1_i64 = arith.constant -1 : i64
      hivm.hir.mmadL1 {b_transpose, fixpipe_already_inserted = true} ins(%cast_14, %cast_19, %true, %c64, %c64, %c64 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_20 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c-1_i64, %c1_i64_6, %c-1_i64, %c2_i64_2, %48, %c-1_i64, %c-1_i64 : i64, i64, i64, i64, i64, i64, i64)
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      %59 = memref_ext.alloc_workspace() from %arg2 offset = [%c49152] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 3
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_20 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%59 : memref<64x64xf32, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      annotation.mark %59 : memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 1
      %60 = memref_ext.alloc_workspace() from %arg2 offset = [%c65536] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
      %61 = hivm.hir.pointer_cast(%c49152_i64) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
      %cast_21 = memref.cast %61 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
      hivm.hir.nd2nz {dst_continuous} ins(%60 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_21 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 4
      %alloc_22 = memref.alloc() : memref<64x64xf32, #hivm.address_space<cbuf>>
      %62 = affine.min affine_map<()[s0] -> (0, 64, s0)>()[%54]
      %63 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%55, %62]
      %subview_23 = memref.subview %alloc_22[%62, 0] [%63, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<cbuf>> to memref<?x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
      %cast_24 = memref.cast %subview_23 : memref<?x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>> to memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
      annotation.mark %cast_24 {MayImplicitTransposeWithLastAxis} : memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
      %64 = memref_ext.alloc_workspace() from %arg2 offset = [%c81920] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
      %65 = hivm.hir.pointer_cast(%c65536_i64) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
      %cast_25 = memref.cast %65 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID4>]
      hivm.hir.nd2nz {dst_continuous} ins(%64 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_25 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID2>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 5
      annotation.mark %alloc_22 {MayImplicitTransposeWithLastAxis} : memref<64x64xf32, #hivm.address_space<cbuf>>
      %66 = hivm.hir.pointer_cast(%c16384_i64) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
      %cast_26 = memref.cast %66 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
      %c-1_i64_27 = arith.constant -1 : i64
      hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_21, %cast_25, %true, %c64, %c64, %c64 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c1_i64_4, %c2_i64_5, %c3_i64_1, %c4_i64_0, %48, %c-1_i64_27, %c-1_i64_27 : i64, i64, i64, i64, i64, i64, i64)
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      %67 = memref_ext.alloc_workspace() from %arg2 offset = [%c98304] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 6
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%67 : memref<64x64xf32, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
      annotation.mark %67 : memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 1
    }
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
    scf.for %arg40 = %38 to %36 step %c1_i32  : i32 {
      %39 = arith.index_cast %arg40 : i32 to index
      %40 = arith.index_cast %38 : i32 to index
      %41 = arith.index_cast %36 : i32 to index
      %42 = arith.index_cast %c1_i32 : i32 to index
      %43 = arith.index_cast %arg39 : i32 to index
      %44 = arith.index_cast %8 : i32 to index
      %45 = arith.index_cast %10 : i32 to index
      %46 = arith.index_cast %c1_i32 : i32 to index
      %47 = affine.apply affine_map<()[s0, s1, s2, s3, s4, s5, s6] -> ((s0 - s1) floordiv s3 + ((s4 - s5) floordiv s6) * ((-s1 + s2 + s3 - 1) floordiv s3))>()[%39, %40, %41, %42, %43, %44, %46]
      %48 = arith.index_cast %47 : index to i64
      %49 = arith.muli %arg40, %c64_i32 : i32
      %50 = arith.addi %49, %c64_i32 : i32
      %51 = arith.minsi %50, %19 : i32
      %52 = arith.subi %51, %49 : i32
      %53 = arith.index_cast %52 : i32 to index
      %alloc_16 = memref.alloc() : memref<64x64xf32, #hivm.address_space<cbuf>>
      %54 = affine.max affine_map<()[s0] -> (0, s0)>()[%53]
      %55 = affine.min affine_map<()[s0] -> (64, s0)>()[%54]
      %subview_17 = memref.subview %alloc_16[0, 0] [%55, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<cbuf>> to memref<?x64xf32, strided<[64, 1]>, #hivm.address_space<cbuf>>
      %cast_18 = memref.cast %subview_17 : memref<?x64xf32, strided<[64, 1]>, #hivm.address_space<cbuf>> to memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<cbuf>>
      annotation.mark %cast_18 {MayImplicitTransposeWithLastAxis} : memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<cbuf>>
      %56 = memref_ext.alloc_workspace() from %arg2 offset = [%c114688] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
      %57 = hivm.hir.pointer_cast(%c81920_i64) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
      %cast_19 = memref.cast %57 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
      hivm.hir.nd2nz {dst_continuous} ins(%56 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_19 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 7
      annotation.mark %alloc_16 {MayImplicitTransposeWithLastAxis} : memref<64x64xf32, #hivm.address_space<cbuf>>
      %58 = hivm.hir.pointer_cast(%c32768_i64) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
      %cast_20 = memref.cast %58 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %c-1_i64 = arith.constant -1 : i64
      hivm.hir.mmadL1 {b_transpose, fixpipe_already_inserted = true} ins(%cast_15, %cast_19, %true, %c64, %c64, %c64 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_20 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c-1_i64, %c0_i64_3, %c-1_i64, %c2_i64, %48, %c-1_i64, %c-1_i64 : i64, i64, i64, i64, i64, i64, i64)
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      %59 = memref_ext.alloc_workspace() from %arg2 offset = [%c131072] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 8
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_20 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%59 : memref<64x64xf32, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      annotation.mark %59 : memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 1
      %60 = memref_ext.alloc_workspace() from %arg2 offset = [%c147456] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
      %61 = hivm.hir.pointer_cast(%c98304_i64) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
      %cast_21 = memref.cast %61 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
      hivm.hir.nd2nz {dst_continuous} ins(%60 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_21 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 9
      %alloc_22 = memref.alloc() : memref<64x64xf32, #hivm.address_space<cbuf>>
      %62 = affine.min affine_map<()[s0] -> (0, 64, s0)>()[%54]
      %63 = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%55, %62]
      %subview_23 = memref.subview %alloc_22[%62, 0] [%63, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<cbuf>> to memref<?x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
      %cast_24 = memref.cast %subview_23 : memref<?x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>> to memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
      annotation.mark %cast_24 {MayImplicitTransposeWithLastAxis} : memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<cbuf>>
      %64 = memref_ext.alloc_workspace() from %arg2 offset = [%c163840] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
      %65 = hivm.hir.pointer_cast(%c114688_i64) : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
      %cast_25 = memref.cast %65 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>> to memref<?x?x?x?xf32, #hivm.address_space<cbuf>>
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID4>]
      hivm.hir.nd2nz {dst_continuous} ins(%64 : memref<64x64xf32, #hivm.address_space<gm>>) outs(%cast_25 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>) init_out_buffer = false
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 10
      annotation.mark %alloc_22 {MayImplicitTransposeWithLastAxis} : memref<64x64xf32, #hivm.address_space<cbuf>>
      %66 = hivm.hir.pointer_cast(%c49152_i64) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
      %cast_26 = memref.cast %66 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
      %c-1_i64_27 = arith.constant -1 : i64
      hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_21, %cast_25, %true, %c64, %c64, %c64 : memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, memref<?x?x?x?xf32, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c0_i64, %c1_i64, %c3_i64, %c4_i64, %48, %c-1_i64_27, %c-1_i64_27 : i64, i64, i64, i64, i64, i64, i64)
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      %67 = memref_ext.alloc_workspace() from %arg2 offset = [%c180224] : from memref<?xi8, #hivm.address_space<gm>> to memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 11
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast_26 : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%67 : memref<64x64xf32, #hivm.address_space<gm>>)
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
      annotation.mark %67 : memref<64x64xf32, #hivm.address_space<gm>>
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_S>] flag = 1
    }
    hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
  }
  hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID1>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID3>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID4>]
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 3
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 6
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 8
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag = 11
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
