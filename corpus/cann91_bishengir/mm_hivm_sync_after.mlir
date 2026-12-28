func.func @triton_matmul_2stage_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, false, false, false, false]> : vector<10xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c1_i64 = arith.constant 1 : i64
  %c0_i64 = arith.constant 0 : i64
  %c0_i64_0 = arith.constant 0 : i64
  %c1_i64_1 = arith.constant 1 : i64
  %c4096_i64 = arith.constant 4096 : i64
  %c0_i64_2 = arith.constant 0 : i64
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c32_i32 = arith.constant 32 : i32
  %c0_i32 = arith.constant 0 : i32
  %c64_i32 = arith.constant 64 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg7, %arg8 : i32
  %1 = arith.muli %0, %arg9 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.divsi %3, %arg9 : i32
  %5 = arith.remsi %4, %arg8 : i32
  %6 = arith.muli %arg9, %arg8 : i32
  %7 = arith.divsi %3, %6 : i32
  %8 = arith.remsi %7, %arg7 : i32
  %9 = arith.muli %8, %c64_i32 : i32
  %10 = arith.muli %5, %c64_i32 : i32
  %11 = arith.index_cast %9 : i32 to index
  %12 = arith.index_cast %arg6 : i32 to index
  %13 = arith.index_cast %10 : i32 to index
  %14 = hivm.hir.pointer_cast(%c0_i64_2) : memref<4x4x16x16xf32, #hivm.address_space<cc>>
  %cast = memref.cast %14 : memref<4x4x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, #hivm.address_space<cc>>
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
  scf.for %arg10 = %c0_i32 to %arg6 step %c32_i32  : i32 {
    %16 = arith.index_cast %arg10 : i32 to index
    %17 = arith.index_cast %c0_i32 : i32 to index
    %18 = arith.index_cast %arg6 : i32 to index
    %19 = arith.index_cast %c32_i32 : i32 to index
    %20 = affine.apply affine_map<()[s0, s1, s2] -> ((s0 - s1) floordiv s2)>()[%16, %17, %19]
    %21 = arith.index_cast %20 : index to i64
    %22 = arith.index_cast %arg10 : i32 to index
    %23 = affine.apply affine_map<()[s0, s1, s2] -> (s0 + s1 * s2)>()[%22, %11, %12]
    %reinterpret_cast_3 = memref.reinterpret_cast %arg3 to offset: [%23], sizes: [64, 32], strides: [%12, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %24 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 128)>()[%13, %22]
    %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%24], sizes: [32, 64], strides: [128, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<32x64xf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
    %25 = hivm.hir.pointer_cast(%c0_i64_2) : memref<2x4x16x16xf16, #hivm.address_space<cbuf>>
    %cast_5 = memref.cast %25 : memref<2x4x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_3 : memref<64x32xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_5 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>) init_out_buffer = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
    %26 = hivm.hir.pointer_cast(%c4096_i64) : memref<4x2x16x16xf16, #hivm.address_space<cbuf>>
    %cast_6 = memref.cast %26 : memref<4x2x16x16xf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xf16, #hivm.address_space<cbuf>>
    hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_4 : memref<32x64xf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>) outs(%cast_6 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>) init_out_buffer = false
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
    %27 = arith.cmpi eq, %arg10, %c0_i32 : i32
    %c-1_i64 = arith.constant -1 : i64
    hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%cast_5, %cast_6, %27, %c64, %c32, %c64 : memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, memref<?x?x?x?xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%cast : memref<?x?x?x?xf32, #hivm.address_space<cc>>) sync_related_args(%c0_i64_0, %c1_i64_1, %c0_i64, %c1_i64, %21, %c-1_i64, %c-1_i64 : i64, i64, i64, i64, i64, i64, i64)
  }
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
  hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  %15 = affine.apply affine_map<()[s0, s1] -> (s0 + s1 * 128)>()[%13, %11]
  %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%15], sizes: [64, 64], strides: [128, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<64x64xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cast : memref<?x?x?x?xf32, #hivm.address_space<cc>>) outs(%reinterpret_cast : memref<64x64xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>)
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
