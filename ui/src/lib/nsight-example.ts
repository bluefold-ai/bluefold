// Exercise the same import path as a user's report without contacting a GPU.
export const exampleCsv = [
  "Kernel Name,gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,launch__grid_size,launch__block_size,launch__registers_per_thread,l1tex__t_sectors.sum,l1tex__t_sector_hit_rate.pct,lts__t_sectors.sum,lts__t_sector_hit_rate.pct,dram__bytes.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__ops_path_tensor_src_bf16_dst_fp32.sum,launch__shared_mem_per_block_static,launch__shared_mem_per_block_dynamic,dram__bytes_read.sum,dram__bytes_write.sum",
  ",nsecond,%,%,%,block,thread,register/thread,sector,%,sector,%,byte,inst,inst,inst,op,byte/block,byte/block,byte,byte",
  "decode_reduction,200000,43,30,80,1024,256,68,18000000,26,12000000,34,240000000,80000000,0,200000000,0,1024,32768,232000000,8000000",
  "prefill_matmul,100000,65,88,21,512,128,52,10000000,58,4000000,75,30000000,6000000,0,0,15000000000,0,65536,24000000,6000000",
].join("\n")
