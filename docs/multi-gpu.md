# Compare tensor parallel deployments on one host

Open **Inference → Live monitor**, choose a local worker or saved SSH computer and enable **GPU metrics** and **GPU topology**. Enable **DCGM profiling** for transfer counters when a local exporter is available on the worker. Review the connection and start monitoring. Run representative traffic separately.

Only enable topology on the machine hosting the workers. A loopback address can point at a forwarded port. In that case, use the SSH computer for the GPU readings. The monitor cannot confirm the physical GPU assigned to each rank or a route between hosts.

## Read the paths

Loopomi requests the read-only [NVIDIA topology matrix](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology) with `nvidia-smi topo -m` when at least two GPUs are visible. The matrix is checked again after a minute or when device identities, indices, drivers, capacities or partition status change. A timeout or inconsistent matrix leaves existing measurements available and disables placement suggestions. The selection of one GPU and the matrix follow the dashboard’s sample cursor.

Click a matrix cell to inspect a pair of physical GPUs. Loopomi omits network interfaces and CPU affinity details.

| Path | Interpretation |
| --- | --- |
| NV followed by a count | Bonded NVLink path |
| PIX | Local PCIe switch |
| PXB | Multiple PCIe bridges |
| PHB | Through a PCIe host bridge |
| NODE | Across host bridges on one NUMA node |
| SYS | Across NUMA nodes via the system interconnect |

A path label cannot establish bandwidth, peer access, NCCL algorithm, actual route or time on the critical path. Inspect a synchronized collective trace to confirm which ranks communicate and how much transfer time overlaps with compute.

## Read communication rates

The [DCGM profiling metrics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html#profiling-metrics) below report interval averages in bytes per second. Loopomi divides by one billion to display decimal GB/s. NVLink counts payload bytes. PCIe also counts protocol overhead.

| Fabric | Transmit | Receive |
| --- | --- | --- |
| NVLink | `DCGM_FI_PROF_NVLINK_TX_BYTES` | `DCGM_FI_PROF_NVLINK_RX_BYTES` |
| PCIe | `DCGM_FI_PROF_PCIE_TX_BYTES` | `DCGM_FI_PROF_PCIE_RX_BYTES` |

The exporter may need [additional fields](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html). Loopomi matches device-wide gauges by physical GPU UUID. A missing gauge, conflicting replicas or a visible partition leave rates blank. Receive and transmit are displayed separately to avoid double-counting. Traffic from other processes and host transfers can affect these values.

For a local TP group with at least two ranks, Loopomi checks the six latest aligned samples. It compares the earlier three with the latest three. A warning requires two recent polls where aggregate transmit traffic for one fabric and per-output-token P95 rose together. Both increases need to reach 25% above the earlier median, with absolute floors of 0.1 GB/s and 1 ms. Every visible GPU must report the relevant counter throughout the window. Source changes, missing measurements, counter resets and long gaps interrupt the comparison. Treat the signal as a reason to inspect collectives, prompt mix and scheduling. It does not measure saturation.

## Test one change

**Tensor parallel experiment** uses the engine’s reported TP size. It requires a complete matrix, matching GPU names and capacities, no detected partitions, at most one reported pipeline stage and enough local devices. Confirm one local replica and map worker ranks to physical GPU indices before using the plan.

- At TP 1, test a pair. At larger widths, test the largest smaller divisor of the current TP size. Check model divisibility and memory for weights, KV cache, activations and runtime overhead first.
- The placement heuristic starts from each visible GPU and adds the peer with the strongest weakest connection to the selected group. It favors NVLink paths with more bonded links, then PIX, PXB, PHB, NODE and SYS. It compares these groups by their weakest paths. The proposed indices are a starting point. Actual availability and collective performance require measurement.
- For example, with TP 4 and two local NVLink pairs separated by SYS paths, test TP 2 on one pair. Record any changes to capacity or batch limits that would prevent a controlled comparison.

**Compare TP endpoints** stops monitoring and opens a reviewed benchmark draft. The original endpoint is filled only if the saved destination matches. Select a second, already running endpoint yourself. Loopomi links output limit, temperature and quantization labels across both arms. Confirm both deployments use the same model revision, decoding settings, cache policy and rank mapping appropriate to each width. Loopomi cannot launch, reconfigure or verify the TP settings on either endpoint.

Choose a representative graded workload, compare both sides at each matched concurrency and keep the throughput and quality targets fixed. Use **Verify recommendation** to repeat the sweep. Check latency, throughput per GPU and memory headroom before adopting a change. An endpoint performance difference alone cannot identify a communication bottleneck. GPU sampling for a benchmark requires its own approval.
