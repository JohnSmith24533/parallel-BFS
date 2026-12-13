# 平行 BFS

仿照 Graph500 的 BFS 實驗：用官方 Kronecker 產生器建圖，從 64 個起點各跑一次，取 TEPS 的調和平均。

| 版本 | `--algo` | 檔案 | 改動 |
|---|---|---|---|
| V0 | `serial` | `src/bfs_serial.cpp` | 單執行緒基準 |
| V1 | `omp` | `src/bfs_omp.cpp` | 平行走訪 frontier，用 CAS 搶點 |
| V2 | `local` | `src/bfs_local.cpp` | thread-local 緩衝區 |
| V3 | `edge` | `src/bfs_edge.cpp` | 按邊平均分工 |
| V4 | `direction` | `src/bfs_direction.cpp` | top-down / bottom-up 切換 |
| V5 | `cuda`、`cuda-td` | `src/bfs_cuda.cu` | GPU 版；`-td` 只用 top-down |
| V6 | 執行檔 `bfs_mpi` | `src/bfs_mpi.cpp` | MPI + OpenMP；`--alpha 0` 只用 top-down |

V3、V4、V6 共用的分工與 bottom-up 程式在 `include/frontier.hpp`。

## 編譯與驗證

```sh
make                # bfs（V0–V4）與單元測試
make cuda           # bfs_cuda（加上 V5）
make mpi            # bfs_mpi（V6），使用 HPC-X

make verify         # V0–V4
make verify-cuda    # V5，需要 GPU
make verify-mpi     # V6，需要足夠的核心，否則會很慢
```

驗證有兩層：比對獨立的 numpy 參考答案（`golden/golden.tsv`，由 `tests/golden_ref.py` 產生，
`make golden` 可重建），以及 Graph500 的五項 BFS 樹規則（`src/validation.cpp`）。
parent 可能有多種正確答案，所以 golden 比對的是深度、到達點數、邊數與層數。

單獨執行：

```sh
./bfs --graph kron --scale 20 --algo all --threads 40 --validate
```

## 重現實驗

先 commit，再送出。每個實驗是一個獨占整台機器的 Slurm job：

```sh
scripts/submit.sh T1b T6          # 結果寫入 results/<commit>/
RUN=2 scripts/submit.sh T1b       # 重跑，結果寫入 results/<commit>-r2/
python3 scripts/plot.py results/<commit> results/<commit>-r2
```

| 實驗 | 腳本 | 目的 |
|---|---|---|
| T0 | `large_validation.sh` | 在 scale 22、24 檢查 BFS 樹規則 |
| T1_s22、T1_s24 | `strong_scaling.sh` | 1–80 threads 的 strong scaling |
| T1b | `numa.sh` | 執行緒與記憶體放在哪個 socket 的影響 |
| T2 | `size_scaling.sh` | scale 16–24 |
| T3 | `ablation.sh` | 每項改動各自的貢獻 |
| T3b | `direction_tuning.sh` | V4 切換門檻 α、β |
| T4 | `topology.sh` | Kronecker、ER、grid、star |
| T5 | `scheduling.sh` | OpenMP 排程與按邊分工 |
| T6 | `hybrid.sh` | 單一 node 的 ranks × threads |
| T7 | `two_nodes.sh` | 2 nodes 的 strong 與 weak scaling |
| T8 | `gpu.sh` | 一張 V100 |

同一實驗若出現在多個資料夾，`plot.py` 會視為重跑，輸出平均與最小–最大值。
圖和彙整表寫在 `results/figures/`，只有 CSV 彙整表進 git。目前的表由下列指令產生：

```sh
python3 scripts/plot.py results/1c5e28a results/f00f8d3 results/f00f8d3-numa{1,2,3}
```

## 報告

`report/slides.pdf` 是簡報，`report/notes.md` 是每頁講稿。

## 注意事項

- `seconds` 是 BFS 時間；V5 的 `seconds` 只含 GPU 內的時間，`wall_seconds` 才包含把 parent 複製回主記憶體。
- TEPS 的分子是連通分量內去重後的無向邊數，比 Graph500 官方算法保守。
- UCX 的 TCP 傳輸在這兩台機器上會卡在 `MPI_Init`，所以 `scripts/mpi_env.sh` 只開 InfiniBand 與共享記憶體。
- `third_party/graph500/` 是未修改的官方產生器，來源見其中的 `ORIGIN.md`。
