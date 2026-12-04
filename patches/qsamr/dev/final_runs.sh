#!/usr/bin/env bash
# Final benchmark + test chain (each docker run takes the GPU lock separately).
cd "$(dirname "$0")/.."
B="timeout 900 dev/run.sh /k/bench_qsamr.py"
C="--configs 8/64/4/1/4,16/32/8/1/4/300"
$B --rows 600,1088,2048,4096,7616 --ctx dense,16384,65536 $C --iters 15 --out /k/out/bench_rho097.json
$B --rows 7616 --ctx 16384,65536 --rho 0.9 --stats 1 $C --iters 10 --out /k/out/bench_rho090.json
$B --rows 7616 --ctx 16384,65536 --rho 0.995 --stats 1 $C --iters 10 --out /k/out/bench_rho0995.json
$B --rows 7616 --ctx 16384,65536 --sel random --stats 1 $C --iters 10 --out /k/out/bench_random.json
$B --rows 4096,7616 --ctx 16384,65536 --flush 1 --stats 1 $C --iters 10 --out /k/out/bench_rho097_coldL2.json
timeout 1500 dev/run.sh /k/test_qsamr.py > out/test_run1.log 2>&1
timeout 900 dev/run.sh /k/test_qsamr.py --quick --skip-dispatch > out/test_run2.log 2>&1
