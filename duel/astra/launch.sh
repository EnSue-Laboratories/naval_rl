export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2
nohup .venv/bin/python -u -m duel.imitation sub >runs/sub.log 2>&1 </dev/null &
echo $! >runs/sub.pid
nohup .venv/bin/python -u -m duel.imitation bb >runs/bb.log 2>&1 </dev/null &
echo $! >runs/bb.pid
wait
