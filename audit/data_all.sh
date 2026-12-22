W=$1; C=$2; PY=$3; mkdir -p $C/h
export BMS_DIR=$4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() { cd $W/$1 && timeout 250 $PY $C/audit_data.py $2 $3 > $C/h/$2.$3.json 2> $C/h/$2.$3.err || echo "FAIL $2 $3: $(tail -1 $C/h/$2.$3.err)"; }
export -f run; export W C PY
printf '%s\n' "rand-bench-2 v2 new_forms" "rand-bench-2 v2 fair_term" "rand-bench-2 v2 random" "rand-bench-2 v2 poisson" "rand-bench-2 v2 nguyen" "rand-bench-2 v2 classic" "rand-bench-2 v2 wide" "rand-bench-2 v2 autofe" "rand-bench-2 v2 odd" "rand-bench-2 v2 linreg" \
 "grid-sisso-sindy-autofeat ssa new_forms" "grid-sisso-sindy-autofeat ssa fair_term" "grid-sisso-sindy-autofeat ssa random" "grid-sisso-sindy-autofeat ssa poisson" "grid-sisso-sindy-autofeat ssa nguyen" "grid-sisso-sindy-autofeat ssa wide" "grid-sisso-sindy-autofeat ssa autofe" "grid-sisso-sindy-autofeat ssa odd" "grid-sisso-sindy-autofeat ssa linreg" \
 "grid-operon-gplearn og new_forms" "grid-operon-gplearn og fair_term" "grid-operon-gplearn og random" "grid-operon-gplearn og poisson" \
 "grid-linear lin random" "grid-linear lin fair_term" "grid-linear lin classic" "grid-linear lin new_forms" "grid-linear lin wide" "grid-linear lin nguyen" "grid-linear lin poisson" "grid-linear lin linreg" \
 "grid-pysr-a pysra new_forms" "grid-pysr-b pysrb fair_term" "grid-pysr-b pysrb random" "grid-bms-a bmsa poisson" "grid-bms-b bmsb nguyen" "grid-bms-b bmsb new_forms" "grid-bms-c bmsc fair_term" "grid-bms-c bmsc random" | grep -E "${ONLY:-.}" | xargs -P 4 -I{} bash -c 'run {}'
cd $C/h; for f in [!v]*.json; do s=${f#*.}; [ -s $f ] && [ -s v2.$s ] && $PY $C/audit_data.py compare v2.$s $f; done
