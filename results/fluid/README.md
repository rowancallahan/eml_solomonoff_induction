# Runs on rented machines, 24 December
- gpu/: GPU pilot (diag/gpu_pilot.py of b277fb27, main-next), 20 laws, arms 1 and 2, 600 s, NVIDIA L4; one file per law and arm, check.log, fluid_job.py (wrapper). gpu_rows.jsonl: joined.
- cpu_arm2/: arm 2 on one CPU core, same laws, batch 50,000 (development only).
- vasst/: diag/start_drive.py `vasst`, parts K/45, versions old / next / fix, 4 vCPU and 8 GB machines, Python 3.12; run before the main part was graded. vasst_graded.jsonl: diag/start_grade.py.
Rows are as written by the scripts. The first run of the shares block is not here: void and never read.
