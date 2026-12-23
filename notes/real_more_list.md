# Candidate list: more real development sets

`real_more.py`; rule: real_more_rule.md. Published sizes, before cleaning. No data file opened, nothing fitted.

70 sets.

**wide (p >= N/5, N capped at 1,500)**, 3: auto93 (569; 93 x 22), kc1-numeric (1070; 145 x 94), pak_census_districts (48264; 136 x 29)

**p >= 10**, 46: cholesterol (204; 303 x 13), us_crime (315; 1994 x 127), yprop_4_1 (416; 8885 x 251), benzo32 (434; 195 x 32), baseball-pitcher (495; 206 x 17), analcatdata_ncaa (521; 120 x 19), baseball-hitter (525; 322 x 22), boston (531; 506 x 13), colleges_usnews (538; 1302 x 32), humans_numeric (1058; 75 x 14), GeographicalOriginalofMusic (4544; 1059 x 117), HappinessRank_2015 (40916; 158 x 11), Diabetes(scikit-learn) (41514; 442 x 10), CPMP-2015-regression (41700; 2108 x 26), ASP-POTASSCO-regression (41704; 14234 x 142), SAT11-HAND-runtime-regression (41980; 4440 x 116), employee_salaries (42125; 9228 x 12), medical_charges (42130; 163065 x 11), nyc-taxi-green-dec-2016 (42208; 581835 x 14), SoilKsatDB (42332; 13072 x 37), UCI-student-performance-por (42351; 649 x 32), CSM (42371; 231 x 12), Allstate_Claims_Severity (42571; 188318 x 130), SGEMM_GPU_kernel_performance (43144; 241600 x 17), 18ProductivityPrediction (43250; 1197 x 14), Nintendo3DS-Games (43359; 1680 x 20), Riga-real-estate-dataset (43462; 4689 x 12), Lisbon-House-Prices (43660; 246 x 16), 1000-Cameras-Dataset (43714; 1038 x 12), Minneapolis-Air-Quality-Survey (43747; 4790 x 17), avocado_sales (43927; 18249 x 13), year (44027; 515345 x 90), solar_flare (44966; 1066 x 10), video_transcoding (44974; 68784 x 18), fps_benchmark (44992; 24624 x 43), health_insurance (44993; 22272 x 11), Tallo (45081; 307014 x 20), kegg_metabolic_directed (46288; 53413 x 22), QSAR_Bioconcentration_regression (46586; 779 x 12), heart_failure_clinical_records (46612; 299 x 12), california_house_price (46669; 37951 x 39), college_scorecard (46674; 124699 x 118), ucs_scm_mt (47053; 437 x 15), medicaid-dental-paid-by-state-2018-2024 (47287; 20487 x 13), perfume-prices-europe-2026-10 (48209; 507 x 14), compare_ac_us_air_conditioners_heat_pumps_2026 (48321; 423 x 32)

**p < 10**, 21: liver-disorders (8; 345 x 5), vineyard (192; 52 x 2), quake (209; 2178 x 3), baskball (214; 96 x 4), fishcatch (232; 158 x 7), arsenic-male-bladder (482; 559 x 4), analcatdata_chlamydia (535; 100 x 3), socmob (541; 1156 x 5), transplant (544; 131 x 2), analcatdata_apnea3 (555; 450 x 3), visualizing_ethanol (711; 88 x 2), Brainsize (1093; 40 x 6), FacultySalaries (1096; 50 x 4), pubexpendat (1098; 48 x 7), particulate-matter-ukair-2017 (42207; 394299 x 9), diamonds (42225; 53940 x 9), Goodreads-Computer-Books (43785; 1234 x 8), bengaluru_real_estate_price (46284; 13320 x 7), qsar_aquatic_toxicity (46295; 546 x 8), munich-rent-index-1999 (46772; 3082 x 8), basildon-house-prices-2025 (47247; 1337 x 6)

**Left out**
- over the cap of 3 per collection: analcatdata_hiroshima, analcatdata_wildcat, analcatdata_michiganacc, analcatdata_seropositive, analcatdata_vehicle, analcatdata_election2000, analcatdata_runshoes, Crash, USCrime
- relative: arsenic-* (one of four kept), breastTumor, pm10, cpu, cpu.with.vendor, computer_hardware, nasa_numeric, SMSA, pyrim (same study as triazines), mtp2, kdd_coil_1..7, cps88wages, house_8L, houses, house_prices, all other versions of listed sets
- simulated: elevators, ailerons, delta_elevators, bank*, puma*, pwLinear, pollen, mv, fried, servo, medical_cost, ELE-2, wave_energy, grid stability, Bayesian-network and simulated_* sets, mabbob, Friedman, Feynman, Strogatz, fictional games; origin of the rows not documented, so possibly generated: black_friday, Food_Delivery_Time, Job_Profitability, 3D_Estimation_using_RSSI
- series: stock, wind, treasury, weather, laser, DEE, sulfur, debutanizer, bike sharing, appliances, Beijing air, vineyard_500, geyser, ladata, elusage, electricity loads
- target: fewer than 10 values or classes by description (LEV, hungarian, ICU, EgyptianSkulls, credit, churn ..); censored survival times (pbc, veteran, pharynx, echoMonths, wisconsin, metabric, stroke cost and the survival benchmark); 'class index: none specific' with a column chosen by the converter (sleuth, rabe, chscase, witmer, hutsof99, diggle); no description (Student-Scores, Long, dataset_sales, 30mlday, CD4, UHPC, bkd1kmc1); the target is the sum of inputs (Brazilian_houses) or itself an estimate (kidney)
- text: reviews, news, dialogue, melbourne_airbnb
- first overlap check: 17 names out, some at random, no replacements

**Weak points, by reading the descriptions**
- Rows that are not independent (several rows per object): CPMP, ASP, SAT11 (problem x algorithm), avocado, perfume, medicaid-dental, Tallo, SoilKsatDB, ukair, speed skating, video_transcoding, fps. Random folds then test memory of the object. Where the object is known (instance, site, product, state and code, video, athlete), folds are grouped by object; the object column is then not an input. Where it is not known the set is reported apart.
- Recent uploads by shops or advertisers (perfume, compare_ac, medicaid-dental): source real as far as the description says, not checked elsewhere.
- Same field, other study than a listed set: health_insurance (US household survey, like cps_85_wages), qsar_aquatic_toxicity (like fish toxicity), superconduct, MiamiHousing2016 and the other house prices.
- Hard to say from metadata: yprop_4_1 and mtp are both compound sets of one collection.
- Some will fail the cleaning (too few distinct values, text only, missing values); they are not replaced.

## After download and cleaning (real_more_data.py, data/real_sets/more_clean.json)

64 of the 70 sets remain: 4 wide, 15 with folds by object. Out: Brainsize (N < 40 complete rows), medical_charges (one input left), year (378 MB, limit 200), solar_flare (8 target values), college_scorecard (2), heart_failure (target is the converter's choice; the study's is death). Two files came from the original ARFF with OpenML's published md5, because the parquet copy is missing (bengaluru) or cut off (nyc-taxi). Per-set columns to drop, targets and object columns: `D`, `T`, `G` in real_more_data.py, fixed from the column names and descriptions, before any fit. Targets differ from OpenML's default for CSM (Gross) and GeographicalOriginalofMusic (V117, latitude).

Inner choices of the rivals (lasso's five folds, early stopping) are not grouped by object, for any method.

Runner: `bash real_more_run.sh K HOST`; three shares by set of about 4.8 h each. Tested from an empty clone, an empty home and an empty Python environment. Julia there is 1.13.4 from conda-forge (the download host of julialang.org is refused), 1.13.5 on the first host; SymbolicRegression is 2.7.2 on both.
