# ดัชนีงานทดลอง (`experiments/`)

ไฟล์ในโฟลเดอร์นี้คือการทดลองและรายงานของทุกรอบ **ไม่อยู่ในเส้นทางทำนายจริง** (เส้นทางทำนายคือ `scripts/05_predict_live.py` + `src/forecast/live/`)
เลขหน้าชื่อไฟล์คือลำดับที่สร้างและลำดับที่ควรรัน (ไฟล์เลขสูงมักอ่านผลของไฟล์เลขต่ำ) ส่วนรหัสการทดลอง (E0–E28) อยู่ในชื่อไฟล์หรือ docstring

- เกณฑ์ของแต่ละการทดลองเขียนและ commit ก่อนรันใน `results/eNN_preregistration.md` · ผลอยู่ใน `results/eNN_report.md` และ `results/eNN/` · สรุปทั้งหมดใน [`results/README.md`](../results/README.md)
- การทดลองรอบ 1–3 (E0–E12, EZOO, E9FLAT) ตั้งค่าใน `configs/experiments.yaml` และรันด้วย `03_run_experiment.py` · รายงาน PDF ของรอบ 2–7 อยู่ใน `docs/reports/`
- dependency ของงานทดลอง: `pip install -r requirements-experiments.txt` (torch, LightGBM, XGBoost, CatBoost, Optuna, matplotlib) · หลายไฟล์ต้องมีข้อมูล Settrade ซึ่งไม่อยู่ใน repo
- holdout (10 วันท้ายก่อน 14 ต.ค. 2026) ใช้ได้ครั้งเดียวหลังล็อกวิธี และใช้ไปแล้ว (`14_score_holdout.py`) · อย่ารันซ้ำเพื่อเลือกโมเดล

## เลขซ้ำ: `25_`, `26_`, `38_`

มีอย่างละ 2 ไฟล์ซึ่งเป็นคนละงานที่สร้างในช่วงเดียวกัน **ไม่เปลี่ยนชื่อ** เพราะ preregistration, report และ docstring ของไฟล์อื่นอ้างชื่อเดิม (และเวลา commit ของเอกสารเหล่านั้นเป็นหลักฐานว่าลงทะเบียนก่อนรัน)

| เลข | ไฟล์ | งาน |
|---|---|---|
| 25 | `25_1m_scalogram_demo.py` | สมาชิกกลุ่ม: ตัวอย่างภาพ scalogram จากแท่ง 1 นาที (ต้นแบบของ E19) |
| 25 | `25_roc_confusion.py` | ROC และ confusion matrix ของโมเดลรอบเช้าที่ล็อก (E12 `fd_lr`) |
| 26 | `26_cutoff_1235.py` | ย้ายจุดตัดบ่าย 12:15 → 12:35 แล้วรันโมเดลที่ล็อกบน walk-forward เดิม (ชุด `C1235`) |
| 26 | `26_train_1m_cnn.py` | สมาชิกกลุ่ม: ฝึก CNN บนภาพ 1 นาที (ต้นแบบของ E19) |
| 38 | `38_e14_cprime.py` | E14 / E17a ส่วนเพิ่ม: C′, C-adv, PR-C′ |
| 38 | `38_e18b_gap_shift.py` | E18b: เลื่อนราคาอ้างอิงรอบเช้าด้วยค่าทาย overnight gap |

## ตารางไฟล์

**ใช้ในระบบจริง** = ผลของไฟล์นี้กำหนดโมเดล ค่าตั้ง หรือจุดตัดที่ระบบทำนายใช้ (`configs/rules.yaml → live`, `sessions`)

| ไฟล์ | การทดลอง | เนื้อหา | เกณฑ์ / ผล | ใช้ในระบบจริง |
|---|---|---|---|---|
| `03_run_experiment.py` | E0–E12, EZOO, E9FLAT | ตัวรันกลางตาม `configs/experiments.yaml` · walk-forward + block bootstrap | `results/experiments/` | ✅ ฝึกโมเดลที่ล็อกด้วยสเปกเดียวกัน |
| `08_make_report.py` | รอบ 1 | รายงาน PDF รอบ 1 | – | – |
| `09_score_round2.py` | รอบ 2, E10 | ตัวชี้วัดรอบ 2 จากผลทำนายที่มี | `docs/reports/report_round2.pdf` | – |
| `10_make_report_round2.py` | รอบ 2 | รายงาน PDF รอบ 2 | `docs/reports/report_round2.pdf` | – |
| `11_score_flat.py` | E9FLAT | คะแนนโมเดลวันนิ่ง (ใช้กับกฎราคา) | `docs/reports/report_round2.pdf` | ✅ โมเดลราคา `E9FLAT/aprice_lr`, `pprice_lr` |
| `12_score_e12.py` | E12 | ชุด feature × LR / RF / XGB / MLP | `results/lock_decision.md` | ✅ โมเดลทิศทางรอบเช้า `E12/fd_lr` |
| `13_wavelet_coherence.py` | A1 / A2 | ความสัมพันธ์ย่านความถี่สูง (รายงานเท่านั้น) | `results/a1/`, `results/a2/` | – |
| `14_score_holdout.py` | holdout | คะแนน holdout ของโมเดลที่ล็อก (รันครั้งเดียว) | `results/holdout/` | ✅ ยืนยันหลังล็อก |
| `15_e11_pilot.py` | E11 | pilot ResNet18 บนภาพจากแท่ง 5 นาที | `docs/reports/report_round3.pdf` | – |
| `16_make_report_round3.py` | รอบ 3 | รายงาน PDF รอบ 3 | `docs/reports/report_round3.pdf` | – |
| `17_label_variants.py` | รอบ 4 | รันโมเดลที่ล็อกด้วยนิยามป้ายใหม่ (ราคาปิดทางการ / ATC) | `results/round4/` | ✅ ป้ายแบบ ATC (`label.price_1630`) |
| `18_score_round4.py` | รอบ 4 | คะแนนรอบ 4 (P(c) แบบใหม่, 3 คำตอบ, ATC) | `results/round4/` | ✅ `label.p_ref_morning` |
| `19_t5_xd.py` | T5 | ผลของวัน XD (รายงาน) | `results/round4/` | – |
| `20_make_report_round4.py` | รอบ 4 | รายงาน PDF รอบ 4 | `docs/reports/report_round4.pdf` | – |
| `21_e13_stage2.py` | E13 | ชั้น 2 ปรับทิศทางรอบบ่ายด้วยแท่ง 5 นาที | `results/e13_preregistration.md`, `results/e13/` | รันเงาเท่านั้น (`live.stage2.mode: shadow`) |
| `22_b_decimal_price.py` | รอบ 5 ข้อ B | ราคาไม่ปัดช่อง (เตรียมไว้ ไม่ได้เปิด) | `results/round5/` | – |
| `23_make_report_round5.py` | รอบ 5 | รายงาน PDF รอบ 5 | `docs/reports/report_round5.pdf` | – |
| `24_make_report_ops.py` | งาน 9 | รายงานระบบรันจริงและเครื่องสำรอง | `docs/reports/report_round5_ops.pdf` | – |
| `25_1m_scalogram_demo.py` | E19 (ต้นแบบ) | ดูตารางเลขซ้ำ | – | – |
| `25_roc_confusion.py` | E12 | ดูตารางเลขซ้ำ | `results/roc/` | – |
| `26_cutoff_1235.py` | จุดตัดบ่าย | ดูตารางเลขซ้ำ | `results/cutoff_1235/` | ✅ จุดตัดบ่าย 12:35 |
| `26_train_1m_cnn.py` | E19 (ต้นแบบ) | ดูตารางเลขซ้ำ | – | – |
| `27_e19_1m_scalogram.py` | E19 | นับวันที่มีแท่ง 1 นาทีครบ + สร้างภาพ | `results/e19_report.md` | – |
| `28_e19_train.py` | E19 | CNN บนภาพ 1 นาที (สำรวจ) | `results/e19_report.md` | – |
| `29_morning_cutoff_0830.py` | จุดตัดเช้า | ย้ายจุดตัดเช้า 09:15 → 08:30 โดย dataset ไม่เปลี่ยน | `results/lock_decision.md` | ✅ จุดตัดเช้า 08:30 |
| `30_e16_up_notup.py` | E16 | เป้าหมายขึ้น/ไม่ขึ้น | `results/e16_report.md` | – (ไม่ผ่าน คง A-ud) |
| `31_e14_finetune.py` | E14 | pretrain → fine-tune (D, D+C) | `results/e14_report.md` | – |
| `32_e17a_price.py` | E17a | pretrain → fine-tune กับโมเดลราคา | `results/e17a_report.md` | – |
| `33_e15_models.py` | E15 (+ engine ของ E17b) | หลายโมเดล + Optuna + ensemble | `results/e15_report.md` | ✅ โมเดลทิศทางรอบบ่าย `E15/mlp` |
| `34_e17b_price_models.py` | E17b | วิธีของ E15 กับโมเดลราคา | `results/e17b_report.md` | – |
| `35_decision_4slots.py` | รอบ 7 ข้อ 9 | ตัดสินแยก 4 ช่องตาม `results/decision_rules.md` | `results/decision_4slots.md` | ✅ ยืนยันโมเดลทั้ง 4 ช่อง |
| `36_e18_fetch.py` | E18 | ดึงข้อมูลตลาดต่างประเทศ | `results/e18_data_validation.md` | – |
| `37_e18_overnight.py` | E18 | feature ตลาดต่างประเทศรอบเช้า | `results/e18_report.md` | – |
| `38_e14_cprime.py` | E14 / E17a | ดูตารางเลขซ้ำ | `results/e14_report.md`, `results/e17a_report.md` | – |
| `38_e18b_gap_shift.py` | E18b | ดูตารางเลขซ้ำ | `results/e18b_report.md` | – |
| `39_decision_cprime.py` | รอบ 7 ข้อ 9 | ตัดสินตัวแทน C′ / C-adv / PR-C′ | `results/decision_4slots.md` | – |
| `40_e19_compare.py` | E19 | เทียบภาพ 5 นาทีกับ 1 นาที (สำรวจ) | `results/e19_report.md` | – |
| `41_make_report_round7.py` | รอบ 7 | รายงาน PDF รอบ 7 | `docs/reports/report_round7.pdf` | – |
| `42_overfit_audit.py` | overfit | ตรวจ overfit และ PBO ทั้งโครงการ | `results/overfit_report.md` | – |
| `43_e20_antioverfit.py` | E20 | แก้ overfit ทุกกลุ่ม รวม CNN 17 แบบ (`--part`) | `results/e20_report.md` | – |
| `44_e21_ablation.py` | E21 | ablation: baseline → ตาราง → 1D-CNN → scalogram → fusion | `results/e21_report.md` | – |
| `45_morning_daily_wf.py` | E16 (ส่วนเพิ่ม) | รอบเช้าแบบฝึกใหม่รายวัน (รายงาน) | `results/e16_morning_daily/` | – |
| `46_regime_auc.py` | – | AUC และความแม่นตามสภาวะรายสัปดาห์ (รายงาน) | `results/e16_regime/` | – |
| `47_e22_shrink_k.py` | E22 | หดราคาทายเข้าหาราคาอ้างอิง | `results/e22_report.md` | – |
| `48_e23_skip_fx.py` | E23 | CNN+ANN + skip ราคาอ้างอิง + feature ต่างประเทศ | `results/e23_report.md` | – |
| `49_e23b_1m.py` | E23b | โมเดล E23 บนภาพ 1 นาที (สำรวจ) | `results/e23b_report.md` | – |
| `50_e23c_5m.py` | E23c | โมเดล E23 บนภาพ 5 นาที (สำรวจ) | `results/e23c_report.md` | – |
| `51_e24_two_step.py` | E24 | โมเดลราคา 2 ขั้น | `results/e24_report.md` | – |
| `52_e25_all_flat.py` | E25 | ทดสอบซ้ำโมเดลราคาด้วยนิยามราคานิ่งใหม่ | `results/e25_report.md` | – |
| `53_e26_features.py` | E26 | feature ใหม่ F1–F3 | `results/e26_report.md` | – |
| `54_e27_gap_analysis.py` | E27 | วิเคราะห์การทาย gap | `results/e27_report.md` | – |
| `55_e27_xd_check.py` | E27 | แยกวัน XD ออกจากผลรวม | `results/e27_report.md` | – |
| `56_e28_disjoint_finetune.py` | E28 | pretrain แล้ว fine-tune แยกเช้า/บ่าย | `results/e28_report.md` | – |
| `60_make_slides.py` | สไลด์ | รวมตัวเลขทุกตัวของสไลด์ฉบับสุดท้าย | `docs/slides/` | – |
| `61_financial_eval.py` | การเงิน | XIRR และ Sharpe ของสัญญาณทิศทาง | `results/financial_preregistration.md`, `results/financial/` | – |
| `_setup.py` | – | ให้ไฟล์ในโฟลเดอร์นี้ import แพ็กเกจ `forecast` จาก `src/` ได้ | – | – |
