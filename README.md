# พยากรณ์ทิศทางและราคาหุ้น KBANK และ ADVANC

โครงงาน CN340: ทำนายทิศทาง (ขึ้น / ไม่ขึ้น) และราคาปลายรอบของหุ้น KBANK และ ADVANC วันละ 2 รอบ ด้วยโมเดลที่ล็อกไว้ก่อนสัปดาห์ส่งจริง
ผลทั้งหมดเป็นงานวิชาการ **ไม่ใช่คำแนะนำการลงทุน**

## ผู้จัดทำ

ชื่อกลุ่ม: **สาดไปสมาซิก**

| ชื่อ | รหัสนักศึกษา | ชื่อใน git | GitHub |
|---|---|---|---|
| นายกิตติกานต์ เมธีกุลสุเมธ | 6710615037 | Kitthikan Metheekulsumet | [hansera1](https://github.com/hansera1) |
| นายปณิธาน ตันตื้อ | 6710615144 | Panithan Tuntue | [panifield](https://github.com/panifield) |
| นายปัณณวิชญ์ สุทธิโมกข์ | 6710685030 | Punnawich Sootthimoke | [Gj-345](https://github.com/Gj-345) |

## 1. โจทย์

ค่าทั้งหมดในตารางอ่านจาก `configs/rules.yaml` (`sessions`, `label`) · เวลาเป็นเวลาไทย (`Asia/Bangkok`)

| รอบ | ทิศทาง | ราคาที่ทาย | จุดตัดข้อมูล | ส่งก่อน |
|---|---|---|---|---|
| เช้า | P(12:30) เทียบ P(10:00) | P(12:30) | 08:30 | 09:00 |
| บ่าย | P(16:30) เทียบ P(14:00) | P(16:30) = ราคาปิดทางการรวม ATC | 12:35 | 13:00 |

- P(10:00) / P(14:00) = ราคาประมูลเปิดของแต่ละภาค · P(12:30) = ราคาซื้อขายล่าสุดก่อน 12:30
- "ไม่ขึ้น" รวมวันที่ราคาเท่าเดิม
- โมเดลใช้เฉพาะข้อมูลที่จบก่อนจุดตัด

## 2. สถานะและโมเดลที่ล็อก

ใช้ส่งจริง 9–13 พ.ย. 2026 (20 คำทาย) · VM รันอัตโนมัติวันละ 2 รอบตั้งแต่ 2 พ.ย. ถึง 15 ธ.ค. 2026 แล้ว**ปิดถาวร** · log ทุกคำทายของ VM อยู่ใน [`results/live_vm/`](results/live_vm/README.md) · ตั้งแต่ 16 ธ.ค. 2026 ไม่มีระบบรันอัตโนมัติ ต้องรันเองตามหัวข้อ 5–8 หรือผ่านหน้าเว็บ (หัวข้อ 13)
โมเดลทุกตัวอยู่ใน repo (`outputs/models/`) รายละเอียดไฟล์ วันที่ฝึก และ sha256 อยู่ใน [`outputs/models/MODELS.md`](outputs/models/MODELS.md)

| ช่อง | โมเดล | ความหมาย |
|---|---|---|
| ทิศทางรอบเช้า | `R4ATC/E12/fd_lr` | Logistic Regression (L2) + bagging 20 ชุด · feature ผลตอบแทน ความผันผวน และ technical indicator รายวัน · ฝึกบนวันที่ราคาเปลี่ยน (ขึ้น/ลง) |
| ทิศทางรอบบ่าย | `R4ATC_UN/E15/mlp` | Multilayer Perceptron (1 ชั้น 14 โหนด) · เป้าหมายขึ้น/ไม่ขึ้น |
| ราคาทั้งสองรอบ | `R4ATC/E9FLAT/aprice_lr` + `pprice_lr` | P(ราคาเท่าราคาอ้างอิง) และ P(สูงกว่า \| ราคาเปลี่ยน) → ราคาอ้างอิง ± 1 ช่องราคาเมื่อโอกาสเกิน 0.5 |
| ช่วงราคา 50% / 80% | `R4ATC/E9/baseline_ud` | quantile ของผลตอบแทนในอดีต วางรอบราคาคาด |

ราคาอ้างอิง P(c): รอบเช้า = ราคาปิดทางการของวันทำการก่อน · รอบบ่าย = ราคาซื้อขายล่าสุด ณ 12:35 · เหตุผลที่เลือกโมเดล: [`results/lock_decision.md`](results/lock_decision.md), [`results/decision_4slots.md`](results/decision_4slots.md)

## 3. ข้อมูลใน repo มีถึงไหน

ตรวจ 15 ธ.ค. 2026: ทุกไฟล์มีครบทุกวันทำการตาม `data/external/calendar.csv` (ไม่มีแถวซ้ำ ไม่มีแถวในวันหยุด) และตรงกับข้อมูลบน VM ทุกแถว

| ข้อมูล | ไฟล์ | ช่วง |
|---|---|---|
| แท่ง 60 นาที (ข้อมูลหลักของ backtest) | `data/raw/yfinance/<หุ้น>_60m.csv` | 24 ต.ค. 2023 – 15 ธ.ค. 2026 |
| แท่งรายวัน | `data/raw/yfinance/<หุ้น>_1d.csv` | 4 ม.ค. 2000 – 15 ธ.ค. 2026 |
| แท่ง 5 / 15 / 30 นาที | `data/raw/yfinance/<หุ้น>_{5m,15m,30m}.csv` | 3 ส.ค. – 15 ธ.ค. 2026 |
| แท่ง 1 นาที | `data/raw/yfinance/<หุ้น>_1m.csv` | 19 ต.ค. – 15 ธ.ค. 2026 |
| วันหยุดตลาด / วัน XD | `data/external/calendar.csv` | วันหยุดถึง 31 ธ.ค. 2027 |
| โมเดลที่ล็อก | `outputs/models/` | ฝึกด้วยข้อมูลถึง 6 พ.ย. 2026 |
| คำทายที่ VM ส่งจริง | `results/live_vm/predictions_public.jsonl` | 126 คำทาย 2 พ.ย. – 15 ธ.ค. 2026 |
| ข้อมูล Settrade | ไม่อยู่ใน repo | ตามข้อตกลงการใช้ข้อมูล |

- yfinance ไม่มีแท่งของวันที่ 2 ม.ค. 2024 ทั้งรายวันและ 60 นาที และวันนี้ยังไม่อยู่ใน `calendar.csv`
- ข้อมูลหลัง 15 ธ.ค. 2026: สคริปต์ทำนายและหน้าเว็บดึงจาก yfinance เองตอนรัน (ต้องต่ออินเทอร์เน็ต) แล้วต่อท้ายไฟล์เดิม · ถ้าใช้ `--no-fetch` จะใช้แค่ข้อมูลในไฟล์
- **รอบบ่ายต้องมีแท่ง 1 นาทีของวันนั้น** (ราคา ณ 12:35 และ feature ภาคเช้า) · ช่วงวันที่ replay ได้ดูตารางในหัวข้อ 8

## 4. ติดตั้ง

ต้องใช้ **Python 3.12** · ทดสอบบน Windows 11 (PowerShell และ Git Bash) เท่านั้น · ระบบส่งจริงรันบน Ubuntu (VM) ด้วยเวอร์ชันแพ็กเกจเดียวกัน แต่การแก้ใน branch นี้ยังไม่ได้ทดสอบบน Linux

```bash
git clone https://github.com/hansera1/CN340-Final-StockPrediction.git
cd CN340-Final-StockPrediction
py -3.12 -m venv .venv               # Linux/macOS: python3.12 -m venv .venv
# เปิดใช้ venv (เลือกตาม terminal)
#   PowerShell:   .venv\Scripts\Activate.ps1
#   Git Bash:     source .venv/Scripts/activate
#   Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

- ไฟล์ `requirements*.txt` ขึ้นต้นด้วย `# -*- coding: utf-8 -*-` เพื่อให้ pip บน Windows อ่านคอมเมนต์ภาษาไทยได้ · ถ้ายังเจอ `UnicodeDecodeError ... 'cp1252'` ให้รัน `export PYTHONUTF8=1` (Git Bash) หรือ `$env:PYTHONUTF8=1` (PowerShell) ก่อน `pip install`
- ผลที่ควรได้บน Windows 11 (15 ธ.ค. 2026): `176 passed, 39 skipped` · test ที่ข้ามคือส่วนที่ต้องใช้ torch / matplotlib / ข้อมูล Settrade (ดูเหตุผลด้วย `python -m pytest -q -rs`)

`requirements.txt` ตรึงเวอร์ชันเท่ากับเครื่องที่ล็อกโมเดล (numpy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1) เพราะไฟล์โมเดลเป็น pickle ต้องเปิดด้วยเวอร์ชันเดียวกัน
งานทดลองใน `experiments/` ใช้ `requirements-experiments.txt` (torch, LightGBM, XGBoost, CatBoost, Optuna, matplotlib) ควรติดตั้งใน venv แยก

## 5. ทำนายทันที (ไม่ต้องมีรหัส Settrade)

```bash
python scripts/05_predict_live.py morning     # รอบเช้า: รันหลัง 08:30 ก่อน 09:00 ของวันทำการ
python scripts/05_predict_live.py afternoon   # รอบบ่าย: รันหลังประมาณ 12:50 ก่อน 13:00
```

- สคริปต์ดึงข้อมูล yfinance ส่วนที่ขาดเอง (ย้อนจนถึงแถวล่าสุดในไฟล์) แล้วทำนายด้วยโมเดลที่ล็อก · ถ้าไม่มี `.env` จะพิมพ์ "ไม่มีรหัส Settrade (.env) → ใช้ yfinance อย่างเดียว" และไม่รอดึงซ้ำ
- รอบเช้าครั้งแรกของวันจะรันงานเก็บข้อมูลตอนเย็น (`00_collect_daily.py`) ให้ก่อน ถ้ายังไม่มีสถานะของวันนั้น จึงอาจใช้เวลาหลายนาที
- วันหยุด / เสาร์–อาทิตย์ สคริปต์จะไม่รัน (ใช้คำสั่งในหัวข้อ 8 แทน)
- **ผลลัพธ์:** `outputs/predictions/<วันที่>_<รอบ>.csv` (ไฟล์ส่ง: ทิศทาง, P(ขึ้น), ราคาคาด, ช่วง 50% / 80%) · `<ไฟล์>_detail.csv` (ราคาอ้างอิง, P(เท่า), P(สูงกว่า), แหล่งข้อมูล, `fallback`) · log ก่อนรู้ผลที่ `outputs/logs/predictions.jsonl`
- **อ่านผล:** `ทิศทาง` = ขึ้น / ไม่ขึ้น · `ราคาคาด` ปัดตามช่องราคาของตลาด · คอลัมน์ `fallback` ว่าง = ใช้โมเดลที่ล็อกครบ ถ้าไม่ว่างจะบอกว่าใช้ทางสำรองขั้นใด

**ข้อจำกัดเมื่อไม่มี Settrade:** ตรวจ 16 ธ.ค. 2026 โดย clone repo ใหม่ที่มีแค่ข้อมูล yfinance แล้ว replay ทุกวันทำการ 9 พ.ย. – 15 ธ.ค. 2026 (100 คำทาย) เทียบกับคำทายที่ VM ส่งจริงใน `results/live_vm/`:

| ค่า | ผล |
|---|---|
| ทิศทาง | ตรงกับที่ VM ส่ง 100/100 |
| ราคาคาด, ช่วงราคา 50% / 80% | ตรงทุกคำทาย |
| P(ขึ้น) | รอบบ่ายเท่ากันทุกค่า · รอบเช้าต่างสูงสุด 0.0086 (เฉลี่ย 0.0014) เพราะประวัติราคารายวันก่อนปี 2026 ของ yfinance ต่างจาก Settrade |

- คำทาย 2–6 พ.ย. (สัปดาห์ซ้อมบน VM) replay ไม่ตรง เพราะตอนนั้น VM ยังใช้โมเดลชุดซ้อม `E12-fd_lr-202611010023` ทั้งสองรอบ ก่อนล็อกชุดปัจจุบันวันที่ 6–7 พ.ย.

- ราคารายวันของ yfinance ปี 2026 ตรงกับ Settrade ทุกวัน · วันที่ yfinance ให้ volume 0 (ราคาเสียในปี 2024–25) ถูกตัดทิ้ง
- yfinance แท่ง 1 นาทีช้า 15–20 นาที รอบบ่ายจึงต้องรันหลังประมาณ 12:50 ไม่งั้นจะไม่มีแท่งของวันนี้ (สคริปต์พิมพ์คำเตือน) · โมเดลยังใช้เฉพาะแท่งที่จบก่อน 12:35 จึงไม่เห็นอนาคต
- ตาราง replay ข้างต้นใช้แท่ง 1 นาทีที่เก็บครบแล้ว จึงไม่ได้วัดผลของความหน่วงนี้

## 6. ทำนายด้วย Settrade (ถ้ามีรหัส)

```bash
cp .env.example .env          # แล้วกรอก SETTRADE_APP_ID / SECRET / CODE / BROKER_ID (ห้าม commit .env)
python scripts/00_fetch_settrade.py --interval 1d    # ประวัติรายวัน (API เก็บประมาณ 3 ปี)
python scripts/05_predict_live.py morning
```

เมื่อมี `data/raw/settrade/<หุ้น>_1d.csv` ระบบจะใช้ Settrade เป็นแหล่งหลักเหมือนตอนส่งจริง · ขอบเขตการย้อนหลังของ API มาจากเอกสารใน `scripts/00_fetch_settrade.py` (ตรวจ 29 ต.ค. 2026) และไม่ได้ทดสอบซ้ำใน branch นี้ · รหัสเดียวกัน login พร้อมกันหลายเครื่องจะตัด session ของอีกเครื่อง

## 7. ให้คะแนนหลังรู้ผล

```bash
python scripts/06_score_live.py                                               # log ส่งจริง outputs/logs/predictions.jsonl
python scripts/06_score_live.py --log outputs/logs/dryrun/predictions.jsonl   # ผล replay (หัวข้อ 8)
python scripts/06_score_live.py --log results/live_vm/predictions_public.jsonl # คำทายที่ VM ส่งจริงทั้งหมด
```

- **ทิศทาง:** คอลัมน์ `acc_up_notup` = วันที่ราคาเท่าเดิมนับเป็น "ไม่ขึ้น" (ทาย "ไม่ขึ้น" แล้วราคาเท่าเดิม = ถูก)
- **ราคา:** `mae_point` / `rmse_point` = ราคาคาดเทียบราคาปลายรอบจริง (บาท) · `mae_pc` / `rmse_pc` = baseline ที่ใช้ราคาอ้างอิงเป็นราคาคาด
- ผลอยู่ใน `outputs/reports/live_scored.csv`, `live_summary.csv`, `live_direction_rules.csv`

## 8. ทำซ้ำผลวันส่งจริง (9–13 พ.ย. 2026)

```bash
python scripts/05_predict_live.py morning   --date 2026-11-13 --now "2026-11-13 08:30" --no-fetch
python scripts/05_predict_live.py afternoon --date 2026-11-13 --now "2026-11-13 12:35" --no-fetch
python scripts/06_score_live.py --log outputs/logs/dryrun/predictions.jsonl
```

เปลี่ยนวันที่เป็น 2026-11-09 ถึง 2026-11-13 ได้ (รันครบ 10 รอบก่อนให้คะแนน) · `--now` = จำลองเวลา ผลเขียนแยกที่ `outputs/logs/dryrun/` และ `outputs/predictions/dryrun/` และไม่ส่งข้อความแจ้งเตือน

ผลที่ควรได้เมื่อรันครบ 10 รอบ: ถูก 12/20 (เช้า 5/10 · บ่าย 7/10) · RMSE ราคา เช้า 3.755 · บ่าย 0.894 บาท
เมื่อมีข้อมูล Settrade ชุดเดียวกับ VM ทุกค่าใน log ตรงกับที่ส่งจริง · เมื่อไม่มี Settrade ทิศทาง ราคา และคะแนนเท่าเดิม ต่างเฉพาะ P(ขึ้น) รอบเช้าไม่เกิน 0.0086
วันอื่นตั้งแต่ 9 พ.ย. ถึง 15 ธ.ค. 2026 ใช้คำสั่งเดียวกัน เปลี่ยน `--date` และ `--now` (ต้องใส่ทั้งสองตัว ถ้าใส่แค่ `--now` สคริปต์จะทายให้วันนี้) แล้วเทียบกับ `results/live_vm/predictions_public.jsonl`

ตัวอย่างวันอื่นที่เทียบกับคำทายของ VM ได้:

```bash
python scripts/05_predict_live.py morning   --date 2026-12-11 --now "2026-12-11 08:30" --no-fetch
python scripts/05_predict_live.py afternoon --date 2026-12-11 --now "2026-12-11 12:35" --no-fetch
```

**วันที่ replay ได้ด้วยข้อมูลใน repo** (`--no-fetch`):

| ช่วงวันที่ | ผล |
|---|---|
| 9 พ.ย. – 15 ธ.ค. 2026 | รันได้ทั้งสองรอบ และตรงกับคำทายที่ VM ส่งจริงใน `results/live_vm/` · **เหมาะที่สุดสำหรับตรวจงาน** |
| 19 ต.ค. – 8 พ.ย. 2026 | รันได้ทั้งสองรอบ ข้อมูลครบ · 2–6 พ.ย. จะไม่ตรงกับ VM เพราะ VM ยังใช้โมเดลชุดซ้อม (หัวข้อ 5) |
| ก่อน 19 ต.ค. 2026 | รอบเช้ารันได้ปกติ · รอบบ่ายรันได้แต่เข้าทางสำรอง เพราะไม่มีแท่ง 1 นาทีของวันนั้น (ใช้ราคาปิดแท่ง 60m ล่าสุดแทนราคา ณ 12:35 · คอลัมน์ `fallback` บอกเหตุผล) |
| หลัง 15 ธ.ค. 2026 | ต้องเอา `--no-fetch` ออกให้สคริปต์ดึงข้อมูลจาก yfinance ก่อน · แท่ง 1 นาทีดึงย้อนหลังได้ประมาณ 8 วันทำการ วันที่เก่ากว่านั้นรอบบ่ายจะเข้าทางสำรอง |

ข้อควรระวัง:

- **วันก่อน 7 พ.ย. 2026 อยู่ในข้อมูลที่ใช้ฝึกโมเดล** (โมเดลฝึกด้วยข้อมูลถึง 6 พ.ย. · ดู [`outputs/models/MODELS.md`](outputs/models/MODELS.md)) replay ได้แต่ไม่ใช่การทดสอบนอกตัวอย่าง · ถ้าจะวัดความแม่นยำให้ใช้วันตั้งแต่ 9 พ.ย. 2026 ขึ้นไป
- **`--date` ไม่ตรวจวันหยุด:** ถ้าใส่วันหยุดตลาด เช่น 16 ธ.ค. 2026 สคริปต์ยังทำนายให้ แต่ไม่มีผลจริงให้เทียบ ให้เลือกเฉพาะวันทำการตาม `data/external/calendar.csv`

## 9. ผลลัพธ์

| เรื่อง | ผล | ไฟล์ |
|---|---|---|
| ส่งจริง 9–13 พ.ย. | ทิศทางถูก 12/20 เท่ากับการทาย "ไม่ขึ้น" ทุกรอบ · รอบบ่าย P(ขึ้น) อยู่ระหว่าง 0.33–0.35 จึงทาย "ไม่ขึ้น" ทุกรอบ · ราคาคาดทั้ง 20 รอบเท่ากับราคาอ้างอิง P(c) พอดี RMSE 3.755 / 0.894 บาท (เช้า / บ่าย) จึงเท่ากับการใช้ราคาอ้างอิงเฉย ๆ | คำนวณซ้ำได้ด้วยหัวข้อ 8 · [`results/live_vm/`](results/live_vm/README.md) |
| VM ส่งจริงทั้งหมด 2 พ.ย. – 15 ธ.ค. | 118 คำทายที่รู้ผล (ไม่นับ 8 คำทายในวันหยุด 7 และ 10 ธ.ค. ที่ VM ยังใช้ปฏิทินเก่า) · ทิศทางถูก 55.1% · MAE ราคา 1.99 บาท · ช่วง 50% / 80% ครอบราคาจริง 63% / 83% | `python scripts/06_score_live.py --log results/live_vm/predictions_public.jsonl` |
| ทิศทาง walk-forward (23 เม.ย. 2024 – 12 ต.ค. 2026) | เช้า 51.7% เทียบทาย "ไม่ขึ้น" 56.9% · บ่าย 65.5% เทียบ 65.4% · ยังไม่ชนะ baseline | [`results/e16_report.md`](results/e16_report.md), [`results/decision_4slots.md`](results/decision_4slots.md) |
| ราคา walk-forward | RMSE เช้า 3.083 เทียบใช้ราคาอ้างอิง 3.073 · บ่าย 1.830 เทียบ 1.817 · ต่างกันไม่มีนัยสำคัญ (CI 99.7%) | [`results/e22_report.md`](results/e22_report.md) |
| การเงิน (ซื้อเมื่อทายขึ้น) | ไม่คิดค่าธรรมเนียม XIRR 6.9% · คิดค่าธรรมเนียม 0.168% ต่อขา XIRR −18.4% · ซื้อแล้วถือ 39.0% | [`results/financial/metrics.csv`](results/financial/metrics.csv) |
| การทดลองทั้งหมด | ไม่มีแบบใดผ่านเกณฑ์จนต้องเปลี่ยนโมเดลที่ล็อก | [`results/README.md`](results/README.md) |

## 10. ป้องกันการเห็นอนาคต และการทดสอบ

1. **feature ใช้แค่ข้อมูลก่อนจุดตัด:** แท่งที่ `bar_end` เกินจุดตัดไม่ถูกใช้ ทั้งตอนทดลองและวันจริง (`tests/test_no_leakage.py`)
2. **ทดลองกับวันจริงใช้โค้ดเดียวกัน:** `assemble_dataset()` ตัวเดียว และมี test ตรวจว่าได้ค่าเท่ากัน
3. **แบ่งตามเวลาเท่านั้น:** walk-forward ฝึกขั้นต่ำ 120 วัน ทดสอบทีละ 5 วัน · holdout 10 วันท้ายใช้ครั้งเดียวหลังล็อก
4. **เกณฑ์เขียนก่อนรัน:** ทุกการทดลองมี `results/eNN_preregistration.md` ที่ commit ก่อนรัน
5. **เทียบโมเดลด้วย block bootstrap รายวัน:** ไม่ใช้ binomial เทียบ 50%
6. **มีทางสำรองเสมอ:** ข้อมูลไม่ครบหรือโมเดลล้ม → ไล่ทางสำรองและบันทึกเหตุผลใน `fallback_reason` · log ก่อนรู้ผล (`predictions.jsonl`) ห้ามแก้

```bash
python -m pytest -q          # test ที่ต้องใช้ torch / matplotlib / ข้อมูล Settrade จะข้ามพร้อมเหตุผล
```

## 11. โครงสร้างโฟลเดอร์

```
configs/            rules.yaml (เวลา นิยามราคา โมเดลที่ใช้ส่ง) · experiments.yaml · feature_dictionary.csv
data/raw/yfinance/  แท่ง KBANK / ADVANC จาก yfinance (1m, 5m, 15m, 30m, 60m, 1d)
data/raw/settrade/  ข้อมูล Settrade (ไม่อยู่ใน repo · สร้างเองด้วย 00_fetch_settrade.py)
data/external/      calendar.csv (วันหยุด วัน XD)
src/forecast/       โค้ดหลัก: data/ labels/ features/ models/ evaluation/ live/
web/                เว็บแอป (FastAPI backend + หน้า Dashboard ใน web/static/)
scripts/            ระบบวันจริง เรียงตามเลข 00 (ดึงข้อมูล) → 05 (ทำนาย) → 06 (ให้คะแนน) → 08 (ตรวจความพร้อม) → 14 · run_web.sh (เปิดเว็บ)
experiments/        การทดลองทุกรอบ · ดู experiments/README.md
results/            เกณฑ์ ผล และข้อสรุปของทุกการทดลอง · ดู results/README.md · live_vm/ = คำทายที่ VM ส่งจริง
outputs/models/     โมเดลที่ล็อก · ดู outputs/models/MODELS.md · ไฟล์อื่นใน outputs/ สร้างตอนรัน
tests/              pytest
docs/               คู่มือ (01–08), live_runbook.md, vm_setup.md, reports/ (PDF รอบ 2–7), slides/, archive/
```

## 12. ข้อจำกัดและความเสี่ยงที่รู้

- **yfinance หน่วง 15–20 นาที:** รอบบ่ายที่ไม่มี Settrade ต้องรันหลังประมาณ 12:50 (หัวข้อ 5)
- **ข้อมูล Settrade ไม่อยู่ใน repo:** ตามข้อตกลงการใช้ข้อมูล · โมเดลรอบเช้าฝึกด้วยราคารายวันของ Settrade
- **ปันผลวัน XD:** backtest ราคาไม่ได้หักปันผล แต่ระบบจริงหัก (วัน XD 11 แถวคิดเป็น 7.45% ของค่าคลาดกำลังสองของโมเดลราคารอบเช้า · [`results/e27_report.md`](results/e27_report.md))
- **ข้อมูลใน repo จบที่ 15 ธ.ค. 2026 และไม่มี VM อัปเดตให้แล้ว:** สคริปต์ดึงส่วนที่ขาดเองตอนรัน (ต้องต่ออินเทอร์เน็ต) · ดูหัวข้อ 3
- **`tests/test_e13.py::test_live_path_f5_equals_backtest` ไม่ผ่านเมื่อมีข้อมูล Settrade ในเครื่อง:** ราคา KBANK วันที่ 19 พ.ย. 2026 ของ Settrade กับ yfinance ต่างกัน · เครื่องที่ไม่มี Settrade จะข้าม test นี้
- **วันหยุดตลาด:** `data/external/calendar.csv` มีวันหยุดถึงสิ้นปี 2027 (ถึง ต.ค. 2026 สร้างจากวันที่ไม่มีแท่ง Settrade · หลังจากนั้นจากปฏิทินทางการของตลาดหลักทรัพย์ ดูคอลัมน์ `source`) · ถ้าตลาดประกาศวันหยุดเพิ่ม ต้องเพิ่มเอง

## 13. ใช้งานผ่านหน้าเว็บ (Web Dashboard)

ติดตั้งแพ็กเกจเพิ่มเติมสำหรับเว็บ (ใช้เวอร์ชันเดียวกับ `requirements-live.txt` + FastAPI / Uvicorn):

```bash
pip install -r requirements-web.txt
```

เปิดเซิร์ฟเวอร์จากโฟลเดอร์โปรเจกต์:

```bash
# Linux / macOS
./scripts/run_web.sh

# Windows (PowerShell / Git Bash)
python -m uvicorn web.app:app --host 127.0.0.1 --port 8000

# หรือรันผ่าน uvicorn โดยตรง (Linux / macOS)
.venv/bin/uvicorn web.app:app --host 127.0.0.1 --port 8000

# เปลี่ยนพอร์ตหรือเปิดให้เครื่องอื่นในวง LAN เข้าดูได้
HOST=0.0.0.0 PORT=8080 ./scripts/run_web.sh
```

เปิดเบราว์เซอร์ไปที่:

- `http://127.0.0.1:8000` — หน้า Dashboard (ภาพรวม & จำลองคำทาย Preview/Replay, กราฟแท่งเทียน, ประวัติ & คะแนน, ตรวจความพร้อม & อัปเดตข้อมูล)
- `http://127.0.0.1:8000/docs` — หน้าทดสอบ API (FastAPI)

แต่ละแท็บอ่านข้อมูลจากที่ไหน:

| ส่วนในเว็บ | อ่านจาก |
|---|---|
| คำทายส่งจริงล่าสุด | คำทายสุดท้ายของ VM (15 ธ.ค. 2026 รอบบ่าย) จาก `results/live_vm/predictions_public.jsonl` |
| จำลอง / คำนวณคำทาย | รันโมเดลที่ล็อกกับวันที่และรอบที่เลือก · ติ๊ก "บันทึกลง dryrun log" เพื่อเก็บลง `outputs/logs/dryrun/predictions.jsonl` ไม่ติ๊ก = แสดงผลอย่างเดียว |
| ประวัติ: Log ส่งจริงจาก VM | คำทายของ VM ทั้งหมด ให้คะแนนเทียบราคาจริงใน `data/raw/` · ไม่แสดงคำทายในวันหยุดตลาด |
| ประวัติ: Dryrun / Replay | ผลที่จำลองแล้วบันทึกไว้ในเครื่องตัวเอง |
| สรุป Walk-Forward และ Backtest | `results/decision_4slots.csv` และ `results/financial/metrics.csv` · มีกล่อง "คำย่อในตาราง" อธิบายชื่อโมเดล |
| ความพร้อมระบบ & ข้อมูล | ตรวจเวลา `.env` ไฟล์โมเดล และข้อมูลล่าสุด · ปุ่มดึงข้อมูลต่อท้ายไฟล์ใน `data/raw/` |

ข้อควรระวัง:

- ปุ่ม **คำนวณคำทาย** ไม่เขียนทับ log ส่งจริง และไม่ส่งข้อความ Telegram · replay วันในอดีตแบบไม่ต่ออินเทอร์เน็ต ให้เอาติ๊ก "ดึงข้อมูล yfinance ล่าสุดก่อนทำนาย" ออก (เท่ากับ `--no-fetch`)
- แท็บ **ความพร้อมระบบ** บนเครื่องที่ไม่ได้รันงานตอนเย็น (`00_collect_daily.py`): "ร่างรอบเช้า" เป็น FAIL และ "β ชั้น 2 รอบบ่าย" เป็น WARN ถือเป็นปกติ ไม่กระทบการทำนาย (รอบเช้าครั้งแรกของวันรันงานนี้ให้เอง · หัวข้อ 5)
- ถ้า `.env` มี `NOTIFY_TELEGRAM_*` การทำนายสด (หัวข้อ 5) และ `00_collect_daily.py` จะส่งข้อความเข้ากลุ่ม Telegram
- ปุ่มดึงข้อมูล Settrade จะ login ด้วยรหัสใน `.env` · รหัสเดียวกัน login พร้อมกันหลายเครื่องจะตัด session ของอีกเครื่อง (`Status[Kicked]` / `U-102`)
- ถ้าเครื่องมีสำเนา log เต็มจาก VM ที่ `outputs/vm_final/outputs/logs/predictions.jsonl` (ไม่อยู่ใน repo) เว็บจะใช้ไฟล์นั้นแทนฉบับใน `results/live_vm/` · ผลเท่ากันทุกค่า

ทดสอบส่วนเว็บด้วย `python -m pytest tests/test_web.py -q`
