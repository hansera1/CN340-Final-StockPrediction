# พยากรณ์ทิศทางและราคาหุ้น KBANK และ ADVANC

โครงงาน CN340: ทำนายทิศทาง (ขึ้น / ไม่ขึ้น) และราคาปลายรอบของหุ้น KBANK และ ADVANC วันละ 2 รอบ ด้วยโมเดลที่ล็อกไว้ก่อนสัปดาห์ส่งจริง
ผลทั้งหมดเป็นงานวิชาการ **ไม่ใช่คำแนะนำการลงทุน**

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

ใช้ส่งจริง 9–13 พ.ย. 2026 (20 คำทาย) และ VM ยังรันต่อเนื่อง (log ล่าสุดวันที่ 4 ธ.ค. 2026 ณ วันที่เขียน)
โมเดลทุกตัวอยู่ใน repo (`outputs/models/`) รายละเอียดไฟล์ วันที่ฝึก และ sha256 อยู่ใน [`outputs/models/MODELS.md`](outputs/models/MODELS.md)

| ช่อง | โมเดล | ความหมาย |
|---|---|---|
| ทิศทางรอบเช้า | `R4ATC/E12/fd_lr` | Logistic Regression (L2) + bagging 20 ชุด · feature ผลตอบแทน ความผันผวน และ technical indicator รายวัน · ฝึกบนวันที่ราคาเปลี่ยน (ขึ้น/ลง) |
| ทิศทางรอบบ่าย | `R4ATC_UN/E15/mlp` | Multilayer Perceptron (1 ชั้น 14 โหนด) · เป้าหมายขึ้น/ไม่ขึ้น |
| ราคาทั้งสองรอบ | `R4ATC/E9FLAT/aprice_lr` + `pprice_lr` | P(ราคาเท่าราคาอ้างอิง) และ P(สูงกว่า \| ราคาเปลี่ยน) → ราคาอ้างอิง ± 1 ช่องราคาเมื่อโอกาสเกิน 0.5 |
| ช่วงราคา 50% / 80% | `R4ATC/E9/baseline_ud` | quantile ของผลตอบแทนในอดีต วางรอบราคาคาด |

ราคาอ้างอิง P(c): รอบเช้า = ราคาปิดทางการของวันทำการก่อน · รอบบ่าย = ราคาซื้อขายล่าสุด ณ 12:35 · เหตุผลที่เลือกโมเดล: [`results/lock_decision.md`](results/lock_decision.md), [`results/decision_4slots.md`](results/decision_4slots.md)

## 3. ติดตั้ง

ต้องใช้ **Python 3.12** · ทดสอบบน Windows 11 (PowerShell และ Git Bash) เท่านั้น · ระบบส่งจริงรันบน Ubuntu (VM) ด้วยเวอร์ชันแพ็กเกจเดียวกัน แต่การแก้ใน branch นี้ยังไม่ได้ทดสอบบน Linux

```bash
git clone https://github.com/hansera1/CN340-Final-StockPrediction.git
cd CN340-Final-StockPrediction
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

`requirements.txt` ตรึงเวอร์ชันเท่ากับเครื่องที่ล็อกโมเดล (numpy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1) เพราะไฟล์โมเดลเป็น pickle ต้องเปิดด้วยเวอร์ชันเดียวกัน
งานทดลองใน `experiments/` ใช้ `requirements-experiments.txt` (torch, LightGBM, XGBoost, CatBoost, Optuna, matplotlib) ควรติดตั้งใน venv แยก

## 4. ทำนายทันที (ไม่ต้องมีรหัส Settrade)

```bash
python scripts/05_predict_live.py morning     # รอบเช้า: รันหลัง 08:30 ก่อน 09:00 ของวันทำการ
python scripts/05_predict_live.py afternoon   # รอบบ่าย: รันหลังประมาณ 12:50 ก่อน 13:00
```

- สคริปต์ดึงข้อมูล yfinance ส่วนที่ขาดเอง (ย้อนจนถึงแถวล่าสุดในไฟล์) แล้วทำนายด้วยโมเดลที่ล็อก · ถ้าไม่มี `.env` จะพิมพ์ "ไม่มีรหัส Settrade (.env) → ใช้ yfinance อย่างเดียว" และไม่รอดึงซ้ำ
- รอบเช้าครั้งแรกของวันจะรันงานเก็บข้อมูลตอนเย็น (`00_collect_daily.py`) ให้ก่อน ถ้ายังไม่มีสถานะของวันนั้น จึงอาจใช้เวลาหลายนาที
- วันหยุด / เสาร์–อาทิตย์ สคริปต์จะไม่รัน (ใช้คำสั่งในหัวข้อ 7 แทน)
- **ผลลัพธ์:** `outputs/predictions/<วันที่>_<รอบ>.csv` (ไฟล์ส่ง: ทิศทาง, P(ขึ้น), ราคาคาด, ช่วง 50% / 80%) · `<ไฟล์>_detail.csv` (ราคาอ้างอิง, P(เท่า), P(สูงกว่า), แหล่งข้อมูล, `fallback`) · log ก่อนรู้ผลที่ `outputs/logs/predictions.jsonl`
- **อ่านผล:** `ทิศทาง` = ขึ้น / ไม่ขึ้น · `ราคาคาด` ปัดตามช่องราคาของตลาด · คอลัมน์ `fallback` ว่าง = ใช้โมเดลที่ล็อกครบ ถ้าไม่ว่างจะบอกว่าใช้ทางสำรองขั้นใด

**ข้อจำกัดเมื่อไม่มี Settrade** (เทียบด้วยการ replay ทุกวันทำการ 9 พ.ย. – 4 ธ.ค. 2026 · 80 คำทาย):

| ค่า | ผล |
|---|---|
| ทิศทาง | ตรงกับเมื่อมี Settrade 80/80 |
| ราคาคาด, ช่วงราคา, ราคาอ้างอิง P(c) | ตรงทุกคำทาย |
| P(ขึ้น) | รอบบ่ายเท่ากัน · รอบเช้าต่างสูงสุด 0.0086 (เฉลี่ย 0.0016) เพราะประวัติราคารายวันก่อนปี 2026 ของ yfinance ต่างจาก Settrade |

- ราคารายวันของ yfinance ปี 2026 ตรงกับ Settrade ทุกวัน · วันที่ yfinance ให้ volume 0 (ราคาเสียในปี 2024–25) ถูกตัดทิ้ง
- yfinance แท่ง 1 นาทีช้า 15–20 นาที รอบบ่ายจึงต้องรันหลังประมาณ 12:50 ไม่งั้นจะไม่มีแท่งของวันนี้ (สคริปต์พิมพ์คำเตือน) · โมเดลยังใช้เฉพาะแท่งที่จบก่อน 12:35 จึงไม่เห็นอนาคต
- ตาราง replay ข้างต้นใช้แท่ง 1 นาทีที่เก็บครบแล้ว จึงไม่ได้วัดผลของความหน่วงนี้

## 5. ทำนายด้วย Settrade (ถ้ามีรหัส)

```bash
cp .env.example .env          # แล้วกรอก SETTRADE_APP_ID / SECRET / CODE / BROKER_ID (ห้าม commit .env)
python scripts/00_fetch_settrade.py --interval 1d    # ประวัติรายวัน (API เก็บประมาณ 3 ปี)
python scripts/05_predict_live.py morning
```

เมื่อมี `data/raw/settrade/<หุ้น>_1d.csv` ระบบจะใช้ Settrade เป็นแหล่งหลักเหมือนตอนส่งจริง · ขอบเขตการย้อนหลังของ API มาจากเอกสารใน `scripts/00_fetch_settrade.py` (ตรวจ 29 ต.ค. 2026) และไม่ได้ทดสอบซ้ำใน branch นี้ · รหัสเดียวกัน login พร้อมกันหลายเครื่องจะตัด session ของอีกเครื่อง

## 6. ให้คะแนนหลังรู้ผล

```bash
python scripts/06_score_live.py                                               # log ส่งจริง outputs/logs/predictions.jsonl
python scripts/06_score_live.py --log outputs/logs/dryrun/predictions.jsonl   # ผล replay (หัวข้อ 7)
```

- **ทิศทาง:** คอลัมน์ `acc_up_notup` = วันที่ราคาเท่าเดิมนับเป็น "ไม่ขึ้น" (ทาย "ไม่ขึ้น" แล้วราคาเท่าเดิม = ถูก)
- **ราคา:** `mae_point` / `rmse_point` = ราคาคาดเทียบราคาปลายรอบจริง (บาท) · `mae_pc` / `rmse_pc` = baseline ที่ใช้ราคาอ้างอิงเป็นราคาคาด
- ผลอยู่ใน `outputs/reports/live_scored.csv`, `live_summary.csv`, `live_direction_rules.csv`

## 7. ทำซ้ำผลวันส่งจริง (9–13 พ.ย. 2026)

```bash
python scripts/05_predict_live.py morning   --date 2026-11-13 --now "2026-11-13 08:30" --no-fetch
python scripts/05_predict_live.py afternoon --date 2026-11-13 --now "2026-11-13 12:35" --no-fetch
python scripts/06_score_live.py --log outputs/logs/dryrun/predictions.jsonl
```

เปลี่ยนวันที่เป็น 2026-11-09 ถึง 2026-11-13 ได้ (รันครบ 10 รอบก่อนให้คะแนน) · `--now` = จำลองเวลา ผลเขียนแยกที่ `outputs/logs/dryrun/` และ `outputs/predictions/dryrun/` และไม่ส่งข้อความแจ้งเตือน

ผลที่ควรได้เมื่อรันครบ 10 รอบ: ถูก 12/20 (เช้า 5/10 · บ่าย 7/10) · RMSE ราคา เช้า 3.755 · บ่าย 0.894 บาท
เมื่อมีข้อมูล Settrade ชุดเดียวกับ VM ทุกค่าใน log ตรงกับที่ส่งจริง · เมื่อไม่มี Settrade ทิศทาง ราคา และคะแนนเท่าเดิม ต่างเฉพาะ P(ขึ้น) รอบเช้าไม่เกิน 0.0086

## 8. ผลลัพธ์

| เรื่อง | ผล | ไฟล์ |
|---|---|---|
| ส่งจริง 9–13 พ.ย. | ทิศทางถูก 12/20 เท่ากับการทาย "ไม่ขึ้น" ทุกรอบ · รอบบ่าย P(ขึ้น) อยู่ระหว่าง 0.33–0.35 จึงทาย "ไม่ขึ้น" ทุกรอบ · ราคาคาดทั้ง 20 รอบเท่ากับราคาอ้างอิง P(c) พอดี RMSE 3.755 / 0.894 บาท (เช้า / บ่าย) จึงเท่ากับการใช้ราคาอ้างอิงเฉย ๆ | คำนวณซ้ำได้ด้วยหัวข้อ 7 |
| ทิศทาง walk-forward (23 เม.ย. 2024 – 12 ต.ค. 2026) | เช้า 51.7% เทียบทาย "ไม่ขึ้น" 56.9% · บ่าย 65.5% เทียบ 65.4% · ยังไม่ชนะ baseline | [`results/e16_report.md`](results/e16_report.md), [`results/decision_4slots.md`](results/decision_4slots.md) |
| ราคา walk-forward | RMSE เช้า 3.083 เทียบใช้ราคาอ้างอิง 3.073 · บ่าย 1.830 เทียบ 1.817 · ต่างกันไม่มีนัยสำคัญ (CI 99.7%) | [`results/e22_report.md`](results/e22_report.md) |
| การเงิน (ซื้อเมื่อทายขึ้น) | ไม่คิดค่าธรรมเนียม XIRR 6.9% · คิดค่าธรรมเนียม 0.168% ต่อขา XIRR −18.4% · ซื้อแล้วถือ 39.0% | [`results/financial/metrics.csv`](results/financial/metrics.csv) |
| การทดลองทั้งหมด | ไม่มีแบบใดผ่านเกณฑ์จนต้องเปลี่ยนโมเดลที่ล็อก | [`results/README.md`](results/README.md) |

## 9. ป้องกันการเห็นอนาคต และการทดสอบ

1. **feature ใช้แค่ข้อมูลก่อนจุดตัด:** แท่งที่ `bar_end` เกินจุดตัดไม่ถูกใช้ ทั้งตอนทดลองและวันจริง (`tests/test_no_leakage.py`)
2. **ทดลองกับวันจริงใช้โค้ดเดียวกัน:** `assemble_dataset()` ตัวเดียว และมี test ตรวจว่าได้ค่าเท่ากัน
3. **แบ่งตามเวลาเท่านั้น:** walk-forward ฝึกขั้นต่ำ 120 วัน ทดสอบทีละ 5 วัน · holdout 10 วันท้ายใช้ครั้งเดียวหลังล็อก
4. **เกณฑ์เขียนก่อนรัน:** ทุกการทดลองมี `results/eNN_preregistration.md` ที่ commit ก่อนรัน
5. **เทียบโมเดลด้วย block bootstrap รายวัน:** ไม่ใช้ binomial เทียบ 50%
6. **มีทางสำรองเสมอ:** ข้อมูลไม่ครบหรือโมเดลล้ม → ไล่ทางสำรองและบันทึกเหตุผลใน `fallback_reason` · log ก่อนรู้ผล (`predictions.jsonl`) ห้ามแก้

```bash
python -m pytest -q          # test ที่ต้องใช้ torch / matplotlib / ข้อมูล Settrade จะข้ามพร้อมเหตุผล
```

## 10. โครงสร้างโฟลเดอร์

```
configs/            rules.yaml (เวลา นิยามราคา โมเดลที่ใช้ส่ง) · experiments.yaml · feature_dictionary.csv
data/raw/yfinance/  แท่ง KBANK / ADVANC จาก yfinance (1m, 5m, 15m, 30m, 60m, 1d)
data/raw/settrade/  ข้อมูล Settrade (ไม่อยู่ใน repo · สร้างเองด้วย 00_fetch_settrade.py)
data/external/      calendar.csv (วันหยุด วัน XD)
src/forecast/       โค้ดหลัก: data/ labels/ features/ models/ evaluation/ live/
web/                เว็บแอป (FastAPI backend + หน้า Dashboard ใน web/static/)
scripts/            ระบบวันจริง เรียงตามเลข 00 (ดึงข้อมูล) → 05 (ทำนาย) → 06 (ให้คะแนน) → 08 (ตรวจความพร้อม) → 14 · run_web.sh (เปิดเว็บ)
experiments/        การทดลองทุกรอบ · ดู experiments/README.md
results/            เกณฑ์ ผล และข้อสรุปของทุกการทดลอง · ดู results/README.md
outputs/models/     โมเดลที่ล็อก · ดู outputs/models/MODELS.md · ไฟล์อื่นใน outputs/ สร้างตอนรัน
tests/              pytest
docs/               คู่มือ (01–08), live_runbook.md, vm_setup.md, reports/ (PDF รอบ 2–7), slides/, archive/
```

## 11. ข้อจำกัดและความเสี่ยงที่รู้

- **yfinance หน่วง 15–20 นาที:** รอบบ่ายที่ไม่มี Settrade ต้องรันหลังประมาณ 12:50 (หัวข้อ 4)
- **ข้อมูล Settrade ไม่อยู่ใน repo:** ตามข้อตกลงการใช้ข้อมูล · โมเดลรอบเช้าฝึกด้วยราคารายวันของ Settrade
- **ปันผลวัน XD:** backtest ราคาไม่ได้หักปันผล แต่ระบบจริงหัก (วัน XD 11 แถวคิดเป็น 7.45% ของค่าคลาดกำลังสองของโมเดลราคารอบเช้า · [`results/e27_report.md`](results/e27_report.md))
- **ข้อมูลใน repo จบที่ 4 ธ.ค. 2026:** สคริปต์ดึงส่วนที่ขาดเองตอนรัน (ต้องต่ออินเทอร์เน็ต)
- **วันหยุดตลาด:** `data/external/calendar.csv` มีวันหยุดถึงสิ้นปี 2027 (ถึง ต.ค. 2026 สร้างจากวันที่ไม่มีแท่ง Settrade · หลังจากนั้นจากปฏิทินทางการของตลาดหลักทรัพย์ ดูคอลัมน์ `source`) · ถ้าตลาดประกาศวันหยุดเพิ่ม ต้องเพิ่มเอง

## 12. ใช้งานผ่านหน้าเว็บ (Web Dashboard)

ติดตั้งแพ็กเกจเพิ่มเติมสำหรับเว็บ (ใช้เวอร์ชันเดียวกับ `requirements-live.txt` + FastAPI / Uvicorn):

```bash
pip install -r requirements-web.txt
```

เปิดเซิร์ฟเวอร์จากโฟลเดอร์โปรเจกต์:

```bash
# Linux / macOS
./scripts/run_web.sh

# หรือรันผ่าน uvicorn โดยตรง (Windows / Linux / macOS)
.venv/bin/uvicorn web.app:app --host 127.0.0.1 --port 8000

# เปลี่ยนพอร์ตหรือเปิดให้เครื่องอื่นในวง LAN เข้าดูได้
HOST=0.0.0.0 PORT=8080 ./scripts/run_web.sh
```

เปิดเบราว์เซอร์ไปที่:

- `http://127.0.0.1:8000` — หน้า Dashboard (ภาพรวม & จำลองคำทาย Preview/Replay, กราฟแท่งเทียน, ประวัติ & คะแนน, ตรวจความพร้อม & อัปเดตข้อมูล)
- `http://127.0.0.1:8000/docs` — หน้าทดสอบ API (FastAPI)

ข้อควรระวัง:

- ปุ่ม **คำนวณคำทาย** บนเว็บทำงานแบบ Preview/Replay และไม่เขียนทับ log ส่งจริง (`outputs/logs/predictions.jsonl`)
- หากมี VM รัน Settrade หลักอยู่ ให้หลีกเลี่ยงการกดอัปเดตหรือตรวจ Settrade API บนเว็บพร้อมกัน เพราะบัญชีเดียวกันจะตัด session อีกเครื่อง (`Status[Kicked]` / `U-102`)

ทดสอบส่วนเว็บด้วย `python -m pytest tests/test_web.py -q`
