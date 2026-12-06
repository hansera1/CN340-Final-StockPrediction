# โมเดลที่ล็อกและใช้ส่งจริง

ระบบทำนาย (`scripts/05_predict_live.py`) โหลดโมเดลจาก `outputs/models/<live.model_dir>/<spec>[_UN]/<หุ้น>_<รอบ>.pkl` ตาม `configs/rules.yaml → live` (รายการช่องดู `src/forecast/live/slots.py → live_specs()`) · ไฟล์ทั้งหมดมาจาก VM ที่ใช้ส่งจริง 9–13 พ.ย. 2026 ยกเว้น `R4ATC/E12/fd_lr` ที่ตัด `X_train_` ออก (ดูด้านล่าง)

เปิดด้วย numpy 2.3.5 / pandas 2.3.3 / scikit-learn 1.9.1 (`requirements.txt`) เท่านั้น · ไม่รวม `stage2/` (ฝึกใหม่ทุกเย็นในแต่ละเครื่อง รันเงา ไม่ได้ส่ง)

## ช่องทำนาย

| ช่อง | โฟลเดอร์ | ความหมาย |
|---|---|---|
| `morning_dir` | `R4ATC/E12/fd_lr` | ทิศทางรอบเช้า · LR + bagging 20 · เป้าหมายขึ้น/ลง (ตัดวันนิ่ง) |
| `morning_price_eq` | `R4ATC/E9FLAT/aprice_lr` | ราคา: P(ราคาปลายรอบ = P(c)) |
| `morning_price_up` | `R4ATC/E9FLAT/pprice_lr` | ราคา: P(สูงกว่า P(c) \| ราคาเปลี่ยน) |
| `afternoon_dir` | `R4ATC_UN/E15/mlp` | ทิศทางรอบบ่าย · MLP (hidden 14) · เป้าหมายขึ้น/ไม่ขึ้น |
| `afternoon_price_eq` | `R4ATC/E9FLAT/aprice_lr` | ราคา: P(ราคาปลายรอบ = P(c)) |
| `afternoon_price_up` | `R4ATC/E9FLAT/pprice_lr` | ราคา: P(สูงกว่า P(c) \| ราคาเปลี่ยน) |
| `shadow` | `R4ATC/E9/baseline_ud` | ช่วงราคา 50% / 80% (quantile ของ z) + baseline รันเงา |
| `flat_dir` | `R4ATC/E9FLAT/adir_lr` | P(วันนิ่ง) · ใช้เมื่อเปิดกฎ 3 คำตอบ (ปิดอยู่) |

## ไฟล์

| ไฟล์ | trained_until | model_version | ฝึกด้วย | sha256 |
|---|---|---|---|---|
| `R4ATC/E12/fd_lr/ADVANC_afternoon.pkl` | 2026-11-06 | `E12-fd_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `9c68aeeaf902b39834dd95063f62dc4c28c4a7a25ce73f0b7623f983bc6227fa` |
| `R4ATC/E12/fd_lr/ADVANC_morning.pkl` | 2026-11-06 | `E12-fd_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `24ac4dc12c4fa4d2aa0c37ba01875916a0effd8fa394748f9dc09cef194670a9` |
| `R4ATC/E12/fd_lr/KBANK_afternoon.pkl` | 2026-11-06 | `E12-fd_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `9c68aeeaf902b39834dd95063f62dc4c28c4a7a25ce73f0b7623f983bc6227fa` |
| `R4ATC/E12/fd_lr/KBANK_morning.pkl` | 2026-11-06 | `E12-fd_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `24ac4dc12c4fa4d2aa0c37ba01875916a0effd8fa394748f9dc09cef194670a9` |
| `R4ATC/E9/baseline_ud/ADVANC_afternoon.pkl` | 2026-11-06 | `E9-baseline_ud-202611062317` | `python scripts/04_lock_model.py --atc` | `41c8488e917710ec7e9898c55d4025999f429cf749e143a20212d1b81da9d4a6` |
| `R4ATC/E9/baseline_ud/ADVANC_morning.pkl` | 2026-11-06 | `E9-baseline_ud-202611062317` | `python scripts/04_lock_model.py --atc` | `e34b2f826d758ac5870414d775d858f15116f4cc9a8832c7da4a3bbb991dc1a4` |
| `R4ATC/E9/baseline_ud/KBANK_afternoon.pkl` | 2026-11-06 | `E9-baseline_ud-202611062317` | `python scripts/04_lock_model.py --atc` | `3f0a30be2fa43d1154bdd8d71130f7e24fc2d919e1caa11419368ea587430ef1` |
| `R4ATC/E9/baseline_ud/KBANK_morning.pkl` | 2026-11-06 | `E9-baseline_ud-202611062317` | `python scripts/04_lock_model.py --atc` | `e09220d20557ca07a982f4dd28360d1ef8ba254e75a46f82e3221170614496d1` |
| `R4ATC/E9FLAT/adir_lr/ADVANC_afternoon.pkl` | 2026-11-06 | `E9FLAT-adir_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `d315ee2fd292c088713473a210b68923a146791e99879c90ba156a6b4bc3d5c2` |
| `R4ATC/E9FLAT/adir_lr/ADVANC_morning.pkl` | 2026-11-06 | `E9FLAT-adir_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `d315ee2fd292c088713473a210b68923a146791e99879c90ba156a6b4bc3d5c2` |
| `R4ATC/E9FLAT/adir_lr/KBANK_afternoon.pkl` | 2026-11-06 | `E9FLAT-adir_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `d315ee2fd292c088713473a210b68923a146791e99879c90ba156a6b4bc3d5c2` |
| `R4ATC/E9FLAT/adir_lr/KBANK_morning.pkl` | 2026-11-06 | `E9FLAT-adir_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `d315ee2fd292c088713473a210b68923a146791e99879c90ba156a6b4bc3d5c2` |
| `R4ATC/E9FLAT/aprice_lr/ADVANC_afternoon.pkl` | 2026-11-06 | `E9FLAT-aprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `022e4ac881278ea52ce04d21e6970c73b8d49eab77d6f5f1cb3f3eafbc5bfadf` |
| `R4ATC/E9FLAT/aprice_lr/ADVANC_morning.pkl` | 2026-11-06 | `E9FLAT-aprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `022e4ac881278ea52ce04d21e6970c73b8d49eab77d6f5f1cb3f3eafbc5bfadf` |
| `R4ATC/E9FLAT/aprice_lr/KBANK_afternoon.pkl` | 2026-11-06 | `E9FLAT-aprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `022e4ac881278ea52ce04d21e6970c73b8d49eab77d6f5f1cb3f3eafbc5bfadf` |
| `R4ATC/E9FLAT/aprice_lr/KBANK_morning.pkl` | 2026-11-06 | `E9FLAT-aprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `022e4ac881278ea52ce04d21e6970c73b8d49eab77d6f5f1cb3f3eafbc5bfadf` |
| `R4ATC/E9FLAT/pprice_lr/ADVANC_afternoon.pkl` | 2026-11-06 | `E9FLAT-pprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `caf7a9c7536e9b288690d49fb3895fb0fc87076a446c02387fa25df18f0be3eb` |
| `R4ATC/E9FLAT/pprice_lr/ADVANC_morning.pkl` | 2026-11-06 | `E9FLAT-pprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `dddb44f8bea701a77b712095e9742d3f169c6516c2c679198afd54254e2567ee` |
| `R4ATC/E9FLAT/pprice_lr/KBANK_afternoon.pkl` | 2026-11-06 | `E9FLAT-pprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `caf7a9c7536e9b288690d49fb3895fb0fc87076a446c02387fa25df18f0be3eb` |
| `R4ATC/E9FLAT/pprice_lr/KBANK_morning.pkl` | 2026-11-06 | `E9FLAT-pprice_lr-202611062317` | `python scripts/04_lock_model.py --atc` | `dddb44f8bea701a77b712095e9742d3f169c6516c2c679198afd54254e2567ee` |
| `R4ATC_UN/E15/mlp/ADVANC_afternoon.pkl` | 2026-11-06 | `E15-mlp-202611070157` | `python scripts/14_lock_e15_mlp.py` | `8c45c0452a5e10d4bb2bd36840c4eaac23592014885782ffbb556c7aa58823e8` |
| `R4ATC_UN/E15/mlp/KBANK_afternoon.pkl` | 2026-11-06 | `E15-mlp-202611070157` | `python scripts/14_lock_e15_mlp.py` | `8c45c0452a5e10d4bb2bd36840c4eaac23592014885782ffbb556c7aa58823e8` |

## ส่วนที่ต่างจากไฟล์บน VM: `R4ATC/E12/fd_lr`

ไฟล์บน VM เก็บตารางข้อมูลฝึก (`model.X_train_`, 1,198 × 37 แถวรอบเช้า) ซึ่งคำนวณจากราคารายวันของ Settrade ไว้ใช้คำนวณ permutation importance (`perm_*`) ตารางนี้ไม่ได้ใช้คำนวณ P(ขึ้น) และ repo นี้เป็นสาธารณะ จึงตัดออกก่อน commit:

```python
b = pickle.loads(raw); del b['model'].X_train_; b['model'].permutation = False
open(path, 'wb').write(pickle.dumps(b, protocol=4))
```

ตรวจแล้ว: replay ทั้ง 10 รอบของ 9–13 พ.ย. ด้วยไฟล์ที่ตัดแล้ว ได้ผลเท่ากับ log ส่งจริงทุกค่า (tolerance 1e-12) · sha256 ของไฟล์เดิมบน VM:

| ไฟล์ | sha256 บน VM (ก่อนตัด) |
|---|---|
| `R4ATC/E12/fd_lr/ADVANC_afternoon.pkl` | `4eae266fa98403b58a62847ed38abe57b3a72dee3ae52be120a9cab7d4c1063d` |
| `R4ATC/E12/fd_lr/ADVANC_morning.pkl` | `019b3e6ee7044b17c8e7fc6d2cfb2747c902a16c2ffa2a7a2d33411f4d51c833` |
| `R4ATC/E12/fd_lr/KBANK_afternoon.pkl` | `4eae266fa98403b58a62847ed38abe57b3a72dee3ae52be120a9cab7d4c1063d` |
| `R4ATC/E12/fd_lr/KBANK_morning.pkl` | `019b3e6ee7044b17c8e7fc6d2cfb2747c902a16c2ffa2a7a2d33411f4d51c833` |

ไฟล์อื่นทุกไฟล์ sha256 ตรงกับไฟล์บน VM
