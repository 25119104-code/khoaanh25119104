# Bài tập nhập môn RTL Verilog (10 bài)

Bộ bài Thầy giao cho phần IC (07/11/2026), deadline ≤ 1 tuần. Yêu cầu: mỗi bài có report + "học được gì";
**làm chậm, hiểu rõ rồi mới qua bài mới**.

> Đề chi tiết từng bài (bảng mã op của ALU, kiểu reset, chiều dịch SIPO, Moore/Mealy…) được chọn theo tên bài trong
> bảng tiến độ, vì repo chưa lưu đề gốc của Thầy. Khi đối chiếu đề gốc, chỗ nào khác thì sửa RTL và mong đợi trong
> testbench, rồi chạy lại.

## Công cụ (thay Vivado trên MacBook M2)

Đề chỉ yêu cầu **mô phỏng hành vi**, không tổng hợp, không XDC, không nạp board. Phần này không cần Vivado:

| Việc | Vivado | Ở đây |
|---|---|---|
| Biên dịch + mô phỏng | Run Behavioral Simulation | `iverilog` + `vvp` (Icarus Verilog) |
| Xem waveform | cửa sổ Wave | `surfer song.vcd` (tương tác) hoặc `song.png` (vẽ sẵn cho report) |
| Ghi waveform | tự động | phải có `$dumpfile` / `$dumpvars` trong testbench |
| Kiểm latch, đếm flip-flop | Synthesis | `yosys` qua `tools/kiem_latch.sh` (không bắt buộc) |

Cài một lần:

```bash
brew install icarus-verilog surfer
brew install yosys          # chỉ cần nếu chạy tools/kiem_latch.sh
```

## Chạy

```bash
cd ~/mnist-digit-project/rtl/bai-tap-nhap-mon
./chay.sh bai02_full_adder                 # 1 bài: biên dịch + mô phỏng + vẽ song.png
for d in bai*/; do ./chay.sh $d; done      # cả 10 bài
python3 tools/kiem_dot_bien.py             # kiểm chính testbench bằng lỗi cố tình
./tools/kiem_latch.sh                      # kiểm latch + đếm flip-flop (cần yosys)
```

`chay.sh` biên dịch mọi file `.v` trong thư mục bài (`-Wall`), chạy mô phỏng (in ra màn hình và lưu `ket_qua.txt`),
rồi vẽ `song.png` bằng `tools/ve_song.py` (cần python3 có matplotlib, ví dụ `conda activate mnist`).

## Cấu trúc mỗi bài

| File | Nội dung |
|---|---|
| `<ten>.v` | RTL (Design Source) |
| `tb_<ten>.v` | Testbench tự kiểm tra, in PASS/FAIL (Simulation Source) |
| `report.md` | Đề, bảng chân trị/sơ đồ trạng thái, giải thích, kiểm thử, kết quả, waveform, bài học, câu tự kiểm + đáp án |
| `song.png`, `ket_qua.txt` | Kết quả chạy (sinh lại bằng `chay.sh`) |

## Tiến độ và kết quả

| Bài | Nội dung | Kiểm thử | Kết quả |
|---|---|---|---|
| 1 | Mạch báo động (AND/OR) | vét cạn | ✅ PASS 8/8 |
| 2 | Full Adder 1 bit | vét cạn, bảng tay | ✅ PASS 8/8 |
| 3 | MUX 4:1 + decoder 2:4 | vét cạn, tham chiếu theo định nghĩa, kiểm one-hot | ✅ PASS 72/72 |
| 4 | Bộ tính toán (ALU) 4 bit, 8 phép | 12 ca biên + vét cạn 2.048 | ✅ PASS 2.060/2.060 |
| 5 | Thanh ghi 8 bit có enable | kịch bản + 300 chu kỳ ngẫu nhiên, mô hình tham chiếu | ✅ PASS 308/308 |
| 6 | Reset đồng bộ vs bất đồng bộ | kiểm theo thời điểm, xung rst ngắn | ✅ PASS 8/8 |
| 7 | Đếm modulo-10 + chia xung (tham số N) | mô hình tham chiếu + đo chu kỳ, 2 giá trị N | ✅ PASS 85/85 |
| 8 | Thanh ghi dịch SIPO 8 bit | byte mẫu, khoảng nghỉ, 50 byte ngẫu nhiên | ✅ PASS 55/55 byte |
| 9 | FSM phát hiện 101 (Moore + Mealy) | chuỗi đếm tay, reset giữa chừng, 500 bit ngẫu nhiên | ✅ PASS 1.033/1.033 |
| 10 | Testbench tự kiểm tra Full Adder | vét cạn + 1.000 ngẫu nhiên + 4 đột biến | ✅ PASS, bắt 4/4 đột biến |

## Kiểm chính testbench (`tools/kiem_dot_bien.py`)

Mỗi bài cố tình sửa sai 1 chỗ trong RTL (trên bản sao tạm, file gốc không đổi), chạy lại testbench. Testbench tốt phải báo FAIL.

| Bài | Lỗi cố tình | Testbench |
|---|---|---|
| 2 | cout quên nhánh cin | bắt (FAIL 2/8) |
| 3 | MUX chọn nhầm d[1] khi sel = 2 | bắt (MUX sai 8) |
| 3 | decoder a = 3 bật nhầm bit 2 | bắt (decoder sai 1) |
| 4 | SUB: cờ mượn sai khi a = b | bắt (FAIL 17/2060) |
| 4 | SHR dịch số học thay vì logic | bắt (FAIL 129/2060) |
| 5 | bỏ quên enable | bắt (FAIL 141/308) |
| 5 | enable thắng reset | bắt (FAIL 39/308) |
| 6 | async quên `posedge rst` | bắt (FAIL 3/8) |
| 7 | đếm tới 10 mới quay về | bắt (FAIL 36/85) |
| 7 | clk_out chỉ đảo 1 lần mỗi N chu kỳ | bắt (FAIL 2/85) |
| 8 | dịch sai chiều (LSB trước) | bắt (48 lỗi) |
| 8 | valid bật sớm 1 bit | bắt (55 lỗi) |
| 9 | Moore không cho chồng lấn | bắt (FAIL 12/1033) |
| 9 | Mealy quên giữ "1" cuối | bắt (FAIL 12/1033) |

**14/14 lỗi bị bắt.** Riêng lỗi dịch sai chiều ở Bài 8: 4 byte mẫu A5, 3C, FF, 00 đều đối xứng bit nên **không** bắt được.
Chỉ byte 96 và phần ngẫu nhiên bắt được (xem report Bài 8).

## Kiểm latch và flip-flop (`tools/kiem_latch.sh`, Yosys 0.33)

| Module | Latch | Flip-flop |
|---|---|---|
| bao_dong, full_adder, mux4to1, decoder2to4, alu4 | 0 | 0 (tổ hợp) |
| thanh_ghi8 | 0 | 8 (reset đồng bộ + enable) |
| ff_sync / ff_async | 0 | 4 / 4 (`$_SDFF_` reset đồng bộ / `$_DFF_PP0_` reset bất đồng bộ) |
| dem_mod10 / chia_xung (N = 10) | 0 | 4 / 6 |
| sipo8 | 0 | 12 (8 dữ liệu + 3 đếm + 1 valid) |
| fsm_101_moore / fsm_101_mealy | 0 | 2 / 2 |

## Quy tắc rút ra từ cả 10 bài

1. Mạch tổ hợp: `assign`, hoặc `always @(*)` + `=` + gán đủ mọi nhánh (gán mặc định ở đầu khối).
2. Mạch tuần tự: `always @(posedge clk)` + `<=`. `if (rst)` đứng đầu.
3. Không có `#delay` trong RTL. `#`, `$display`, `for`, `$random` chỉ dùng trong testbench.
4. Testbench: đáp án lấy từ đề / mô hình tham chiếu viết khác cách mạch; so bằng `!==`; đổi đầu vào ở cạnh xuống,
   đọc sau cạnh lên; ngẫu nhiên có seed cố định; một dòng `KẾT QUẢ` cuối.
5. Kiểm cả testbench (đột biến) và kiểm cả phần cứng sinh ra (latch, số flip-flop). Mô phỏng PASS chưa đủ.
