# Bài 9 — FSM phát hiện chuỗi "101"

**Công cụ:** Icarus Verilog 12 + Yosys 0.33 + `tools/ve_song.py`.

## 1. Đề bài và tín hiệu

Mỗi cạnh lên clk nhận 1 bit `x`. Báo `y = 1` khi 3 bit gần nhất là `1, 0, 1`. Cho phép **chồng lấn**: chuỗi `1 0 1 0 1` có **2** lần "101", vì bit thứ 3 dùng chung cho cả hai lần.

Làm cả hai kiểu máy trạng thái để so sánh: **Moore** và **Mealy**.

| Tín hiệu | Hướng | Độ rộng | Ý nghĩa |
|---|---|---|---|
| clk, rst | vào | 1 | clock, reset đồng bộ mức 1 |
| x | vào | 1 | bit vào |
| y | ra | 1 | 1 = vừa gặp "101" |

## 2. Sơ đồ trạng thái

Tên trạng thái là **phần cuối của chuỗi đã nhận còn có ích** cho việc tìm "101".

**Moore**: 4 trạng thái, y gắn với trạng thái.

| Trạng thái | Ý nghĩa | x = 0 → | x = 1 → | y |
|---|---|---|---|---|
| S0 | chưa có gì | S0 | S1 | 0 |
| S1 | …1 | S10 | S1 | 0 |
| S10 | …10 | S0 | S101 | 0 |
| S101 | …101 | **S10** | **S1** | **1** |

**Mealy**: 3 trạng thái, y gắn với **mũi tên** (trạng thái + x hiện tại).

| Trạng thái | x = 0 → (y) | x = 1 → (y) |
|---|---|---|
| S0 | S0 (0) | S1 (0) |
| S1 | S10 (0) | S1 (0) |
| S10 | S0 (0) | S1 (**1**) |

**Hai chỗ dễ sai:**
- Từ S101 (Moore) gặp `0` thì về **S10**, không về S0. Chuỗi `…1010` vẫn còn đuôi `10`, chỉ cần thêm một `1` nữa là có "101". Đó chính là chồng lấn.
- Từ S1 gặp `1` thì **ở lại S1**. Chuỗi `…11` vẫn còn chữ `1` cuối để bắt đầu lại.

## 3. RTL — `fsm_101.v`, cấu trúc 3 khối

```verilog
// (1) thanh ghi trạng thái
always @(posedge clk)  if (rst) tt <= S0; else tt <= tt_ke;

// (2) logic trạng thái kế
always @(*) begin
    tt_ke = S0;                                 // mặc định
    case (tt)
        S0:   tt_ke = x ? S1   : S0;
        S1:   tt_ke = x ? S1   : S10;
        S10:  tt_ke = x ? S101 : S0;
        S101: tt_ke = x ? S1   : S10;
        default: tt_ke = S0;
    endcase
end

// (3) đầu ra
assign y = (tt == S101);              // Moore: chỉ nhìn trạng thái
// assign y = (tt == S10) & x;        // Mealy: trạng thái VÀ đầu vào hiện tại
```

Cấu trúc 3 khối này là khuôn mẫu cho **mọi** FSM sau này, kể cả bộ điều khiển CNN:
1. **Thanh ghi trạng thái**: khối duy nhất có clock, dùng `<=`.
2. **Logic trạng thái kế**: tổ hợp, có gán mặc định để không sinh latch.
3. **Logic đầu ra**: tổ hợp.

Đặt tên trạng thái bằng `localparam` để đọc code thấy ngay `S10`, không phải số `2`.

Yosys: mỗi FSM chỉ cần **2 flip-flop** (4 trạng thái hoặc 3 trạng thái đều vừa 2 bit), 0 latch.

## 4. Kiểm thử

**Mô hình tham chiếu không dùng trạng thái.** Testbench chỉ nhớ 3 bit gần nhất (cửa sổ trượt) và hỏi "có bằng 101 không". Đây là cách nghĩ khác hẳn FSM nên bắt được lỗi chuyển trạng thái.

| Kiểu | Chi tiết |
|---|---|
| Chuỗi mẫu đếm tay | `1010110100101`: đếm tay có 4 lần "101", gồm cả chồng lấn ở bit 3 và bit 5 |
| Reset giữa chừng | gửi `1 0`, reset, gửi `1`: không được báo (FSM phải quên `10` cũ) |
| Ngẫu nhiên | 500 bit, seed 101 |
| **Kiểm đúng thời điểm** | Mealy so **trước** cạnh lên (y có ngay khi x = 1 có mặt). Moore so **sau** cạnh lên (y lên ở chu kỳ sau) |

## 5. Kết quả

```
== 1. Chuỗi mẫu 1010110100101 ==
  bit  1: x=1 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit  2: x=0 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit  3: x=1 | Mealy y=1 (trước cạnh) | Moore y=1 (sau cạnh)
  bit  4: x=0 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit  5: x=1 | Mealy y=1 (trước cạnh) | Moore y=1 (sau cạnh)
  bit  6: x=1 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit  7: x=0 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit  8: x=1 | Mealy y=1 (trước cạnh) | Moore y=1 (sau cạnh)
  bit  9: x=0 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit 10: x=0 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit 11: x=1 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit 12: x=0 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
  bit 13: x=1 | Mealy y=1 (trước cạnh) | Moore y=1 (sau cạnh)
  Moore đếm 4 lần, Mealy đếm 4 lần (đếm tay: 4)
== Reset giữa chừng: gửi 1 0, reset, rồi gửi 1 → KHÔNG được báo ==
  bit  1: x=1 | Mealy y=0 (trước cạnh) | Moore y=0 (sau cạnh)
== 2. 500 bit ngẫu nhiên (seed 101) ==
  tham chiếu 62 lần, Moore 62, Mealy 62
KẾT QUẢ: PASS 1033/1033 kiểm tra
```

Bit 3 và bit 5 đều báo: đó là chồng lấn (`10101`). Bit 11 không báo vì 3 bit gần nhất là `0 0 1`.

**Kiểm chính testbench:**
- Moore không cho chồng lấn (S101 gặp 0 về S0): **FAIL 12/1033**. Lỗi bị bắt ngay ở chuỗi mẫu, bit 5.
- Mealy quên giữ `1` cuối (S10 gặp 1 về S0 thay vì S1): **FAIL 12/1033**.

![Waveform bài 9](song.png)

**Đọc waveform:**
- `y_mealy` là xung **nửa chu kỳ** (ví dụ 50–55 ns): lên ngay khi x đổi thành 1 ở cạnh xuống (trạng thái đang là S10), xuống ở cạnh lên kế tiếp khi trạng thái chuyển sang S1.
- `y_moore` là xung **trọn 1 chu kỳ** (55–65 ns), bắt đầu **sau** cạnh lên, tức là trễ hơn Mealy.
- Hai lần báo sát nhau trong khoảng 50–85 ns là chồng lấn: bit 3 và bit 5.
- Khoảng 180–190 ns: rst lên, cửa sổ tham chiếu `cua_so` bị xoá. Bit 1 gửi sau reset không làm y lên.

## 6. Bài học rút ra

| | Moore | Mealy |
|---|---|---|
| y phụ thuộc | chỉ trạng thái | trạng thái + đầu vào hiện tại |
| Số trạng thái | 4 | 3 |
| Thời điểm y | trễ 1 chu kỳ, đủ 1 chu kỳ, sạch | ngay trong chu kỳ, nhưng rộng tuỳ lúc x đổi |
| Rủi ro | ít | x nhiễu thì y nhiễu theo, đường tổ hợp từ x tới y dài hơn |

1. **Cấu trúc 3 khối** (thanh ghi / trạng thái kế / đầu ra) là khuôn chuẩn cho mọi FSM.
2. **Đặt tên trạng thái theo "đã thấy gì"** thì vẽ sơ đồ gần như tự ra. Chồng lấn là câu hỏi "sau khi báo, phần đuôi nào còn dùng được".
3. **Moore ổn định hơn, Mealy nhanh hơn 1 chu kỳ.** Đầu ra đi ra ngoài chip (hoặc sang khối khác) thường chọn Moore hoặc chốt qua thanh ghi.
4. **Mô hình tham chiếu nên khác cách nghĩ của mạch** (cửa sổ trượt so với trạng thái) để không sai cùng một kiểu.
5. **Liên hệ CNN và đề tài NCKH:** bộ điều khiển accelerator là một FSM: `NẠP_TRỌNG_SỐ → TÍNH_CONV → REQUANTIZE → GHI → XONG`. Đề tài 5 (bộ mô tả lớp, context) là FSM đọc context rồi điều khiển datapath theo context đó.

## 7. Câu hỏi tự kiểm

1. Chuỗi `1 0 1 0 1 0 1` có mấy lần "101" (có chồng lấn)? Nếu không cho chồng lấn thì mấy lần?
2. Vì sao Moore cần 4 trạng thái mà Mealy chỉ cần 3?
3. Đang ở S101 (Moore) gặp `1` thì về đâu, vì sao không về S0?
4. Muốn phát hiện "1011" thì cần bao nhiêu trạng thái Moore?

<details><summary>Đáp án</summary>

1. Có chồng lấn: 3 lần (ở bit 3, 5, 7). Không chồng lấn: 2 lần (bit 3, rồi bắt đầu lại từ bit 4 và gặp ở bit 7).
2. Moore phải có một trạng thái riêng để "đang báo y = 1" (S101). Mealy báo ngay trên mũi tên từ S10 khi x = 1, nên không cần trạng thái đó.
3. Về S1. Chuỗi `…1011` có đuôi `1` vẫn dùng được làm chữ `1` đầu của lần "101" tiếp theo.
4. 5 trạng thái: S0, S1, S10, S101, S1011 (trạng thái cuối có y = 1). Từ S1011 gặp 0 thì về S10, gặp 1 thì về S1.
</details>

## Chạy lại

```bash
./chay.sh bai09_fsm_101
```
