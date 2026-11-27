# Bài 5 — Thanh ghi 8 bit có enable

**Công cụ:** Icarus Verilog 12 + Yosys 0.33 + `tools/ve_song.py`.

## 1. Đề bài và tín hiệu

Thanh ghi 8 bit. Tại **mỗi cạnh lên** của clk:

| rst | en | q sau cạnh lên |
|---|---|---|
| 1 | x | 0 (reset đồng bộ, ưu tiên cao nhất) |
| 0 | 1 | d (nạp) |
| 0 | 0 | q cũ (giữ) |

Giữa hai cạnh lên, d đổi bao nhiêu lần thì q cũng không đổi.

| Tín hiệu | Hướng | Độ rộng | Ý nghĩa |
|---|---|---|---|
| clk | vào | 1 | xung nhịp |
| rst | vào | 1 | reset đồng bộ, mức 1 |
| en | vào | 1 | cho phép nạp |
| d | vào | 8 | dữ liệu vào |
| q | ra | 8 | giá trị đang nhớ |

## 2. Sơ đồ phần cứng

```
        en ─┐
   d ──────►│MUX│──┐            ┌──────┐
   q cũ ───►│2:1│  └─►(rst? 0)─►│ D  Q │──┬──► q
            └───┘               │  FF  │  │
                         clk ──►│ >    │  │
                                └──────┘  │
   q cũ ◄─────────────────────────────────┘
```

Mỗi bit có 1 flip-flop D và 1 MUX 2:1 chọn "nạp d" hay "giữ q". Yosys tổng hợp ra đúng **8 flip-flop loại `$_SDFFE_PP0P_`**. Tên này đọc là: S = reset đồng bộ, E = có chân enable, P0 = reset mức 1 về 0. FPGA có sẵn loại flip-flop này nên MUX "giữ" không tốn LUT.

## 3. RTL — `thanh_ghi8.v`

```verilog
always @(posedge clk) begin
    if (rst)      q <= 8'd0;
    else if (en)  q <= d;
end
```

- **Mạch tuần tự đầu tiên:** khối chỉ chạy tại `posedge clk`, nên q có **nhớ**.
- **Dùng `<=` (gán không chặn)** trong khối có clock. Mọi phép `<=` trong cùng một cạnh đều đọc giá trị **cũ** rồi mới cập nhật cùng lúc, giống hệt flip-flop thật lấy mẫu đồng thời. (Bài 8 cho thấy vì sao điều này quan trọng.)
- **Thiếu `else` ở đây không sinh latch.** Trong khối có clock, "không gán thì giữ" chính là việc của flip-flop. Latch chỉ xuất hiện khi thiếu nhánh trong `always @(*)` (Bài 3).
- Thứ tự `if (rst)` trước `else if (en)` quyết định **reset thắng enable**.

## 4. Kiểm thử

Mạch tuần tự không vét cạn được (q phụ thuộc lịch sử), nên dùng:

| Kiểu | Chi tiết |
|---|---|
| Kịch bản (directed) | reset → nạp A5 → en = 0 hai chu kỳ (giữ A5 dù d = 3C, FF) → nạp 3C → **d nhấp nháy 11→22→33 giữa chu kỳ** → rst và en cùng bằng 1 (reset phải thắng) |
| Ngẫu nhiên có seed | 300 chu kỳ, rst khoảng 1/16 số chu kỳ, en và d ngẫu nhiên. Seed cố định (2026) nên chạy lại ra y hệt |
| Mô hình tham chiếu | biến `q_md` trong testbench cập nhật đúng theo bảng ở mục 1, so với q sau mỗi cạnh lên |

**Quy ước tránh "đua" (race):** testbench đổi đầu vào ở **cạnh xuống** và đọc q **1 ns sau cạnh lên**. Nếu đổi d đúng lúc cạnh lên, trình mô phỏng có thể cho flip-flop thấy d cũ hoặc d mới tuỳ thứ tự chạy, và kết quả không xác định.

## 5. Kết quả

```
== 1. Kịch bản ==
  t=16 ns rst=1 en=0 d=00 -> q=00  PASS
  t=26 ns rst=0 en=1 d=a5 -> q=a5  PASS
  t=36 ns rst=0 en=0 d=3c -> q=a5  PASS
  t=46 ns rst=0 en=0 d=ff -> q=a5  PASS
  t=56 ns rst=0 en=1 d=3c -> q=3c  PASS
  d đổi 11→22→33 giữa chu kỳ -> q=33 (chỉ giá trị tại cạnh lên)  PASS
  t=76 ns rst=1 en=1 d=77 -> q=00  PASS
  t=86 ns rst=0 en=1 d=77 -> q=77  PASS
== 2. Ngẫu nhiên 300 chu kỳ (seed 2026) ==
KẾT QUẢ: PASS 308/308 chu kỳ
```

**Kiểm chính testbench:**
- Bỏ quên enable (`else if (en)` thành `else`): **FAIL 141/308**.
- Đảo thứ tự để enable thắng reset: **FAIL 39/308**. Chỉ chu kỳ có rst = 1 và en = 1 cùng lúc mới lộ lỗi. Kịch bản có cố ý đặt ca này (t = 76 ns), nên lỗi bị bắt ngay cả khi phần ngẫu nhiên không gặp.

![Waveform bài 5](song.png)

**Đọc waveform** (số hiển thị thập phân: A5 = 165, 3C = 60, 33 = 51, 77 = 119). `q_md` là mô hình tham chiếu, nó trùng với q từ khi có giá trị.
- q chỉ đổi **đúng tại cạnh lên** (5, 25, 55, 65, 75, 85 ns), không đổi giữa chu kỳ.
- 30–50 ns: en = 0, d nhảy 60 rồi 255 nhưng q đứng yên 165.
- 60–64 ns: d nhấp nháy 3 giá trị (thấy 2 vạch dày). q lấy đúng giá trị 51 có mặt tại cạnh 65 ns.
- 70–80 ns: rst và en cùng bằng 1 → q về 0 tại 75 ns.

## 6. Bài học rút ra

1. **Tổ hợp và tuần tự:** `always @(*)` + `=` là mạch không nhớ. `always @(posedge clk)` + `<=` là mạch có nhớ, chỉ đổi tại cạnh clock.
2. **"Không gán thì giữ" mang hai nghĩa ngược nhau:** trong khối có clock thì đúng (flip-flop nhớ), trong khối tổ hợp thì sai (sinh latch).
3. **Thứ tự `if` = độ ưu tiên phần cứng.** reset đặt trước nên thắng enable.
4. **Testbench cho mạch tuần tự** cần: clock riêng (`always #5 clk = ~clk`), đổi đầu vào ở cạnh xuống, mô hình tham chiếu chạy song song, và kịch bản cố ý đặt các ca xung đột (rst + en).
5. **Liên hệ CNN:** thanh ghi có enable là nơi giữ accumulator (en = 1 khi có tích mới để cộng), giữ trọng số đang dùng, chốt kết quả trước khi ghi ra BRAM.

## 7. Câu hỏi tự kiểm

1. d đổi từ 11 sang 22 rồi 33 trong cùng một chu kỳ. q nhận giá trị nào, vì sao?
2. Nếu viết `q = d;` (gán chặn) thay cho `q <= d;` trong khối này thì có sai không?
3. Vì sao testbench không đổi d ngay tại cạnh lên?
4. Muốn enable thắng reset thì sửa thế nào? Trong thực tế có nên làm vậy không?

<details><summary>Đáp án</summary>

1. 33, vì flip-flop chỉ lấy mẫu d tại cạnh lên, lúc đó d = 33.
2. Với một thanh ghi đứng riêng thì kết quả mô phỏng giống nhau. Nhưng đây là thói quen sai: khi có nhiều thanh ghi phụ thuộc nhau (Bài 8) thì `=` làm mô phỏng khác phần cứng. Quy tắc: khối có clock luôn dùng `<=`.
3. Đổi đúng cạnh thì flip-flop có thể "thấy" d cũ hoặc d mới tuỳ thứ tự trình mô phỏng chạy các khối (race). Đổi ở cạnh xuống thì d đã ổn định từ nửa chu kỳ trước.
4. Đổi thứ tự `if (en) ... else if (rst) ...`. Thực tế không nên: reset phải luôn đưa mạch về trạng thái biết trước, bất kể tín hiệu khác đang làm gì.
</details>

## Chạy lại

```bash
./chay.sh bai05_thanh_ghi
```
