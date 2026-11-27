# Bài 7 — Bộ đếm modulo-10 và bộ chia xung

**Công cụ:** Icarus Verilog 12 + Yosys 0.33 + `tools/ve_song.py`.

## 1. Đề bài và tín hiệu

**(a) `dem_mod10`:** đếm `0, 1, …, 9, 0, 1, …` mỗi cạnh lên khi `en = 1`, đứng yên khi `en = 0`. Có thêm đầu ra `tc` (terminal count) bằng 1 trong chu kỳ `q = 9` và `en = 1`, tức là chu kỳ ngay trước khi quay về 0. Nối `tc` vào `en` của một bộ đếm thứ hai thì được bộ đếm hàng chục (00–99).

**(b) `chia_xung #(N)`:** từ clk tạo ra:
- `tick`: xung rộng **1 chu kỳ clk**, cứ N chu kỳ lặp lại một lần
- `clk_out`: sóng vuông có chu kỳ **N lần clk**, độ rộng xung 50 % (N chẵn)

| Module | Tín hiệu | Hướng | Độ rộng |
|---|---|---|---|
| dem_mod10 | clk, rst, en | vào | 1 |
| | q | ra | 4 |
| | tc | ra | 1 |
| chia_xung | clk, rst | vào | 1 |
| | tick, clk_out | ra | 1 |
| | N | tham số | mặc định 10 |

## 2. Sơ đồ trạng thái bộ đếm

```
 en=1    en=1    en=1          en=1
 0 ────► 1 ────► 2 ────► … ──► 9 ──┐
 ▲                                 │ en=1 (tc = 1 trong chu kỳ này)
 └─────────────────────────────────┘
 en = 0: đứng yên ở trạng thái hiện tại     rst = 1: về 0
```

Bộ đếm 4 bit tự nhiên đếm tới 15. Bộ đếm modulo-10 phải **chặn ở 9**, nên 6 giá trị 10–15 không bao giờ xuất hiện.

## 3. RTL — `dem_mod10.v`

```verilog
always @(posedge clk) begin
    if (rst)          q <= 4'd0;
    else if (en) begin
        if (q == 4'd9) q <= 4'd0;
        else           q <= q + 4'd1;
    end
end
assign tc = en & (q == 4'd9);
```

```verilog
module chia_xung #(parameter integer N = 10) (...);
    reg [$clog2(N)-1:0] dem;               // N = 10 → 4 bit
    always @(posedge clk) begin
        ...
        tick <= 1'b0;
        if (dem == N - 1) begin dem <= 0; tick <= 1'b1; end
        else dem <= dem + 1'b1;
        if (dem == N/2 - 1 || dem == N - 1) clk_out <= ~clk_out;
    end
endmodule
```

- **`tc` là tổ hợp** (`assign`), nên nó lên **trong** chu kỳ q = 9 chứ không trễ 1 chu kỳ. Nhờ vậy bộ đếm hàng chục tăng đúng lúc hàng đơn vị quay 9 → 0.
- **Tham số hoá:** `parameter N` + `$clog2(N)` cho số bit vừa đủ. Một module dùng lại được cho mọi hệ số chia. Testbench chạy cùng lúc 2 bản N = 10 và N = 4.
- **`tick` và `clk_out` khác nhau về cách dùng trên FPGA.** `tick` dùng làm **enable** cho mạch khác, và mạch đó vẫn chạy bằng clk gốc. Đây là cách đúng. Còn lấy `clk_out` làm clock cho mạch khác thì clock đó đi qua logic thường, không qua mạng clock chuyên dụng: bị lệch pha, công cụ timing khó phân tích. `clk_out` chỉ nên dùng để quan sát hoặc xuất ra chân (LED, chân đo).

Yosys: `dem_mod10` = 4 flip-flop; `chia_xung` (N = 10) = 6 flip-flop (4 bit đếm + tick + clk_out). Không có latch.

## 4. Kiểm thử

| Phần | Kiểu | Chi tiết |
|---|---|---|
| Bộ đếm | Mô hình tham chiếu | `q_md = (q_md + 1) % 10` bằng số nguyên, so sau mỗi cạnh lên |
| Bộ đếm | Kiểm tổ hợp trong chu kỳ | `tc` so **trước** cạnh lên với `en && q_md == 9` |
| Bộ đếm | Kịch bản | 40 chu kỳ, tắt en 3 chu kỳ (12–14): q phải đứng yên |
| Bộ đếm | Kiểm tổng | 37 chu kỳ có en → phải quay vòng đúng 3 lần, dừng ở 7 (37 = 3·10 + 7) |
| Bộ chia | **Đo** | đếm số chu kỳ clk giữa 2 tick liên tiếp, chu kỳ và thời gian mức 1 của clk_out. Không nhìn sóng bằng mắt |
| Bộ chia | Tham số hoá | 2 bản N = 10 và N = 4 chạy song song |

## 5. Kết quả

```
== (a) Đếm modulo-10 ==
1 2 3 4 5 6 7 8 9 0 1 2 2(giữ) 2(giữ) 2(giữ) 3 ...
  37 chu kỳ có en → quay vòng 3 lần, q cuối = 7 (mong đợi 3 lần, 7)
== (b) Chia xung (đo sau 50 chu kỳ clk) ==
  N=10: 4 tick, khoảng cách sai 0 lần; clk_out chu kỳ 10, mức 1 5 (mong đợi 10, 5)
  N=4 : 12 tick, khoảng cách sai 0 lần; clk_out chu kỳ 4 (mong đợi 4)
KẾT QUẢ: PASS 85/85 kiểm tra
```

85 kiểm tra = 40 lần kiểm tc + 40 lần kiểm q + 1 kiểm tổng + 4 kiểm bộ chia.

**Kiểm chính testbench:**
- Đổi điều kiện quay vòng thành `q == 10` (đếm lố lên 10): **FAIL 36/85**.
- Bỏ một nửa điều kiện đảo clk_out (chỉ đảo khi `dem == N−1`): chu kỳ clk_out thành 2N, **FAIL 2/85**, đúng 2 kiểm tra chu kỳ của N = 10 và N = 4.

![Waveform bài 7](song.png)

**Đọc waveform:**
- `en` tắt ở 150–180 ns. Đoạn đó q đứng ở 2 (ô "2" rộng hơn trên dải q).
- `tc` lên lần đầu ở 115 ns, cùng lúc với `tick10`. Sau đó tc lệch dần so với tick10 (245, 345, 445 ns so với 215, 315, 415 ns), vì bộ đếm bị dừng 3 chu kỳ còn bộ chia vẫn chạy. Đây là hai mạch độc lập.
- `clk10`: mức 1 dài 50 ns, chu kỳ 100 ns = 10 chu kỳ clk. `clk4`: chu kỳ 40 ns.
- `tick4` / `tick10`: xung hẹp đúng 1 chu kỳ clk (10 ns).

## 6. Bài học rút ra

1. **Bộ đếm = thanh ghi + bộ cộng 1 + điều kiện quay vòng.** Modulo khác 2ⁿ thì phải tự chặn (`q == 9`).
2. **Đầu ra tổ hợp và đầu ra thanh ghi khác nhau 1 chu kỳ.** `tc` (assign) lên trong chu kỳ q = 9. `tick` (`<=`) lên ở chu kỳ sau khi đếm chạm N−1. Khi nối mạch phải biết tín hiệu nào trễ bao nhiêu.
3. **Tham số hoá (`parameter`, `$clog2`)** giúp viết một lần dùng nhiều nơi. Đây cũng là nội dung đề tài NCKH số 2 trong danh sách của Thầy.
4. **Kiểm bằng đo đạc.** Testbench tự đếm chu kỳ giữa các sự kiện, không phụ thuộc vào việc đọc sóng bằng mắt.
5. **Liên hệ CNN:** bộ đếm chính là bộ sinh địa chỉ. Ví dụ đếm cột 0..27 rồi tăng hàng, đếm kênh. Còn `tc` nối tầng giống phép "nhớ" từ cột sang hàng.

## 7. Câu hỏi tự kiểm

1. Bỏ điều kiện `if (q == 4'd9)` thì bộ đếm đếm tới bao nhiêu rồi quay về 0?
2. Nối 2 bộ dem_mod10 thành bộ đếm 00–99 như thế nào?
3. N = 10 thì `dem` cần mấy bit? N = 16? N = 17?
4. Vì sao không nên dùng clk_out làm clock cho mạch khác?

<details><summary>Đáp án</summary>

1. Tới 15 rồi quay về 0 (tràn 4 bit tự nhiên), thành bộ đếm modulo-16.
2. Cùng clk, cùng rst. Bộ hàng đơn vị: en = en ngoài. Bộ hàng chục: en = tc của bộ hàng đơn vị. Khi hàng đơn vị ở 9 và đang được đếm thì hàng chục tăng 1 ở cùng cạnh lên đó.
3. `$clog2(10) = 4`, `$clog2(16) = 4` (đếm 0..15 vừa 4 bit), `$clog2(17) = 5`.
4. clk_out sinh ra từ flip-flop thường, đi qua dây logic thường, nên đến các flip-flop khác lệch giờ nhau (skew). Nó cũng là một "miền clock" mới, phải đồng bộ hoá khi trao đổi dữ liệu với miền clk gốc. Dùng tick làm enable thì cả hệ vẫn một clock duy nhất.
</details>

## Chạy lại

```bash
./chay.sh bai07_dem_mod10
```
