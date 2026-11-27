# Bài 3 — MUX 4:1 và bộ giải mã 2:4

**Công cụ:** Icarus Verilog 12 + Yosys 0.33 (kiểm latch) + `tools/ve_song.py`.

## 1. Đề bài và tín hiệu

**MUX 4:1** (bộ chọn kênh): chọn 1 trong 4 bit `d[3:0]` theo `sel[1:0]`, tức là `y = d[sel]`.
**Decoder 2:4** (bộ giải mã) có chân cho phép `en`: khi `en = 1`, bật đúng một bit `y[a]` (mã one-hot); khi `en = 0`, `y = 0000`.

| Module | Tín hiệu | Hướng | Độ rộng |
|---|---|---|---|
| `mux4to1` | d | vào | 4 bit |
| | sel | vào | 2 bit |
| | y | ra | 1 bit |
| `decoder2to4` | en | vào | 1 bit |
| | a | vào | 2 bit |
| | y | ra | 4 bit |

## 2. Bảng chân trị

**MUX 4:1** (viết gọn, mỗi dòng gom 16 giá trị của d):

| sel | y |
|---|---|
| 00 | d[0] |
| 01 | d[1] |
| 10 | d[2] |
| 11 | d[3] |

**Decoder 2:4:**

| en | a | y[3:0] |
|---|---|---|
| 0 | xx | 0000 |
| 1 | 00 | 0001 |
| 1 | 01 | 0010 |
| 1 | 10 | 0100 |
| 1 | 11 | 1000 |

MUX và decoder là một cặp: MUX **gom** nhiều đường về một, decoder **toả** một địa chỉ ra nhiều đường. Bộ nhớ dùng cả hai. Decoder biến địa chỉ thành tín hiệu chọn ô nhớ, còn MUX lấy dữ liệu của ô được chọn ra.

## 3. RTL — `mux_decoder.v`

```verilog
always @(*) begin
    case (sel)
        2'd0: y = d[0];  2'd1: y = d[1];
        2'd2: y = d[2];  2'd3: y = d[3];
        default: y = 1'b0;
    endcase
end
```

```verilog
always @(*) begin
    y = 4'b0000;              // gán mặc định TRƯỚC
    if (en) begin
        case (a) 2'd0: y = 4'b0001; ... default: y = 4'b0000; endcase
    end
end
```

Bài này cố ý viết bằng `always @(*)` (chứ không dùng `assign y = d[sel];`) để luyện 3 quy tắc của mạch tổ hợp viết trong `always`:

1. **`always @(*)`**: khối tự "nhạy" với mọi tín hiệu được đọc bên trong. Nếu tự liệt kê `always @(sel)` mà quên `d` thì mô phỏng sai: d đổi mà y không đổi theo. Trong khi đó phần cứng tổng hợp ra vẫn đúng, nên mô phỏng và phần cứng **khác nhau**.
2. **Gán đủ mọi nhánh**: mọi đường đi qua khối đều phải gán y. Nếu thiếu (ví dụ `if (en) y = ...;` mà không có else) thì y phải "nhớ" giá trị cũ, và công cụ tổng hợp sinh ra **latch**. Latch là phần tử nhớ không có clock, gây lỗi timing, và là lỗi Thầy dặn tránh. Decoder dùng cách an toàn nhất: gán `y = 0000` ở dòng đầu, các nhánh sau chỉ ghi đè.
3. **Dùng `=` (gán chặn)** trong mạch tổ hợp.

`output reg y` **không** có nghĩa là thanh ghi. Từ khoá `reg` chỉ là luật cú pháp: biến được gán trong `always` phải khai báo `reg`. Có thành flip-flop hay không là do khối `always` có clock hay không.

## 4. Kiểm thử

| Kiểu | Áp dụng | Chi tiết |
|---|---|---|
| Vét cạn | MUX | 4 bit d × 2 bit sel = 64 tổ hợp |
| Vét cạn | Decoder | en × a = 8 tổ hợp, so bảng viết tay |
| Tham chiếu theo định nghĩa | MUX | đáp án `(d >> sel) & 1`, là "lấy bit thứ sel", không chép khối `case` |
| Kiểm tính chất | Decoder | khi en = 1, y phải có **đúng một** bit 1 |
| Kiểm latch (tổng hợp) | cả hai | `tools/kiem_latch.sh`: Yosys báo **0 latch** |

Để chắc công cụ kiểm latch hoạt động, mình thử một mạch cố tình sai `always @(*) if (e) q = a;` (thiếu else). Yosys báo `Latch inferred for signal q` và sinh 1 ô `$_DLATCH_P_`. Hai module của bài này ra 0 latch.

## 5. Kết quả

```
== MUX 4:1: vét cạn 64 tổ hợp (d, sel) ==
  d=1010 sel=0 -> y=0 (mong đợi 0)
  d=1010 sel=1 -> y=1 (mong đợi 1)
  d=1010 sel=2 -> y=0 (mong đợi 0)
  d=1010 sel=3 -> y=1 (mong đợi 1)
MUX: 64/64 PASS
== Decoder 2:4 ==
 en a  | y    | mong đợi | kết quả
  0 0  | 0000 | 0000     | PASS
  ...
  1 3  | 1000 | 1000     | PASS
Decoder: 8/8 PASS
KẾT QUẢ: PASS 72/72 (MUX 64 + decoder 8)
```

**Kiểm chính testbench:** cố ý sửa MUX chọn nhầm `d[1]` khi sel = 2 thì testbench báo MUX sai 8/64. Đó đúng là 8 tổ hợp có `d[1] ≠ d[2]` với sel = 2. Sửa decoder bật nhầm bit 2 khi a = 3 thì báo decoder sai 1.

![Waveform bài 3](song.png)

**Đọc waveform:** 320 ns đầu là phần MUX (64 tổ hợp × 5 ns), sel đổi nhanh nhất và d đổi sau mỗi 4 tổ hợp. 80 ns cuối là phần decoder: y_dec bằng 0 trong 40 ns đầu (en = 0), sau đó lần lượt bằng 1, 2, 4, 8 (one-hot).

## 6. Bài học rút ra

1. **Ba quy tắc `always @(*)`**: dùng `@(*)`, gán đủ mọi nhánh (gán mặc định ở đầu là cách chắc nhất), dùng `=`.
2. **Latch không lộ ra khi mô phỏng.** Icarus chạy mạch có latch vẫn ra "đúng". Chỉ có tổng hợp (Yosys/Vivado) mới thấy, nên phải chạy thêm bước kiểm latch.
3. **`reg` ≠ thanh ghi.** Đó là kiểu biến trong ngôn ngữ, không phải phần cứng.
4. **Kiểm tính chất** (one-hot) bổ sung cho so đáp án: không cần biết đáp án cụ thể vẫn bắt được cả một loại lỗi.
5. **Liên hệ CNN:** chọn 1 trong 9 pixel của cửa sổ 3×3, chọn trọng số theo kênh, ghi vào đúng ô BRAM đều là MUX/decoder.

## 7. Câu hỏi tự kiểm

1. MUX 8:1 cần sel mấy bit? Decoder 3:8 có mấy đầu ra?
2. Bỏ dòng `y = 4'b0000;` đầu khối decoder thì có sinh latch không? Vì sao?
3. Vì sao `output reg y` của mux4to1 vẫn là mạch tổ hợp?
4. Viết `always @(sel)` thay cho `always @(*)` thì mô phỏng sai ở tình huống nào?

<details><summary>Đáp án</summary>

1. 3 bit (2³ = 8). Decoder 3:8 có 8 đầu ra.
2. Có. Khi en = 0, khối không gán y ở nhánh nào, nên y phải giữ giá trị cũ, sinh ra latch. Trong `case` vẫn có `default`, nhưng chỉ có tác dụng khi en = 1.
3. Vì khối `always @(*)` không có clock. y luôn được tính lại từ d và sel, không nhớ gì.
4. Khi sel đứng yên mà d đổi: khối không chạy lại nên y giữ giá trị cũ (sai). Phần cứng thật thì vẫn đổi theo d, nên mô phỏng và phần cứng lệch nhau.
</details>

## Chạy lại

```bash
./chay.sh bai03_mux_decoder
./tools/kiem_latch.sh            # cần: brew install yosys
```
