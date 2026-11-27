# Bài 6 — Reset đồng bộ và reset bất đồng bộ

**Công cụ:** Icarus Verilog 12 + Yosys 0.33 + `tools/ve_song.py`.

## 1. Đề bài và tín hiệu

Hai thanh ghi 4 bit giống hệt nhau, chỉ khác cách reset (rst mức 1, đưa q về 0). Cho cùng clk, d, rst vào cả hai và so sánh.

| Module | Danh sách nhạy | rst có tác dụng khi nào |
|---|---|---|
| `ff_sync` | `@(posedge clk)` | chỉ **tại cạnh lên clk** |
| `ff_async` | `@(posedge clk or posedge rst)` | **ngay lập tức**, không chờ clk |

## 2. Bảng so sánh hành vi (kiểm đúng các ca này)

| Tình huống | ff_sync | ff_async |
|---|---|---|
| rst lên giữa chu kỳ | giữ giá trị tới cạnh lên kế tiếp rồi về 0 | về 0 ngay |
| Xung rst ngắn lọt giữa 2 cạnh lên | **không biết** có reset | về 0, rồi nạp lại ở cạnh sau |
| Nhả rst | nạp d ở cạnh lên đầu tiên | nạp d ở cạnh lên đầu tiên |

## 3. RTL — `reset_ff.v`

```verilog
// đồng bộ
always @(posedge clk) begin
    if (rst) q <= 4'd0;  else q <= d;
end

// bất đồng bộ
always @(posedge clk or posedge rst) begin
    if (rst) q <= 4'd0;  else q <= d;
end
```

Thân khối giống hệt nhau. Khác biệt duy nhất là `or posedge rst` trong danh sách nhạy.

- Với bản bất đồng bộ, **phải kiểm `if (rst)` đầu tiên**. Công cụ tổng hợp nhận dạng mẫu "sự kiện trên rst + if (rst) đứng đầu" để nối rst vào **chân CLR riêng** của flip-flop.
- Yosys xác nhận phần cứng khác nhau:

| Module | Flip-flop sau tổng hợp | Nghĩa |
|---|---|---|
| ff_sync | 4 × `$_SDFF_PP0_` | flip-flop thường, logic reset nằm ở đường D |
| ff_async | 4 × `$_DFF_PP0_` | flip-flop có chân reset bất đồng bộ (CLR) |

## 4. Kiểm thử

Bài này kiểm **theo thời điểm**, không chỉ theo giá trị. Mỗi điểm kiểm có mong đợi viết tay cho cả hai thanh ghi:

| Thời điểm | Sự kiện | Mong đợi sync / async |
|---|---|---|
| 16 ns | đã nạp 9 | 9 / 9 |
| 22 ns | rst lên (cạnh kế ở 25 ns) | |
| 23 ns | 1 ns sau rst | **9 / 0** |
| 26 ns | sau cạnh lên | 0 / 0 |
| 32 ns | nhả rst, d = 6 | |
| 33 ns | chưa có cạnh | 0 / 0 |
| 36 ns | sau cạnh 35 ns | 6 / 6 |
| 38–41 ns | xung rst ngắn 3 ns (cạnh ở 35 và 45 ns) | |
| 39 ns | trong xung | **6 / 0** |
| 42 ns | xung vừa hết | **6 / 0** |
| 46 ns | sau cạnh 45 ns | 6 / 6 |

## 5. Kết quả

```
  t=16 ns, nạp 9 -> q_sync=9 q_async=9  PASS
== 1. rst lên giữa chu kỳ ==
  t=23 ns, 1 ns sau khi rst lên -> q_sync=9 q_async=0  PASS
  t=26 ns, sau cạnh lên kế tiếp -> q_sync=0 q_async=0  PASS
== 2. Nhả rst ==
  t=33 ns, vừa nhả, chưa có cạnh -> q_sync=0 q_async=0  PASS
  t=36 ns, cạnh lên đầu tiên sau nhả -> q_sync=6 q_async=6  PASS
== 3. Xung rst ngắn 3 ns giữa hai cạnh ==
  t=39 ns, trong xung -> q_sync=6 q_async=0  PASS
  t=42 ns, xung vừa hết -> q_sync=6 q_async=0  PASS
  t=46 ns, cạnh lên sau xung -> q_sync=6 q_async=6  PASS
KẾT QUẢ: PASS 8/8 kiểm tra
```

**Kiểm chính testbench:** xoá `or posedge rst` ở bản bất đồng bộ (vô tình biến nó thành đồng bộ) thì testbench báo **FAIL 3/8**, đúng 3 điểm in đậm ở bảng mục 4.

![Waveform bài 6](song.png)

**Đọc waveform:**
- **22 ns:** rst lên. q_async rơi về 0 **ngay tại 22 ns**. q_sync vẫn là 9 tới cạnh lên 25 ns mới về 0.
- **38–41 ns:** xung rst ngắn. q_async về 0 trong khoảng 38–45 ns rồi nạp lại 6 ở cạnh 45 ns. q_sync đứng yên ở 6 suốt, vì tại hai cạnh 35 và 45 ns rst đều bằng 0.
- **0–5 ns:** q_sync là x (đỏ) cho tới cạnh lên đầu tiên, vì reset đồng bộ cần clock mới có tác dụng. q_async bằng 0 ngay từ đầu.

## 6. Bài học rút ra

| | Reset đồng bộ | Reset bất đồng bộ |
|---|---|---|
| Ưu | Mọi thay đổi đều theo clock, dễ phân tích timing. Lọc được nhiễu ngắn trên rst | Reset được **khi chưa có clock** (lúc mới cấp nguồn, PLL chưa khoá). Không tốn logic ở đường D |
| Nhược | Cần clock đang chạy mới reset được. Thêm logic ở đường D | Xung nhiễu trên rst cũng reset mạch. **Lúc nhả rst** nếu trùng cạnh clock thì flip-flop có thể rơi vào trạng thái không ổn định (metastability) |
| Cách làm phổ biến | | "Bật bất đồng bộ, nhả đồng bộ": rst vào chân CLR, nhưng lúc nhả thì đi qua 2 flip-flop đồng bộ hoá |

1. **Một dòng `or posedge rst` đổi hẳn loại phần cứng**, từ logic ở đường D sang chân CLR riêng.
2. **Phải kiểm theo thời điểm.** Nếu chỉ so giá trị sau mỗi cạnh lên thì hai bản giống hệt nhau và lỗi lọt qua. Xung ngắn giữa hai cạnh chỉ lộ ra khi đặt điểm kiểm giữa chu kỳ.
3. **Mạch reset đồng bộ có x lúc đầu** cho tới cạnh clock đầu tiên. Testbench phải giữ rst đủ lâu, qua ít nhất một cạnh lên.
4. Xilinx khuyên dùng reset đồng bộ cho logic người dùng trên FPGA (cho phép công cụ gộp vào DSP, BRAM). Khi gặp Thầy nên hỏi project dùng quy ước nào.

## 7. Câu hỏi tự kiểm

1. Vì sao reset bất đồng bộ "bắt" được xung rst 3 ns còn reset đồng bộ thì không?
2. Viết `always @(posedge clk or posedge rst)` nhưng bên trong đặt `if (en)` trước `if (rst)` thì sao?
3. Lúc mới cấp nguồn, clock chưa chạy. Bản nào đưa được q về 0?
4. "Nhả rst" bất đồng bộ nguy hiểm ở chỗ nào?

<details><summary>Đáp án</summary>

1. Bản đồng bộ chỉ nhìn rst tại cạnh lên clk, mà tại cả hai cạnh 35 và 45 ns rst đều bằng 0. Bản bất đồng bộ phản ứng ngay với sự kiện `posedge rst` lúc 38 ns.
2. Công cụ tổng hợp không còn nhận ra mẫu reset bất đồng bộ. Mô phỏng cũng sai: khi rst lên mà en = 1, khối sẽ nạp d thay vì reset. Quy tắc: `if (rst)` phải đứng đầu.
3. Chỉ bản bất đồng bộ. Bản đồng bộ cần ít nhất một cạnh clock.
4. Nếu rst xuống đúng lúc sát cạnh clock, flip-flop không chắc nên coi chu kỳ đó là còn reset hay đã nhả. Các flip-flop khác nhau có thể hiểu khác nhau, nên mạch khởi động lệch nhau. Giải pháp là đồng bộ hoá lúc nhả.
</details>

## Chạy lại

```bash
./chay.sh bai06_reset
```
