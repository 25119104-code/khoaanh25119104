# Bài 4 — Bộ tính toán (ALU) 4 bit

**Công cụ:** Icarus Verilog 12 + Yosys 0.33 (kiểm latch) + `tools/ve_song.py`.

## 1. Đề bài và tín hiệu

ALU nhận hai số 4 bit không dấu `a`, `b` (0..15) và mã phép `op` 3 bit, trả về kết quả `y`, cờ `c` và cờ `z`.

| Tín hiệu | Hướng | Độ rộng | Ý nghĩa |
|---|---|---|---|
| a, b | vào | 4 bit | toán hạng |
| op | vào | 3 bit | chọn 1 trong 8 phép |
| y | ra | 4 bit | kết quả |
| c | ra | 1 bit | nhớ (ADD), mượn (SUB), bit bị đẩy ra (SHL/SHR) |
| z | ra | 1 bit | 1 khi y = 0 |

## 2. Bảng phép toán

| op | Phép | y | c |
|---|---|---|---|
| 000 | ADD | (a + b) mod 16 | 1 nếu a + b ≥ 16 |
| 001 | SUB | (a − b) mod 16 | 1 nếu a < b (phải mượn) |
| 010 | AND | a & b | 0 |
| 011 | OR | a \| b | 0 |
| 100 | XOR | a ^ b | 0 |
| 101 | NOT | ~a | 0 |
| 110 | SHL | a << 1 | a[3] |
| 111 | SHR | a >> 1 (dịch logic, chèn 0) | a[0] |

Ví dụ tính tay:
- `15 + 1 = 16 = 1_0000₂` → y = 0, c = 1, z = 1
- `0 − 1 = −1`, mod 16 = 15 → y = 15 (`1111`, chính là −1 ở dạng bù 2), c = 1
- `1001 << 1 = 1_0010` → y = 2, c = 1 (bit 1 cao nhất bị đẩy ra)

## 3. RTL — `alu4.v`

```verilog
always @(*) begin
    y = 4'd0;  c = 1'b0;                       // mặc định
    case (op)
        OP_ADD: {c, y} = {1'b0, a} + {1'b0, b}; // cộng 5 bit
        OP_SUB: begin y = a - b; c = (a < b); end
        OP_AND: y = a & b;
        ...
        OP_SHL: {c, y} = {a, 1'b0};
        OP_SHR: begin y = {1'b0, a[3:1]}; c = a[0]; end
        default: begin y = 4'd0; c = 1'b0; end
    endcase
end
assign z = (y == 4'd0);
```

- **Phép cộng có nhớ:** mở rộng a và b lên 5 bit (`{1'b0, a}`) rồi cộng. Bit thứ 5 của tổng chính là cờ nhớ. Ghép `{c, y}` ở vế trái để tách bit đó ra.
- **Phép trừ:** `a - b` trên 4 bit tự "quấn vòng" mod 16. Đây chính là phép trừ bù 2, phần cứng làm bằng `a + (~b) + 1`, tức là dùng lại bộ cộng.
- **Đặt tên cho mã phép** bằng `localparam` (OP_ADD, OP_SUB, ...). Đọc code dễ hơn và không nhầm mã.
- Hai quy tắc của đề: **không có `#delay` trong RTL** (phần cứng không có lệnh "chờ"), và `always @(*)` **gán đủ y, c ở mọi nhánh**. Hai dòng gán mặc định ở đầu khối đảm bảo điều này. `tools/kiem_latch.sh` báo 0 latch.

## 4. Kiểm thử

| Kiểu | Số phép thử | Mục đích |
|---|---|---|
| Ca biên (directed) | 12 | tràn 15+1, 15+15; trừ ra 0; mượn 0−1; dịch đẩy bit ra. In từng dòng để đọc |
| Vét cạn | 2.048 | 16 × 16 × 8, mọi a, b, op |
| Mô hình tham chiếu | (dùng cho cả hai) | cộng trừ bằng số nguyên thường rồi lấy `% 16`; phép logic tính **từng bit** bằng `if`; dịch = nhân/chia 2 |

Mô hình tham chiếu cố ý viết **khác cách mạch viết**. Ví dụ AND không dùng `&` mà tách từng bit `(A / 2^k) % 2` rồi so `== 1`. Nếu tham chiếu viết giống hệt mạch thì mạch sai đâu, tham chiếu cũng sai theo đó.

Sóng chỉ ghi phần 12 ca biên (`$dumpoff` trước phần vét cạn). Vẽ 2.048 tổ hợp lên một ảnh thì không đọc được.

## 5. Kết quả

```
== 1. Ca biên ==
   ADD a= 3 b= 4 -> y= 7 c=0 z=0  PASS
   ADD a=15 b= 1 -> y= 0 c=1 z=1  PASS
   ADD a=15 b=15 -> y=14 c=1 z=0  PASS
   SUB a= 7 b= 7 -> y= 0 c=0 z=1  PASS
   SUB a= 0 b= 1 -> y=15 c=1 z=0  PASS
   SUB a= 9 b= 3 -> y= 6 c=0 z=0  PASS
   AND a=12 b=10 -> y= 8 c=0 z=0  PASS
    OR a=12 b=10 -> y=14 c=0 z=0  PASS
   XOR a=12 b=10 -> y= 6 c=0 z=0  PASS
   NOT a=12 b= 0 -> y= 3 c=0 z=0  PASS
   SHL a= 9 b= 0 -> y= 2 c=1 z=0  PASS
   SHR a= 9 b= 0 -> y= 4 c=1 z=0  PASS
== 2. Vét cạn 2.048 tổ hợp ==
KẾT QUẢ: PASS 2060/2060 phép thử
```

**Kiểm chính testbench:**
- Sửa cờ mượn thành `a <= b` thì testbench báo **FAIL 17/2060**: 16 cặp a = b trong vét cạn, cộng ca biên `7 − 7`.
- Sửa SHR thành dịch số học (chép bit dấu) thì báo **FAIL 129/2060**: 128 ca có a[3] = 1 trong vét cạn, cộng ca biên `9 >> 1`.

![Waveform bài 4](song.png)

**Đọc waveform** (12 ca biên, mỗi ca 5 ns):
- 5–10 ns (15 + 1): y = 0 và cả c, z cùng lên 1. Đây là ca duy nhất có tràn mà kết quả bằng 0.
- 15–20 ns (7 − 7): z = 1, c = 0, vì kết quả bằng 0 nhưng không phải mượn.
- 20–25 ns (0 − 1): y = 15, c = 1.

## 6. Bài học rút ra

1. **ALU = nhiều mạch tính song song + 1 MUX chọn theo op.** Phần cứng tính cả 8 phép cùng lúc, `case (op)` chỉ chọn kết quả nào đi ra. Đây là cách nghĩ khác hẳn phần mềm.
2. **Cờ nhớ lấy bằng cách cộng rộng thêm 1 bit.** Bài toán accumulator CNN cũng vậy: phải tính trước tổng lớn nhất để chọn độ rộng (20 bit) cho khỏi tràn.
3. **Trừ = cộng bù 2**, kết quả quấn vòng. `0 − 1 = 15` nếu hiểu là số không dấu, nhưng cùng mẫu bit `1111` đó là −1 nếu hiểu là số có dấu. Mạch không biết số có dấu hay không, người đọc quy ước.
4. **Dịch logic khác dịch số học:** SHR chèn 0 (cho số không dấu), dịch số học chép bit dấu (cho số có dấu, Verilog `>>>`). Requantize int8 trong project dùng dịch số học.
5. **Vét cạn vẫn làm được ở 11 bit vào** (2.048 ca, chạy dưới 1 giây). Nhưng ca biên vẫn cần viết riêng, để khi FAIL đọc được ngay lỗi ở tình huống nào.

## 7. Câu hỏi tự kiểm

1. Vì sao phải viết `{1'b0, a} + {1'b0, b}` mà không viết `a + b`?
2. ALU trả y = 15, c = 1 cho phép SUB. Bài toán gốc là gì nếu a = 3?
3. Nếu bỏ hai dòng gán mặc định `y = 0; c = 0;` thì nhánh nào gây latch?
4. Vì sao z dùng `assign` riêng mà không tính trong từng nhánh `case`?

<details><summary>Đáp án</summary>

1. `a + b` có độ rộng 4 bit nên mất bit nhớ. Mở rộng lên 5 bit thì tổng (tối đa 30) vừa đủ chỗ, bit cao là c.
2. 3 − b ≡ 15 (mod 16) → b = 4 (3 − 4 = −1). c = 1 vì 3 < 4.
3. Các nhánh AND, OR, XOR, NOT không gán c, nên c phải giữ giá trị cũ và sinh latch. (`default` có gán đủ, nhưng nó chỉ chạy với op ngoài 8 mã, mà op 3 bit đã dùng đủ 8 mã.)
4. z luôn bằng `(y == 0)` ở mọi phép. Viết một lần thì không sợ quên ở nhánh nào, và phần cứng chỉ cần một cổng NOR 4 đầu vào.
</details>

## Chạy lại

```bash
./chay.sh bai04_alu4
```
